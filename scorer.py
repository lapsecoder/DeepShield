"""Frozen DeepShield classifier. Only pixels enter the models."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageOps
import forensic as f

@lru_cache(maxsize=1)
def policy():
    cfg=json.loads(Path(__file__).with_name('v3.json').read_text())
    if any(cfg[key] for key in ('center','tiles','frequency','gpt')):
        raise ValueError('This release requires the frozen full-frame configuration')
    return cfg

def rgb(src):
    im=ImageOps.exif_transpose(src)
    if 'A' in im.getbands() or 'transparency' in im.info:
        rgba=im.convert('RGBA')
        im=Image.new('RGB',rgba.size,'white')
        im.paste(rgba,mask=rgba.getchannel('A'))
    return im.convert('RGB')

def verdict(p):
    if p>=.65:return 'AI signal detected'
    if p<=.35:return 'Low AI signal'
    return 'Inconclusive'

# Each local ONNX session uses four threads. Keep constrained hosts sequential.
parallel = not os.getenv("VERCEL") and (os.cpu_count() or 1) >= 8
worker = ThreadPoolExecutor(max_workers=1) if parallel else None


def guard_score(im):
    return float(f.sigmoid(f.small_margin(f.small_tensor(im))))


def classify(im):
    im.load()
    pending = worker.submit(guard_score, im) if worker else None
    wide = float(f.sigmoid(f.detectra_margin(f.detectra_tensor(im))))
    small = pending.result() if pending else guard_score(im)
    p=float(f.combine(dict(wide=wide,small=small,tile=0,detectra=0,gpt=0,peak=0),policy()))
    return dict(ai=p,models={'Detectra':wide,'Guard Small':small},verdict=verdict(p))
