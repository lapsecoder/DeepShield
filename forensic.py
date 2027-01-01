"""Inference and periodic residual diagnostics. No network or training."""
from pathlib import Path
from functools import lru_cache
import hashlib
import os
import shutil
import urllib.request
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT=Path(__file__).parent
HASHES={'small':'74176b5850ce8da03f433ac73ca544efdfcc0e50cde430eb1b0e965cbf644e91',
        'nakas':'9eeafb1e166965d02071f276effe2e054162908e9ff2896fd557a6768ca5e452',
        's-gehring':'b5bd0fd699469b721b00f6a5626a2616b2b0a34283eece124d90451147ab7fc6'}

@lru_cache(None)
def load(key):
    path=ROOT/(key+'.onnx')
    if os.environ.get('VERCEL') and not path.exists():
        urls = {
            'small': 'https://huggingface.co/Tamarillo/ai-image-forensics-guard-small/resolve/83d030b741f9f4ad8a0e1414498d6b4bbce995ac/onnx/model.onnx',
            's-gehring': 'https://huggingface.co/s-gehring/detectra-openfake/resolve/c84565e5bf8969d95908e12844f551e77ae87105/model.onnx',
        }
        path = Path('/tmp') / (HASHES[key] + '.onnx')
        if not path.exists():
            partial = path.with_suffix('.part')
            with urllib.request.urlopen(urls[key], timeout=90) as src, partial.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            with partial.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != HASHES[key]:
                    partial.unlink()
                    raise RuntimeError('Invalid model download')
            partial.replace(path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=HASHES[key]:
            raise RuntimeError('Checksum failed for '+key)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2 if os.environ.get("VERCEL") else 4
    return ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])

class InvalidModelOutput(RuntimeError):
    """The detector produced a non-finite value."""


def forward(key,x):
    s=load(key)
    tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype='float32')
    values = s.run(None, {s.get_inputs()[0].name: tensor})[0].ravel()
    if not np.isfinite(values).all():
        raise InvalidModelOutput(key)
    return values

def small_tensor(im):
    return np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype='float32')/127.5-1

def small_margin(x):
    a,b=forward('small',x)
    return float(a-b)

def secondary(im,detectra=False):

    w,h=im.size
    # Only the secondary view is cropped. Bound extreme aspect ratios.
    if max(w,h)>3*min(w,h):
        side=min(w,h)
        l,t=(w-side)//2,(h-side)//2
        im=im.crop((l,t,l+side,t+side))
        w,h=im.size
    im=im.resize((int(440*w/min(w,h)),int(440*h/min(w,h))),Image.Resampling.BILINEAR if detectra else Image.Resampling.BICUBIC)
    l,t=(im.width-384)//2,(im.height-384)//2
    pixels=np.asarray(im.crop((l,t,l+384,t+384)))/255.
    if detectra:return .552*float(forward('s-gehring',(pixels-[.485,.456,.406])/[.229,.224,.225]).item())+.1933
    return float(forward('nakas',(pixels-[.4815,.4578,.4082])/[.2686,.2613,.2758]).item())

def periodicity(im):
    # Detect narrow peaks in the native-pixel luminance spectrum, excluding axes.
    n=min(512,im.width,im.height)//16*16
    if n<96:return 0.
    x,y=(im.width-n)//2,(im.height-n)//2
    a=np.asarray(im.crop((x,y,x+n,y+n)).convert('L'),dtype=float)
    win=np.hanning(n)
    spec=np.log1p(abs(np.fft.fft2((a-a.mean())*win[:,None]*win)))
    peaks=[]
    for r,c in [(n//4,n//4),(n//4,n//2),(n//2,n//4),(n//2,n//2),(n//8,n//8)]:
        patch=spec[r-5:r+6,c-5:c+6]
        peaks.append(float(patch[5,5]-np.median(patch)))
    return max(0.,max(peaks))


def detectra_tensor(im):
    pixels=np.asarray(im.resize((384,384),Image.Resampling.BILINEAR),dtype='float32')/255.
    return ((pixels-[.485,.456,.406])/[.229,.224,.225]).astype('float32')

def detectra_margin(x):
    return .552*float(forward('s-gehring',x).item())+.1933

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))

def combine(raw,cfg):
    """All model contributions are bounded. A periodic peak can only add weak supporting evidence."""
    center=cfg['center']
    local=cfg['tiles']
    detectra=(1-center-local)*raw['wide']+center*raw['detectra']+local*raw['tile']
    base=cfg['detectra']*detectra+cfg['small']*raw['small']+cfg['gpt']*raw['gpt']
    bonus=cfg['frequency']*np.clip((raw['peak']-2.5)/2.,0.,1.)
    return np.clip(base+bonus,0.,1.)
