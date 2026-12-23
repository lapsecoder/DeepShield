from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
from functools import lru_cache
import hashlib

def boxes(w,h):
    # 60% on each axis, sharing the middle fifth of the image.
    a,b=(3*w+4)//5,(3*h+4)//5
    return [(x,y,x+a,y+b) for y in (0,h-b) for x in (0,w-a)]

@lru_cache(maxsize=1)
def distilled():
    path=Path(__file__).parent/'distilled.onnx'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='87b4331f22418a4cb50901851a1c28f64a0ca4f58728442d073b4bed9922ba86':
            raise RuntimeError('Distilled model checksum failed')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    return ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])

def dist_margin(im):
    s=distilled()
    x=np.asarray(im.resize((224,224),Image.Resampling.BILINEAR),dtype='float32')/127.5-1
    a,b=s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
    return float(a-b)

@lru_cache(maxsize=1)
def guard():
    path=Path(__file__).parent/'guard.onnx'
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!='d04eeab0b7da695141a90b45d324cd111e72918996248aa5974f4785cdd2cfa7':
            raise RuntimeError('Guard checksum failed')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    return ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])

def guard_margin(im):
    s=guard()
    x=np.asarray(im.resize((384,384),Image.Resampling.BILINEAR),dtype='float32')/127.5-1
    a,b=s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x.transpose(2,0,1)[None])})[0][0]
    return float(a-b)
