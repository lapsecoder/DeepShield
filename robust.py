"""A full-frame vote plus a second view for compressed inputs."""
from scorer import classify as baseline, verdict
import forensic as f
import numpy as np

def classify(im):
    original=baseline(im)
    wide,guard=original['models'].values()
    detail=float(f.sigmoid(f.secondary(im,True)))
    detectra=.75*wide+.25*detail
    p=.9*detectra+.1*guard
    return dict(ai=p,models={'Detectra':detectra,'Guard Small':guard},full=wide,detail=detail,previous=original['ai'],verdict=verdict(p))
