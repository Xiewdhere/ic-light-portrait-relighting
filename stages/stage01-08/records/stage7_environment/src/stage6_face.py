"""Frequency-selective face gain. Correct broad shading, retain local identity contrast."""
import cv2
import numpy as np
from stage6_fit import LUMA,blur,normblur,ramp
from lighting_adapter import srgb_to_linear,linear_to_srgb


def face_aware(im,b):
    a=b['a']; face=b['face']
    count=int((face>.45).sum())
    if count<220: return im
    scale=np.sqrt(count)
    s=float(np.clip(.079*scale,3.,21.))
    # Feather beyond parser boundaries (glasses, eyebrows), not onto the background.
    cover=blur(cv2.dilate(face,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(s)*2+1,)*2)),s*.82)
    w=ramp(cover,.04,.82)*ramp(a,.64,.98)
    src=srgb_to_linear(b['rgb']); dst=srgb_to_linear(im)
    ys=src@LUMA; yd=dst@LUMA
    delta=np.log((yd+.004)/(ys+.004))
    reliable=cover*ramp(a,.84,.985)*ramp(ys,.004,.06)
    low=normblur(delta,reliable,s)
    mid=normblur(delta,reliable,max(1.2,.32*s))
    # Small faces have fewer pixels per feature and less reliable normal gradients.
    light=.80*low+.17*mid+.03*delta
    # Soft, asymmetric bound prevents hard terminator turning into a painted landmark.
    light=.99*np.tanh(light/.99)
    chroma_gain=np.log((dst+.006)/(src+.006))-delta[...,None]
    chroma=np.stack([normblur(chroma_gain[...,k],reliable,s) for k in range(3)],-1)
    detailed=src*np.exp(light[...,None]+.75*np.clip(chroma,-.35,.35))
    # Keep a little direct visibility contrast at genuine cast-shadow transitions.
    mix=(w*.91)[...,None]
    return linear_to_srgb((1-mix)*dst+mix*detailed)
