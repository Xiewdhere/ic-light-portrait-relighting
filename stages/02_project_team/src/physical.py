"""Frozen S6 functions for a fresh input. Excludes legacy wall projection and archived comparisons."""
import cv2
import numpy as np
from stage6_fit import LUMA, blur
from stage6_light import key_fraction
from foreground_matting import composite_linear
from lighting_adapter import render_shading_from_normals
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic


def square(im,grey=False):
    h,w=im.shape[:2]; s=max(h,w); x=(s-w)//2; y=(s-h)//2
    mode=cv2.BORDER_CONSTANT if grey else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(im,y,s-h-y,x,s-w-x,mode,value=(127,127,127)),(slice(y,y+h),slice(x,x+w))


def rolloff(f):
    top=f.max(axis=-1,keepdims=True)
    x=np.maximum(top-.62,0.)
    return f*(np.minimum(top,.62)+x/(1.+x/.38))/np.maximum(top,1.e-7)


def prior(b,c):
    a,n,alb=b['a'],b['n'],b['alb']
    S=render_shading_from_normals(n,c.irradiance_sh)
    radiance=alb*(S+.12)/.74
    return composite_linear(rolloff(radiance),c.background_srgb,a),radiance


def combine(b,c,guide,radiance,gen):
    a,n,alb,skin,cloth=b['a'],b['n'],b['alb'],b['skin'],b['cloth']
    bg=c.background_srgb; d=c.dominant_dir
    q=fuse_relighting_quotient_dichromatic(alb,gen,a,bg,phys_ref_srgb=guide,normals_cam=n,
                                          dominant_dir=d,blinn_sheen_weight=0.,spec_weight=.12,rim_weight=.33)
    ref=rolloff(radiance)
    resid=np.log((q.relit_fg_lin@LUMA+.02)/(ref@LUMA+.02))
    gain=blur(np.clip(resid,-.75,.75)*a,4.)/np.maximum(blur(a,4.),.10)
    w=.32-.18*cloth-.08*skin
    target=render_shading_from_normals(n,c.irradiance_sh)
    base=b['fine']*((target+.12)/.74)*np.exp(gain*w)[...,None]
    half=d+np.array([0.,0.,1.]);half/=max(np.linalg.norm(half),1.e-6)
    strength=key_fraction(c)
    sheen=.036*strength*np.maximum((n@half.astype(np.float32)),0.)**24*skin*np.maximum(n@d.astype(np.float32),0.)
    return composite_linear(rolloff(base+sheen[...,None]),bg,a)
