"""Residual de-shadowing of the intrinsic diffuse layer only, before applying the new light.
The IC-Light guide uses the coarse estimate. This refinement touches neither geometry nor target shading.
"""
import numpy as np
import cv2
from stage6_fit import LUMA,blur,ramp,normblur,prob_parts,cloth_materials


def refine(alb,sem,a,source):
    skin,cloth=prob_parts(sem,a)
    y=alb@LUMA
    ly=np.log(y+.005)
    face=skin*ramp(sem[...,3],.12,.75)
    body=skin-face
    correction=np.zeros_like(y)
    # A scalar guided self-filter extracts smooth log-radiance while retaining step edges in
    # its BASE. Compressing this base reduces the original shadow edge, rather than leaving
    # the entire step in the re-injected high-frequency detail band.
    materials=[face,body]+cloth_materials(alb,cloth)
    for i,part in enumerate(materials):
        valid=(part>.66)&(a>.98)
        if valid.sum()<180: continue
        ref=float(np.median(ly[valid]))
        r=ly-ref
        # Do not flatten soft folds/muscle definition in already evenly lit regions.
        gain=np.log2(((source@LUMA)[valid]+.005)/(y[valid]+.005))
        low,high=np.percentile(gain,(10,90))
        strong=float(ramp(high-low,.9,2.25))
        # Guard very low SNR pixels, seams, eyes, lips, dark prints and non-skin boundaries.
        guard=ramp(y,.006,.043)*ramp(r,-1.65,-.76)*(1.-ramp(r,1.12,1.85))
        wt=guard*part
        if wt.sum()<100: continue
        mu=normblur(r,wt,4.5)
        variance=np.maximum(0.,normblur(r*r,wt,4.5)-mu*mu)
        slope=variance/(variance+.012)
        smoothed=slope*r+(1.-slope)*mu
        broad=normblur(r,wt,13.)
        if i==0:
            estimate=.25*broad
        elif i==1:
            estimate=(.22+.50*strong)*smoothed+.075*broad
        else:
            # Keep cloth texture/graphics; do not lift black clothing to the skin's level.
            estimate=(.10+.13*strong)*smoothed+.21*broad
        correction+=blur(wt,1.25)*np.clip(estimate,-.68,.68)
    # For chromatic shadows, adapt skin colour using neighbouring skin only, excluding
    # eyes/hair and dark jewelry. Normalisation keeps the recovered luminance unchanged.
    chroma=alb/np.maximum(y[...,None],.006)
    sample=(skin>.92)&(y>.055)&(y<.76)&(chroma[...,0]>1.04)
    if sample.sum()>300:
        median=np.median(chroma[sample],axis=0);median/=median@LUMA
        wt=skin*ramp(y,.018,.09)
        tint=np.stack([normblur(chroma[...,k],wt,3.3) for k in range(3)],-1)
        # Suppress only broad colour imbalance. Preserve local colour differences and makeup.
        chroma_gain=np.clip(median/np.maximum(tint,.15),.60,1.65)
        blend=ramp(wt,.44,.94)*(.44*body+.36*face)
        adjusted=alb*(1.+blend[...,None]*(chroma_gain-1.))
        # Deep warm shadows often lack blue-channel signal. A bounded additive chroma
        # recovery avoids amplifying sensor noise in the weakest channel.
        excess=ramp(np.abs(np.log2((source@LUMA+.005)/(y+.005))),.45,1.32)
        lift=ramp(wt,.25,.90)*excess*(.56*body+.40*face)
        adjusted=adjusted*(1.-lift[...,None])+median*(lift*y)[...,None]
        alb=adjusted*(y/np.maximum(adjusted@LUMA,1.e-7))[...,None]
    out=alb*np.exp(-correction[...,None])
    return (out/np.maximum(1.,out.max(2,keepdims=True))).astype('float32')
