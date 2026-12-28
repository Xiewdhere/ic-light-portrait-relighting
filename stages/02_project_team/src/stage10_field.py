"""Source-only residual de-lighting. No target light, result, filename or sample ID here.
Estimate a multiplicative correction of the neutral layer after the S6 identity filter.
"""
import numpy as np
import cv2
from stage6_fit import LUMA, ramp, blur, normblur
from stage6_face import face_aware
from lighting_adapter import srgb_to_linear, linear_to_srgb
from stage7_render import separate


def stops(y):
    return np.log2(np.maximum(y,0)+.005)


def evidence(y,mask,clipped):
    if mask.sum()<240:return 0.,0.,0.,0.
    yy,xx=np.nonzero(mask); ctr=np.median(xx)
    left=y[yy[xx<ctr],xx[xx<ctr]];right=y[yy[xx>=ctr],xx[xx>=ctr]]
    if min(len(left),len(right))<64:return 0.,0.,0.,0.
    vals=stops(y[mask]); lo,mid,hi=np.percentile(vals,[10,50,90])
    diff=abs(float(stops(left.mean())-stops(right.mean())))
    sat=float(clipped[mask].mean())
    # Require contrast AND a spatial or bright-tail cue. A bright face alone
    # is not a reason to remove light. Dark values use a noise floor.
    side=ramp(diff,.90,1.65)
    hot=ramp(sat,.01,.065)*ramp(hi-mid,.62,1.36)
    # Repeated, broad bright bands can have almost zero left/right bias.
    # Detect them by a strong, spatially coherent brightness step on the face.
    area=float(np.sqrt(mask.sum()))
    w=mask.astype(np.float32)
    local=normblur(stops(y),w,max(1.6,area*.025))
    fine=normblur(stops(y),w,max(.65,area*.006))
    jumps=np.abs(local-fine)[mask]
    bands=ramp(np.percentile(jumps,90),.43,.80)*ramp(hi-mid,.90,1.75)
    strength=ramp(hi-lo,2.36,3.40)*max(side,hot,bands)
    return float(strength),diff,float(hi-lo),sat


def guided_base(signal,wt,sigma):
    # Self-guided weighted filter. Broad variation remains, sharp illumination
    # steps are not copied back as if they were high-frequency skin detail.
    mu=normblur(signal,wt,sigma)
    var=np.maximum(normblur(signal*signal,wt,sigma)-mu*mu,0.)
    k=var/(var+.040)
    return normblur(k,wt,sigma)*signal + normblur((1-k)*mu,wt,sigma)


def skin_field(rgb,neutral,part,scale,face):
    old=rgb@LUMA; y=neutral@LUMA
    core=part>.7
    if core.sum()<180:return np.zeros_like(old),np.zeros_like(rgb)
    ly=stops(y); raw=stops(old); peak=rgb.max(2)
    pivot=float(np.median(ly[core])); raw_mid=float(np.median(raw[core]))
    deviation=ly-pivot
    # Broaden the support of a clipped patch to cover its red fringe. Its
    # brightness can be estimated; zero sensor detail is not reconstructed.
    bright=ramp(raw-raw_mid,.45,1.36)
    clipped=ramp(peak,.86,.98)*bright
    radius=max(2,round(.018*scale))
    element=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    near=blur(cv2.dilate(clipped*part,element),max(1.,radius*.6))
    trusted=part*ramp(old,.003,.035)*ramp(deviation,-2.25,-.85)
    fine=normblur(deviation,trusted,max(.8,.005*scale))
    filt=guided_base(fine,trusted,max(3.,.041*scale))
    broad=normblur(deviation,trusted,max(5.,.105*scale))
    # Sharp suppression only on brighter skin. Lift broad shade, not brows,
    # nostrils or lips. Keep fine scale contrast away from clipped highlights.
    hot=np.maximum(near,bright)
    mix=.20+.74*hot
    envelope=broad*(1-mix)+filt*mix
    change=np.clip(envelope,-.74,2.25)*(.66+.28*hot if face else .55+.39*hot)
    chroma=neutral/(y[...,None]+.005)
    donors=core&(peak<.85)&(deviation>-.58)&(deviation<.38)&(old>.035)
    tint=np.zeros_like(rgb)
    if donors.sum()>150:
        ref=np.median(chroma[donors],axis=0);ref/=max(float(ref@LUMA),.01)
        c=np.maximum(chroma,.08)
        diff=np.clip(np.log2(np.maximum(ref,.1)/c),-1.0,1.0)
        # Correct local chromatic cast without replacing hue of the entire face.
        tint=diff*(near*.72*ramp(deviation,-.5,.12))[...,None]
        # Small, severely blown areas: use the corrected surrounding skin as
        # a low-frequency anchor. Include the warm halo, not just pure white.
        # No new freckles/pores are synthesized. Avoid broad inpainting.
        core_hot=((rgb>.85).sum(2)>=2)&core&(bright>.6)
        coverage=float(core_hot.sum())/core.sum()
        if .002<coverage<.15:
            k=max(2,round(.036*scale))
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
            halo=blur(cv2.dilate(core_hot.astype('float32'),kernel),max(1.5,.48*k))
            reliable=(1-halo)*part*ramp(deviation,-1.0,-.3)*(1-near)
            window=max(7.,.075*scale)
            local=normblur(ly-change,reliable,window)
            blend=halo*ramp(blur(reliable,window),.018,.17)*ramp(deviation,-.8,.0)
            # Keep midtone texture; replace only the uncertain low frequencies.
            anchor=.60*local+.40*pivot
            change+=blend*np.clip(.83*(ly-change-anchor),-.40,.40)
            tint=tint*(1.-blend[...,None])+np.clip(np.log2(np.maximum(ref,.1)/c),-1.7,1.7)*blend[...,None]
    return change,tint


def fabric_field(rgb,neutral,cloth):
    # Group printed and woven fabrics by circular hue, *not* by value. Use
    # overlapping bins so a shading edge cannot be introduced at bin borders.
    h,s,val=cv2.split(cv2.cvtColor(linear_to_srgb(rgb).astype(np.float32)/255.,cv2.COLOR_RGB2HSV))
    lum=neutral@LUMA; ly=stops(lum)
    total=np.zeros_like(ly);weight=np.zeros_like(ly)
    valid=cloth*ramp(val,.045,.18)*ramp(s,.08,.24)
    for center in range(0,360,30):
        hue=np.maximum(1.-np.abs((h-center+180.)%360.-180.)/34.,0.)
        w=valid*hue
        core=w>.25
        if core.sum()<max(1250,.07*float((cloth>.6).sum())):continue
        lo,mid,hi=np.percentile(ly[core],[7,50,93]); spread=hi-lo
        strength=ramp(spread,1.45,3.35)
        if strength<.01:continue
        z=ly-float(mid)
        filt=guided_base(normblur(z,w,1.25),w,9.)
        g=np.clip(.8*filt+.2*normblur(z,w,15.),-.9,2.45)
        total+=strength*g*w;weight+=w
    return .70*blur(total,1.55)/np.maximum(.45,blur(weight,1.55))


def estimate(b,neutral):
    """Return log2 gain, chroma compensation, neutral proxy and diagnostics."""
    a=b['a'];rgb=srgb_to_linear(b['rgb']);y=rgb@LUMA
    face=b['face']*b['skin']; body=np.maximum(0,b['skin']-face)
    # A single clipped channel may just be saturated pigment or makeup.
    clip=(rgb>.88).sum(2)>=2
    f,dx,span,sat=evidence(y,(face>.65)&(a>.98),clip)
    # A cast on the arms may occur without a strongly lit face.
    s,_,_,_=evidence(y,(body>.76)&(a>.98),clip)
    body_strength=max(f,s)
    info=dict(face_strength=f,body_strength=body_strength,source_side=dx,span=span,saturated_fraction=sat)
    proxy=srgb_to_linear(face_aware(neutral,b))
    gain=np.zeros_like(y);tint=np.zeros_like(rgb)
    scale=float(np.clip(np.sqrt((face>.45).sum()),90,350))
    for part,level,isface in ((face,f,True),(body,body_strength,False)):
        if level<=0:continue
        field,chroma=skin_field(rgb,proxy,part,scale,isface)
        mask=level*blur(part,1.5)
        gain-=mask*field;tint+=mask[...,None]*chroma
    if body_strength>0 and (b['cloth']>.6).sum()>1500:
        gain-=body_strength*fabric_field(rgb,proxy,b['cloth'])*ramp(b['cloth'],.08,.83)
    edge=ramp(a,.76,.985)
    gain*=edge;tint*=edge[...,None]
    assert np.isfinite(gain).all() and np.isfinite(tint).all()
    info['active_pct']=100*float((np.abs(gain[a>.98])>.05).mean()) if (a>.98).any() else 0.
    return gain,tint,proxy,info


def transfer(image,bg,alpha,gain,tint):
    """Transport the source neutral ratio in linear light; preserve target shading.
    I10 = (I9 / A9) * A10. A common shoulder keeps positive gains in gamut.
    """
    if not np.any(gain) and not np.any(tint):return image.copy()
    fg=separate(image,bg,alpha)
    color=fg*np.exp2(tint)
    color*=((fg@LUMA+.00001)/(color@LUMA+.00001))[...,None]
    inc=np.exp2(gain)-1.
    room=np.maximum(.989*alpha-color.max(2),0.)
    pos=np.maximum(inc,0.)
    inc=np.minimum(inc,0.)+pos*room/np.maximum(room+pos*color.max(2),1.e-7)
    result=color*(1.+inc[...,None]); result/=np.maximum(1.,result.max(2)/np.maximum(alpha,.001))[...,None]
    out=linear_to_srgb(srgb_to_linear(image)+(result-fg))
    unchanged=(gain==0)&(np.max(np.abs(tint),axis=2)==0)
    out[unchanged]=image[unchanged]
    return out
