"""S11: a reversible, exposure-balanced specular residual in linear RGB.
Only the visible skin and the target SH moments are used. A single view
cannot identify skin roughness or reconstruct the original specular map.
"""
import cv2
import numpy as np
from stage6_fit import LUMA, ramp, blur, normblur
from stage9_exposure import light_meter
from lighting_adapter import srgb_to_linear, linear_to_srgb, _compute_dominant_direction

LEVELS={'off':0.,'natural':1.,'strong':2.2}


def lobe(n, direction, alpha, f0=.028):
    """GGX D, separable Smith masking, Schlick Fresnel times incident cosine."""
    half=direction+np.array([0,0,1],np.float32)
    half/=max(np.linalg.norm(half),1e-6)
    nv=np.clip(n[...,2],0.,1.); nl=np.clip(n@direction,0.,1.)
    nh=np.clip(n@half,0.,1.); a2=alpha*alpha
    D=a2/(np.pi*((1.-nh*nh)+a2*nh*nh)**2)
    def G(x):return 2*x/(x+np.sqrt(a2+(1-a2)*x*x))
    F=f0+(1-f0)*max(0.,1.-float(half[2]))**5
    return D*G(nv)*G(nl)*F/(4.*np.maximum(nv,.08))*ramp(nv,.10,.36)*ramp(nl,0.,.16)


def protect(shape,points):
    """Scale and rotate exclusion zones with the input eyes and mouth."""
    if points is None or not np.isfinite(points).all():return np.zeros(shape,np.float32)
    a,b,nose,c,d=points
    vec=b-a; span=float(np.linalg.norm(vec))
    if span<10:return np.zeros(shape,np.float32)
    ux,uy=vec/span; yy,xx=np.indices(shape,dtype=np.float32)
    def exclude(p,rx,ry):
        u=((xx-p[0])*ux+(yy-p[1])*uy)/(rx*span)
        v=((yy-p[1])*ux-(xx-p[0])*uy)/(ry*span)
        return ramp(u*u+v*v,.65,1.55)
    # Soft variation of specular gain by anatomical zone: reduce grazing
    # streaks along the beard and jaw, without placing highlights by hand.
    # The half-vector term below still determines *where* reflection occurs.
    def patch(center,sx,sy):
        x,y=center
        return np.exp(-.5*((((xx-x)*ux+(yy-y)*uy)/(sx*span))**2+
                           (((yy-y)*ux-(xx-x)*uy)/(sy*span))**2))
    up=span*np.array([uy,-ux],np.float32)
    middle=(a+b)/2
    forehead=patch(middle+.52*up,.62,.40)
    cheeks=np.maximum(patch(a-.37*up,.30,.235),patch(b-.37*up,.30,.235))
    bridge=patch(.30*middle+.70*nose,.165,.34)
    zones=.14+.86*np.clip(1.18*forehead+cheeks+1.4*bridge,0.,1.)
    return zones*exclude(a,.35,.205)*exclude(b,.35,.205)*exclude((c+d)*.5,.51,.21)


def prepare(b,base,rad,vis,points):
    """Compute the unit added lobe, eligible receiver and brightness budget."""
    a=b['a']; face=b['face']; old=srgb_to_linear(base); y=old@LUMA
    dc,k,_=light_meter(rad); d=_compute_dominant_direction(rad).astype(np.float32)
    info=dict(concentration=k,dc=dc,direction=d.tolist())
    if vis.shape!=a.shape or not np.isfinite(vis).all() or np.min(vis)<0 or np.max(vis)>1.00001:
        raise ValueError('Invalid shadow visibility')
    def idle(reason):
        info['skip']=reason
        return old,np.zeros_like(old),np.zeros_like(a),info
    if dc<1e-6 or k<.06 or d[2]<.08:return idle('no reliable forward key')
    if points is None:return idle('no landmarks')
    core=(a>.985)&(face>.7)&(b['skin']>.7)
    if core.sum()<250:return idle('too few face pixels')
    size=np.sqrt(core.sum()); sigma=float(np.clip(size*.006,.85,2.8))
    # Smooth only normals and weights, not the substrate or facial texture.
    normal=blur(b['n']*a[...,None],sigma)
    normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1.e-6)
    key_rgb=np.clip((rad[:,1:4]@d[[1,2,0]])/(np.sqrt(3/(4*np.pi))*np.pi/1.0625),0.,2.5)
    key=float(key_rgb@LUMA)
    if key<1e-5:return idle('zero directional power')
    lamp=np.clip(key_rgb/key,.58,1.6); lamp/=float(lamp@LUMA)
    # A directional moment cannot resolve a light's size. Spread the lobe for
    # less concentrated fields and for under-resolved geometry on small faces.
    rough=.105+.12*(1-k)+.027*(1-ramp(size,80.,240.))
    spec=.66*lobe(normal,d,rough)+.34*lobe(normal,d,rough*2.25)
    spec=blur(spec,max(1.,size*.013))
    skin=ramp(face,.32,.86)*ramp(b['skin'],.35,.84)*ramp(a,.92,.99)*(1-ramp(b['cloth'],.015,.15))
    skin*=protect(a.shape,points)
    # Local dim regions (eyebrows, beard, nostrils) receive less gloss. No
    # fixed skin color target or whitening. Suppress input bloom/sensor clipping.
    orig=srgb_to_linear(b['rgb']); raw_y=orig@LUMA
    source_scale=max(float(np.percentile(raw_y[core],65)),.012)
    shadow=ramp(blur(raw_y,sigma)/source_scale,.09,.45)
    clipped=ramp(np.sort(orig,axis=2)[...,1],.73,.99)
    halo=blur(clipped,max(1.,sigma*1.6))
    receiver=skin*shadow*(1.-.94*halo)*vis*ramp(y,.008,.06)
    # Broad texture modulation retains original microcontrast; there is no
    # synthetic noise and no use of the light direction in the input image.
    low=normblur(y,skin,max(1.,sigma*.8))
    detail=np.clip((y+.008)/(low+.008),.84,1.16)**1.65
    power=min(key,1.5)*k**.85*float(ramp(k,.06,.25))
    addition=(1.32*power*spec*detail*receiver)[...,None]*lamp.astype('float32')
    info.update(roughness=float(rough),key_rgb=key_rgb.tolist(),skin_px=int(core.sum()),skip='')
    return old,addition.astype('float32'),receiver,info


def compose(base,prepared,level):
    if not np.isfinite(level) or not 0.<=level<=3.:raise ValueError('Specular level must be in [0,3]')
    old,add,weight,_=prepared
    if level==0 or not np.any(add):return base.copy(),0.
    q=add*level
    # Common shoulder limits all channels together. No new clipped pixels.
    room=np.maximum(.985-old,0.)
    peak=(q/np.maximum(room,.0001)).max(axis=2)
    q=q/np.sqrt(1.+peak**2)[...,None]
    q=np.minimum(q,room)
    # Conserve energy over eligible skin, excluding the highlight cores.
    # Cap diffuse reduction for extreme views. Visibility and skin confidence
    # are factored into both terms; the background is bit-exact.
    gain=(q@LUMA)
    broad=weight/(1.+gain/.043)
    loss=min(.085,float(gain.sum(dtype=np.float64)/max(((old@LUMA)*broad).sum(dtype=np.float64),1.e-7)))
    result=linear_to_srgb(old*(1.-loss*broad[...,None])+q)
    result[weight<=0]=base[weight<=0]
    if np.any((result==255)&(base<255)):raise AssertionError('Newly clipped channel')
    return result,loss
