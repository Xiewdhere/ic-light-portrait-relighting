"""Directional contrast control for the stage-6 environment branch. All math is linear RGB.
A presentation control, NOT recovery of additional HDR information or another fit to GT.
Strength=0 is exactly the existing result. The displayed backdrop never supplies a second light.
"""
from pathlib import Path
import argparse,sys,json
import numpy as np
import cv2
from PIL import Image
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from lighting_adapter import linear_to_srgb,srgb_to_linear,render_shading_from_normals
from stage6_fit import blur,ramp,LUMA
ROOT=SRC.parent
CACHE=ROOT/'cache/stage7'; OUT=ROOT/'outputs/stage7_environment'
TAGS=('photo','hdr','sh')


def read(path):
    with Image.open(path) as im: return np.asarray(im.convert('RGB'))


def write(path,img):
    assert img.dtype==np.uint8
    Image.fromarray(img).save(path,compress_level=2)


def geometry(b):
    # Use only the angular envelope on the face. A broad gain leaves the fine identity
    # features untouched and does not amplify individual noisy nose / lip normals.
    a=b['a']; n=b['n']; face=b['face']
    sigma=float(np.clip(np.sqrt(np.sum(face>.43))*.069,3,22))
    cover=blur(face,sigma*.8)
    mix=ramp(cover,.02,.70)[...,None]
    def smooth(s):
        v=blur(n*a[...,None],s)
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-5)
    sm=(1-mix)*smooth(2.15)+mix*smooth(sigma)
    return sm/np.maximum(np.linalg.norm(sm,axis=-1,keepdims=True),1.e-5),cover


def separate(image,bg,a):
    # Undo compositing *in linear light*. In low-alpha regions do not amplify quantisation.
    premult=srgb_to_linear(image)-(1.-a[...,None])*srgb_to_linear(bg)
    return np.clip(premult,0.,a[...,None])


def enhance(b,src,bg,radiance_sh,irradiance_sh,visibility,strength=1.):
    if not np.isfinite(strength) or not 0<=strength<=1.5: raise ValueError('Strength must be in [0,1.5]')
    a=b['a']; fg=separate(src,bg,a)
    rad=LUMA@radiance_sh
    directional=np.array([rad[3],rad[1],rad[2]],np.float32)
    norm=float(np.linalg.norm(directional))
    concentration=np.clip(norm/(np.sqrt(3.)*max(float(rad[0]),1e-8)),0.,1.)
    active=strength*float(ramp(concentration,.025,.26))
    stats=dict(strength=strength,concentration=float(concentration),active=active)
    if active==0. or norm<1.e-7: return src.copy(),fg,stats
    axis=directional/norm
    n,face=geometry(b)
    shade=render_shading_from_normals(n,irradiance_sh)
    lum=shade@LUMA
    # Separate the directional envelope from the DC. Compress rather than boost dark tails
    # of the SH approximation. Visibility is already present once in the reference image:
    # use it only to prevent the added key from brightening an occluded receiver.
    dc=max(float((LUMA@irradiance_sh)[0])/(2*np.sqrt(np.pi)),1.e-5)
    valid=(a>.96)&(b['n'][...,2]>.08)
    if valid.sum()<200: raise ValueError('Not enough foreground to balance exposure')
    cos=n@axis
    # Suppress small isolated visibility steps (v2 already contains the cast-shadow edge).
    occ=blur(np.clip(visibility,0.,1.)*a,3.)/np.maximum(blur(a,3.),1e-5)
    key=np.maximum(cos,0.)*occ
    rel=np.log2((lum+.22*dc)/(1.22*dc))
    angular=.76*rel+.54*key
    # Centre on the person, never the background. Cap extra gain for hard lamps and highlights.
    center=np.average(angular[valid],weights=.30+.70*b['skin'][valid])
    u=angular-center
    # Preserve eye and nose contrast. For small faces in particular, steer broad cheek
    # gradients instead of boosting deep eye sockets or isolated normal-map errors.
    radius=float(np.clip(np.sqrt(np.sum(face>.45))*.125,4.,35.))
    broad=blur(u*a,radius)/np.maximum(blur(a,radius),1.e-5)
    mask=ramp(face,.035,.66)
    u=u*(1.-.73*mask)+.68*mask*broad
    ev=active*.96*np.tanh(u/.96)
    # Low frequency chromatic adaptation, anchored to neutral luminance. Do not tint skin
    # using a class label, or apply separate light directions based on file extension.
    ratio=np.clip((shade+.12*dc)/(lum[...,None]+.12*dc),.64,1.48)
    chroma=ratio**((.58-.30*mask[...,None])*active)
    chroma/=np.maximum((chroma@LUMA)[...,None],1e-5)
    edge=ramp(a,.16,.93)[...,None]
    delta=(np.exp2(ev[...,None])*chroma-1.)*edge
    # Uniform exposure is a nuisance variable. Solve one gain to match foreground mean Y,
    # allowing a smooth highlight shoulder, and holding the background exactly fixed.
    subset=(a>.98)
    if subset.sum()<200: subset=valid
    old_y=float((fg[subset]@LUMA).mean())
    def adjust(offset):
        amount=fg*(delta+edge*offset*(1+delta))
        # Reserve highlight headroom; already bright samples can be reduced but not lifted.
        room=np.maximum(.976*a[...,None]-fg,0.)
        positive=np.maximum(amount,0.)
        # Share the shoulder between channels to avoid pink highlights on warm skin.
        load=positive/(room+.0005)
        peak=load.max(axis=-1,keepdims=True)
        added=positive/np.sqrt(1.+(.45*load+.55*peak)**2)
        return np.clip(fg+np.minimum(amount,0.)+np.minimum(added,room),0.,a[...,None])
    offset=0.
    for _ in range(4):
        adj=adjust(offset); new_y=float((adj[subset]@LUMA).mean())
        offset=float(np.clip(offset+(old_y-new_y)/max(old_y,.005),-.30,.45))
    adj=adjust(offset)
    # Apply a premultiplied difference so that semi-transparent hair at zero gain stays exact.
    image=linear_to_srgb(srgb_to_linear(src)+(adj-fg))
    image[a<.16]=src[a<.16]
    assert np.array_equal(image[a==0],src[a==0]) and np.isfinite(adj).all()
    stats.update(balance=offset,additional_ev_p05_p95=np.percentile(ev[valid],[5,95]).round(3).tolist())
    return image,adj,stats


def run_case(work,dest,strength,tags=TAGS):
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(work/'person.npz',allow_pickle=False) as p:
        b={k:p[k] for k in ('rgb','a','n','skin','face','cloth')}
    write(dest/'input.png',b['rgb']);a=b['a']
    stats={}
    for tag in tags:
        if not (work/(tag+'.ready')).is_file(): raise RuntimeError(f'Incomplete reference: {work.name} {tag}')
        src=read(work/f'{tag}_relit.png'); bg=read(work/f'{tag}_background.png')
        vis=np.load(work/f'{tag}_visibility.npy',allow_pickle=False)
        with np.load(work/f'{tag}_light.npz',allow_pickle=False) as p:
            rad,irr=p['radiance_sh'],p['irradiance_sh']
        updated,fg,stat=enhance(b,src,bg,rad,irr,vis,strength)
        ref=separate(src,bg,a)
        for stem,im in [('old',src),('new',updated),('background',bg),('fixed',linear_to_srgb(fg+.30*(1-a[...,None]))),
                        ('fixed_old',linear_to_srgb(ref+.30*(1-a[...,None])))]:
            write(dest/f'{tag}_{stem}.png',im)
        np.savez(dest/f'{tag}_light.npz',radiance_sh=rad,irradiance_sh=irr)
        stats[tag]=stat
    (dest/'settings.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print('OK',work.name,'strength',strength)


if __name__=='__main__':
    cv2.setNumThreads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--cases',nargs='+',required=True,help='Identifiers of explicitly prepared intermediate inputs')
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    for pid in args.cases:
        if not pid.replace('_','').isalnum(): p.error('Invalid sample identifier')
        run_case(CACHE/pid,args.out/pid,args.strength)
