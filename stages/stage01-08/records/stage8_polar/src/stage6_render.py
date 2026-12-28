"""Portrait relighting using a material-aware intrinsic field. GPU: generate/custom, CPU: compose.
Example on titan: bash src/stage6_run.sh custom --case B06 --photo room.png --dest outputs/my_room
--photo and --hdr supply lighting and background. --sh supplies only light; --background sets the backdrop.
"""
import argparse
from pathlib import Path
import sys, json, time, hashlib
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
import numpy as np
import cv2
from PIL import Image
from stage6_fit import CACHE,OUT,ROOT,prob_parts,LUMA,blur
from stage6_light import light,examples,key_fraction
from stage6_refine import refine
from stage6_face import face_aware
from lighting_adapter import (from_directional_light,linear_to_srgb,render_shading_from_normals,
                              render_diffuse_sphere_preview)
from geometry_cast_shadow import CastShadowResult,raymarch_soft_cast_shadows,apply_geometry_cast_shadow_to_relit
from foreground_matting import composite_linear
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic
from run_bonus_geometry_relighting import make_studio_plaster_wall_bg,STUDIO_AMBIENT_RGB
from iclight_relighter import ICLightEngine,make_grey127_foreground
import torch

KEY=(1.12,1.07,1.00)
LIGHTS={'L':(-42,'left'),'R':(42,'right')}
DEMO=('B02','B06')


def save(p,arr):
    assert arr.dtype==np.uint8
    Image.fromarray(arr).save(p,compress_level=2)


def get(pid):
    with np.load(CACHE/f'{pid}_geo.npz',allow_pickle=False) as g:
        b={k:g[k] for k in ('rgb','a','n','z','seed','raw')}
    b['alb']=np.load(CACHE/f'{pid}_alb.npy',allow_pickle=False)
    sem=np.load(CACHE/f'{pid}_sem.npy',allow_pickle=False).astype(np.float32)
    b['skin'],b['cloth']=prob_parts(sem,b['a'])
    b['face']=sem[...,3]
    b['fine']=refine(b['alb'],sem,b['a'],b.pop('raw'))
    return b


def square(im,grey=False):
    h,w=im.shape[:2]; s=max(h,w); x=(s-w)//2; y=(s-h)//2
    mode=cv2.BORDER_CONSTANT if grey else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(im,y,s-h-y,x,s-w-x,mode,value=(127,127,127)),(slice(y,y+h),slice(x,x+w))


def rolloff(f):
    top=f.max(axis=-1,keepdims=True)
    # Preserve RGB ratios through the highlight shoulder; no independent white clipping.
    x=np.maximum(top-.62,0.)
    return f*(np.minimum(top,.62)+x/(1.+x/.38))/np.maximum(top,1.e-7)


def prior(b,c):
    a,n,alb=b['a'],b['n'],b['alb']
    S=render_shading_from_normals(n,c.irradiance_sh)
    # The input-light estimate was already divided out in recover(); never divide twice.
    radiance=alb*(S+.12)/.74
    return composite_linear(rolloff(radiance),c.background_srgb,a),radiance


def studio(tag,h,w):
    az=LIGHTS[tag][0]
    c=from_directional_light(26.,az,light_rgb=KEY,ambient_rgb=STUDIO_AMBIENT_RGB,bg_size=w)
    c.background_srgb=c.background_bokeh_srgb=make_studio_plaster_wall_bg(h,w,c.dominant_dir)
    return c


def visibility(b,c,pid,tag,is_wall,generate):
    if is_wall:
        with np.load(CACHE/f'{pid}_{tag}_vis.npz',allow_pickle=False) as v:
            return CastShadowResult(v['fg'],v['wall'],None)
    # A real photo is not a wall at a fixed offset. Cast only on the portrait. For backlight
    # or near-uniform fields a single screen-space marching direction is not identifiable.
    if c.dominant_dir[2]<.08 or key_fraction(c)<.045:
        return None
    sig=hashlib.sha256(c.dominant_dir.tobytes()+b['z'].tobytes()).hexdigest()[:16]
    p=CACHE/f'{pid}_{sig}_soft.npy'
    if not p.exists():
        if not generate: raise FileNotFoundError(p)
        sh=raymarch_soft_cast_shadows(b['z'],b['n'],b['a'],c.dominant_dir,cone_angle_deg=7.,num_rays=16,num_steps=56)
        np.save(p,sh.visibility_fg)
    return CastShadowResult(np.load(p,allow_pickle=False),np.ones_like(b['a']),None)


def compose(b,c,guide,radiance,gen,vis,is_wall):
    a,n,alb,skin,cloth=b['a'],b['n'],b['alb'],b['skin'],b['cloth']
    bg=c.background_srgb; d=c.dominant_dir
    q=fuse_relighting_quotient_dichromatic(alb,gen,a,bg,phys_ref_srgb=guide,normals_cam=n,
                                          dominant_dir=d,blinn_sheen_weight=0.,spec_weight=.12,rim_weight=.33)
    # Transfer only a bounded smooth exposure residual. The network cannot paint patterns or
    # tint a white garment; chromaticity comes from the albedo and the target RGB irradiance.
    ref=rolloff(radiance)
    resid=np.log((q.relit_fg_lin@LUMA+.02)/(ref@LUMA+.02))
    gain=blur(np.clip(resid,-.75,.75)*a,4.)/np.maximum(blur(a,4.),.10)
    w=.32-.18*cloth-.08*skin
    # Apply the target to the refined layer; diffusion and its residual are evaluated on the
    # coarse layer to avoid cancelling the residual shadow correction in the quotient.
    target=render_shading_from_normals(n,c.irradiance_sh)
    base=b['fine']*((target+.12)/.74)*np.exp(gain*w)[...,None]
    # Small specular component with a true skin mask, suppressed for diffuse environments.
    half=d+np.array([0.,0.,1.]);half/=max(np.linalg.norm(half),1.e-6)
    strength=1. if is_wall else key_fraction(c)
    sheen=.036*strength*np.maximum((n@half.astype(np.float32)),0.)**24*skin*np.maximum(n@d.astype(np.float32),0.)
    base=rolloff(base+sheen[...,None])
    no_cast=composite_linear(base,bg,a)
    if vis is None:
        return no_cast,no_cast
    if is_wall:
        final=apply_geometry_cast_shadow_to_relit(base,n,a,bg,vis,d,key_rgb=KEY,ambient_rgb=STUDIO_AMBIENT_RGB,
            shading_damping=.12,wall_shadow_strength=.42)
    else:
        # Low-order SH does not give lamp size or a unique set of emitters. Approximate a
        # dominant directional share, cap it by total irradiance to preserve diffuse fill.
        ndl=np.maximum(n@d.astype(np.float32),0.)
        S=render_shading_from_normals(n,c.irradiance_sh)@LUMA
        share=np.minimum(.76,1.4*key_fraction(c)*ndl/(S+.16))
        final=composite_linear(base*(1.-(1.-vis.visibility_fg)*share)[...,None],bg,a)
    return no_cast,final


class Session:
    def __init__(self,generate):
        self.generate=generate; self.engine=None
    def run(self,pid,b,tag,c,dest,wall=False):
        dest.mkdir(parents=True,exist_ok=True)
        if tag in ('L','custom'):
            neutral=linear_to_srgb(b['fine']*b['a'][...,None]+(1.-b['a'][...,None])*.36)
            save(dest/'neutral_refined.png',neutral)
        guide,rad=prior(b,c)
        fg=make_grey127_foreground(linear_to_srgb(b['alb']),b['a'])
        side=LIGHTS[tag][1] if wall else ('left' if c.dominant_dir[0]<0 else 'right')
        prompt=(f'crisp directional studio key light from upper {side}, natural skin sheen, detailed face' if wall else
                f'natural indoor lighting from the {side}, realistic portrait, natural skin texture, detailed face')
        seed=int(b['seed'])
        sig=hashlib.sha256(fg.tobytes()+guide.tobytes()+prompt.encode()+str(seed).encode()).hexdigest()[:20]
        path=CACHE/f'{pid}_{sig}_ic.png'
        if not path.exists():
            if not self.generate: raise FileNotFoundError(path)
            if self.engine is None:
                assert torch.cuda.is_available() and torch.cuda.device_count()==1
                self.engine=ICLightEngine(mode='fc',weights_root=str(ROOT/'weights'))
            fgpad,crop=square(fg,True); gpad,_=square(guide)
            raw=self.engine.relight_fc(fg_127_uint8=fgpad,init_guide_uint8=gpad,prompt=prompt,
                steps=20,cfg=2.,lowres_denoise=.52,highres_denoise=.22,seed=seed)[crop].copy()
            save(path,raw)
        with Image.open(path) as im: gen=np.array(im.convert('RGB'))
        vis=visibility(b,c,pid,tag,wall,self.generate)
        no,final=compose(b,c,guide,rad,gen,vis,wall)
        no,final=face_aware(no,b),face_aware(final,b)
        save(dest/f'{tag}_nocast.png',no);save(dest/f'{tag}_relit.png',final)
        if not wall:
            save(dest/f'{tag}_background.png',c.background_srgb)
            save(dest/f'{tag}_sphere.png',render_diffuse_sphere_preview(c.irradiance_sh))
            np.savez(dest/f'{tag}_light.npz',radiance_sh=c.radiance_sh,irradiance_sh=c.irradiance_sh,dominant_dir=c.dominant_dir)
        print('RENDER_OK',pid,tag,'seed',seed,'key',np.round(c.dominant_dir,3),'visibility',vis is not None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['generate','compose','custom'])
    subject=p.add_mutually_exclusive_group()
    subject.add_argument('--case',choices=[f'B{i:02}' for i in range(1,11)])
    subject.add_argument('--portrait',type=Path,help='New portrait, or use --case to reuse cached geometry')
    inp=p.add_mutually_exclusive_group()
    for key in ('photo','hdr','sh'): inp.add_argument('--'+key,type=Path)
    p.add_argument('--sh-key');p.add_argument('--background',type=Path);p.add_argument('--yaw',type=float,default=0.)
    p.add_argument('--dest',type=Path)
    args=p.parse_args(); cv2.setNumThreads(2)
    session=Session(args.mode!='compose'); t=time.monotonic()
    if args.mode=='custom':
        if not (args.case or args.portrait) or not args.dest or not (args.photo or args.sh or args.hdr):
            p.error('custom requires --case or --portrait, --dest and one light input')
        if args.dest.exists(): p.error('Choose a new output directory')
        if args.portrait:
            from stage6_person import load_subject
            b=load_subject(args.portrait)
        else:
            b=get(args.case)
        c=light(*b['a'].shape,photo=args.photo,hdr=args.hdr,sh=args.sh,sh_key=args.sh_key,background=args.background,yaw=args.yaw)
        session.run(args.case or 'external',b,'custom',c,args.dest)
        save(args.dest/'input.png',b['rgb'])
        return
    if args.case or args.portrait or args.dest or args.photo or args.sh or args.hdr:
        p.error('Use custom mode to provide individual inputs')
    for i in (4,1,8,3,7,2,5,6,9,10):
        pid=f'B{i:02}';b=get(pid)
        for tag in LIGHTS:
            session.run(pid,b,tag,studio(tag,*b['a'].shape),OUT/pid,True)
    for tag,kw in examples(ROOT).items():
        for pid in DEMO:
            b=get(pid);c=light(*b['a'].shape,**kw)
            session.run(pid,b,tag,c,OUT/'environment'/pid)
    print('STAGE6_COMPLETE',round(time.monotonic()-t,1),'seconds')


if __name__=='__main__': main()
