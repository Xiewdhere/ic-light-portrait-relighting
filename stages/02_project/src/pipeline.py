"""Production path for DIP26-Q2-v1.0. No training, result-cache lookup or GT access."""
import gc
import importlib.util
from importlib.machinery import PathFinder
import sys


def setup_timm():
    # The original server has two versions. Prefer the active environment; on
    # that server expose only the same timm 1.x package used by the frozen run.
    import os
    from pathlib import Path
    spec=PathFinder.find_spec('timm')
    if spec and spec.origin and (Path(spec.origin).parent/'layers').is_dir():
        return
    if not os.getenv('RELIGHT_TIMM_PATH'):
        raise ImportError('需要 timm 1.x（含 timm.layers）。请按 requirements.txt 安装。')
    spec=PathFinder.find_spec('timm',[os.environ['RELIGHT_TIMM_PATH']])
    if not spec or not spec.origin or not (Path(spec.origin).parent/'layers').is_dir():
        raise ImportError('RELIGHT_TIMM_PATH 应是含 timm 1.x 的 site-packages 目录。')
    package=importlib.util.module_from_spec(spec)
    sys.modules['timm']=package
    spec.loader.exec_module(package)


setup_timm()
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from timm.layers import DropPath
from arcface_and_metrics import ArcFaceEvaluator
from foreground_matting import PortraitMattingExtractor, decontaminate_foreground
from normal_and_sh_prior import PortraitNormalEstimator
from geometry_cast_shadow import MonocularDepthExtractor, build_fused_portrait_heightfield
from iclight_relighter import ICLightEngine, make_grey127_foreground
from lighting_adapter import linear_to_srgb, render_diffuse_sphere_preview
import stage6_segment
from stage6_fit import recover, prob_parts
from stage6_light import light
from stage6_refine import refine
from stage6_face import face_aware
from stage7_render import enhance
from stage9_exposure import meter, apply_exposure
from stage9_shadow import visibility, cone, apply_shadow
from stage10_field import estimate, transfer
from stage11_skin import prepare, compose
from physical import prior, combine, square


def check_imports():
    import geffnet
    import tensorflow as tf
    import timm
    print('PyTorch',torch.__version__,'CUDA runtime',torch.version.cuda,'timm',timm.__version__,'TensorFlow',tf.__version__)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def subject(path,resources):
    with Image.open(path) as im:
        if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>40_000_000:
            raise ValueError('请使用不超过 4000 万像素的 JPG/PNG/WebP。')
        im=ImageOps.exif_transpose(im).convert('RGB')
        h,w=im.height,im.width;scale=768/max(h,w)
        if min(h,w)*scale<200:raise ValueError('人像太窄或太宽，请在人物四周留白后重新裁切。')
        rgb=np.array(im.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS))
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')
    weights=resources/'weights'
    stage6_segment.MODEL=weights/'mp_selfie_multiclass_v1/selfie.tflite'
    seg=stage6_segment.predict(stage6_segment.build(),rgb).astype(np.float16).astype(np.float32)
    matte=PortraitMattingExtractor(weights_root=str(weights))
    dec=decontaminate_foreground(rgb,matte.extract_alpha(rgb))
    a=dec.alpha
    del matte
    release()
    if (a>.8).sum()<1000:raise ValueError('没有检测到可靠的人物前景。')
    normals=PortraitNormalEstimator(torch_home=str(resources/'cache/torch'))
    n,_=normals.predict_normals(rgb,a)
    del normals
    release()
    depth=MonocularDepthExtractor(weights_dir=str(weights/'Depth-Anything-V2-Base-hf'))
    z=build_fused_portrait_heightfield(n,depth.predict_relative_relief(rgb),a)
    del depth
    release()
    alb=recover(dec.fg_decontaminated_lin,a,n,seg)[0]
    skin,cloth=prob_parts(seg,a)
    return dict(rgb=rgb,a=a,n=n,z=z.height_px,seed=20260,alb=alb,skin=skin,cloth=cloth,face=seg[...,3],
                fine=refine(alb,seg,a,dec.fg_decontaminated_lin))


def finish(b,c,nocast,detector):
    """Same quantization points as S7, S9, S10 mild, S11 natural."""
    a=b['a'];bg=c.background_srgb;d=c.dominant_dir;rad=c.radiance_sh;irr=c.irradiance_sh
    ev,stats=meter(b,rad,irr);k=stats['concentration']
    if d[2]<.08 or k<.045:
        vis=np.ones_like(a);pre=nocast
    else:
        vis=visibility(b['z'],a,d,cone(k),'cuda')
        pre=apply_shadow(nocast,bg,b,irr,d,k,vis)
    boosted=enhance(b,pre,bg,rad,irr,vis,1.)[0]
    adjusted=apply_exposure(boosted,bg,a,ev)
    neutral=linear_to_srgb(b['fine']*a[...,None]+(1.-a[...,None])*.36)
    g,t,_,info=estimate(b,neutral)
    mild=transfer(adjusted,bg,a,.60*g,.60*t)
    # The reference custom path passes an 8-bit visibility PNG to S11.
    vv=np.rint(vis*255).astype('uint8').astype('float32')/255.
    points=detector.detect_5landmarks(b['rgb'])
    bundle=prepare(b,mild,rad,vv,points)
    final,loss=compose(mild,bundle,1.)
    return final,dict(exposure=stats,old_light=info,gloss=bundle[-1],diffuse_loss=loss)


def render(resources,files,key,yaw,out):
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('推理需要一张可见的 CUDA 空卡。')
    cv2.setNumThreads(2);torch.set_num_threads(2)
    print('1/3 人物分区、抠图与几何估计',flush=True)
    b=subject(files['portrait'],resources)
    c=light(*b['a'].shape,photo=files.get('photo'),hdr=files.get('hdr'),sh=files.get('sh'),
            sh_key=key,background=files.get('background'),yaw=yaw)
    print('2/3 球谐引导与 IC-Light FC',flush=True)
    guide,rad=prior(b,c)
    fg=make_grey127_foreground(linear_to_srgb(b['alb']),b['a'])
    padded,crop=square(fg,True);light_pad,_=square(guide)
    side='left' if c.dominant_dir[0]<0 else 'right'
    prompt=f'natural indoor lighting from the {side}, realistic portrait, natural skin texture, detailed face'
    engine=ICLightEngine(mode='fc',weights_root=str(resources/'weights'))
    generated=engine.relight_fc(fg_127_uint8=padded,init_guide_uint8=light_pad,prompt=prompt,
        steps=20,cfg=2.,lowres_denoise=.52,highres_denoise=.22,seed=20260)[crop].copy()
    del engine
    release()
    print('3/3 身份保护、投影、曝光与自然高光',flush=True)
    nocast=face_aware(combine(b,c,guide,rad,generated),b)
    detector=ArcFaceEvaluator(weights_dir=str(resources/'weights/buffalo_l'))
    final,info=finish(b,c,nocast,detector)
    Image.fromarray(final).save(out/'relit.png',compress_level=2)
    Image.fromarray(render_diffuse_sphere_preview(c.irradiance_sh)).save(out/'light.png')
    return dict(seed=20260,direction_strength=1.0,delight=.60,gloss_level='natural',
                shape=list(final.shape),direction=c.dominant_dir.tolist(),input_type=c.source_type,**info)
