"""New portraits, stage-4 v2 pipeline. Run from project root, after sourcing env.sh:
venv/bin/python -I -u src/run_body_generalization.py --data data/body_generalization
Outputs exclude light probes. A single per-image seed is shared by the two directions.
Use a fresh --out directory for a different input set or changes to the models/settings.
"""
from pathlib import Path
import argparse
import os
import csv
import gc
import hashlib
import sys
import time

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
for var in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
    os.environ[var] = '1'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
import cv2
import numpy as np
import torch
# Isolated Python on titan sees timm 0.4 in the base env. Expose only the pre-existing
# timm 1.x package used by stage 2, never a photo directory or the whole user site.
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
import site
spec = PathFinder.find_spec('timm', [site.getusersitepackages()])
if spec and spec.origin and (Path(spec.origin).parent / 'layers').is_dir():
    timm = module_from_spec(spec)
    sys.modules['timm'] = timm
    spec.loader.exec_module(timm)
from timm.layers import DropPath, to_2tuple, trunc_normal_
from PIL import Image, ImageOps
from foreground_matting import PortraitMattingExtractor, decontaminate_foreground, composite_linear
from normal_and_sh_prior import (PortraitNormalEstimator, estimate_input_portrait_sh,
    restore_clipped_skin_highlights, build_delit_intrinsic_foreground, render_physical_sh_prior_relit)
from geometry_cast_shadow import (MonocularDepthExtractor, build_fused_portrait_heightfield,
    raymarch_soft_cast_shadows, apply_geometry_cast_shadow_to_relit)
from iclight_relighter import ICLightEngine, make_grey127_foreground
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic
from lighting_adapter import from_directional_light, linear_to_srgb
from run_bonus_geometry_relighting import make_studio_plaster_wall_bg, STUDIO_AMBIENT_RGB

KEY = (1.12, 1.07, 1.00)
LONG = 768
LIGHTS = [('L', -42, 'left'), ('R', 42, 'right')]


def save(p, a):
    assert a.dtype == np.uint8
    Image.fromarray(a).save(p, compress_level=2)


def unit(a):
    return np.rint(255 * np.clip(a, 0, 1)).astype(np.uint8)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def prepare(data, out, rows):
    subjects = {}
    for i, row in enumerate(rows):
        pid, idx = row['case'], row['pexels_id']
        assert idx.isdecimal() and pid == f'B{i+1:02}'
        f = data / 'inputs' / idx / (idx+'.jpg')
        d = out / pid
        d.mkdir(exist_ok=True)
        fingerprint = hashlib.sha256(f.read_bytes()).hexdigest()
        stamp = d / 'input.sha256'
        if stamp.exists() and stamp.read_text().strip() != fingerprint:
            raise RuntimeError(f'Input changed: choose a fresh --out for {pid}')
        stamp.write_text(fingerprint+'\n')
        with Image.open(f) as im:
            assert im.format == 'JPEG' and im.width * im.height < 12_000_000
            im = ImageOps.exif_transpose(im).convert('RGB')
            assert im.height >= im.width
            w = round(LONG * im.width / im.height)
            rgb = np.array(im.resize((w,LONG),Image.Resampling.LANCZOS))
        save(d / 'input.png', rgb)
        subjects[pid] = dict(rgb=rgb, d=d, seed=20260 + i*10)
    return subjects


def geometry(subjects):
    print('[1/4] portrait matte')
    matte = PortraitMattingExtractor(weights_root=str(ROOT/'weights'))
    for pid, b in subjects.items():
        dec = decontaminate_foreground(b['rgb'], matte.extract_alpha(b['rgb']), lambda0=.08)
        b.update(alpha=dec.alpha, clean=dec.fg_decontaminated_lin)
        save(b['d']/'alpha.png',unit(b['alpha']))
        print('matte',pid, b['rgb'].shape, round(float(dec.alpha.mean()),4))
    del matte
    release()
    print('[2/4] DSINE and input light')
    dsine = PortraitNormalEstimator(torch_home=str(ROOT/'cache'/'torch'))
    for pid,b in subjects.items():
        a = b['alpha']
        n, norm_vis = dsine.predict_normals(b['rgb'],a)
        clean = restore_clipped_skin_highlights(b['clean'], n, a)
        _, shading = estimate_input_portrait_sh(clean,n,a)
        delit = build_delit_intrinsic_foreground(b['clean'],n,a,shading)
        b.update(n=n, clean=clean, shading=shading, delit=delit)
        save(b['d']/'normals.png',norm_vis)
        print('normals',pid)
    del dsine
    release()
    print('[3/4] depth and screened Poisson')
    depth = MonocularDepthExtractor(weights_dir=str(ROOT/'weights'/'Depth-Anything-V2-Base-hf'))
    for pid,b in subjects.items():
        z = build_fused_portrait_heightfield(b['n'],depth.predict_relative_relief(b['rgb']),b['alpha'])
        b['z'] = z.height_px
        save(b['d']/'depth.png',z.depth_vis_srgb)
        print('depth',pid,z.metric_scale_px)
    del depth
    release()


def pad_square(im, grey=False):
    h,w = im.shape[:2]
    pad = (h-w)//2
    mode = cv2.BORDER_CONSTANT if grey else cv2.BORDER_REPLICATE
    return cv2.copyMakeBorder(im,0,0,pad,h-w-pad,mode,value=(127,127,127))


def relight(subjects, out):
    print('[4/4] M5 v2 two directions; no per-image tuning')
    cache = out/'cache_ic'
    cache.mkdir(exist_ok=True)
    engine = None
    for pid,b in subjects.items():
        a,n,d = b['alpha'], b['n'], b['d']
        h,w = a.shape
        pad = (h-w)//2
        fg127 = make_grey127_foreground(linear_to_srgb(b['delit']), a)
        for tag,az,side in LIGHTS:
            cond = from_directional_light(26.,az,light_rgb=KEY,ambient_rgb=STUDIO_AMBIENT_RGB,bg_size=w)
            l = cond.dominant_dir
            bg = make_studio_plaster_wall_bg(h,w,l)
            cond.background_srgb = cond.background_bokeh_srgb = bg
            _,_,prior = render_physical_sh_prior_relit(b['clean'],n,a,b['shading'],cond,use_bokeh_bg=False)
            raw_file = cache / f'{pid}_{tag}.png'
            if not raw_file.exists():
                if engine is None:
                    engine = ICLightEngine(mode='fc',weights_root=str(ROOT/'weights'))
                square = engine.relight_fc(fg_127_uint8=pad_square(fg127,True),init_guide_uint8=pad_square(prior),
                    prompt=f'crisp directional studio key light from upper {side}, natural skin sheen, detailed face',
                    steps=20,cfg=2.,lowres_denoise=.52,highres_denoise=.22,seed=b['seed'])
                raw = square[:,pad:pad+w].copy()
                save(raw_file,raw)
            else:
                with Image.open(raw_file) as im:
                    raw = np.array(im.convert('RGB'))
            assert raw.shape == prior.shape
            def fuse(im, sheen):
                return fuse_relighting_quotient_dichromatic(fg_clean_lin=b['delit'],gen_relit_srgb=im,alpha=a,
                    target_bg_srgb=bg,phys_ref_srgb=prior,normals_cam=n,dominant_dir=l,blinn_sheen_weight=sheen).relit_fg_lin
            base = .55*fuse(prior,.13) + .45*fuse(raw,.14)
            shadows = raymarch_soft_cast_shadows(b['z'],n,a,l,cone_angle_deg=3.2,num_rays=16,num_steps=56,
                wall_offset_frac=.085,device='cuda',receiver_plane_bias=True)
            final = apply_geometry_cast_shadow_to_relit(base,n,a,bg,shadows,l,key_rgb=KEY,
                ambient_rgb=STUDIO_AMBIENT_RGB,shading_damping=.12,wall_shadow_strength=.42)
            assert np.isfinite(base).all() and np.isfinite(shadows.visibility_fg).all()
            save(d/f'{tag}_nocast.png',composite_linear(base,bg,a))
            save(d/f'{tag}_relit.png',final)
            save(d/f'{tag}_shadow.png',shadows.shadow_vis_srgb)
            print('RENDER_OK',pid,tag,'seed',b['seed'],'peak MiB',round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs'/'stage5_body_generalization')
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expose exactly one idle GPU'
    print('Using',os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_name())
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.data/'sources.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and len(set(r['pexels_id'] for r in rows)) == 10
    subjects = prepare(args.data, args.out, rows)
    geometry(subjects)
    relight(subjects,args.out)
    print('STAGE5_COMPLETE',len(rows)*len(LIGHTS),round(time.monotonic()-start,1),'s')
