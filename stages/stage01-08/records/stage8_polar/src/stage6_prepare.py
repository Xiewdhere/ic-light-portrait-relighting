"""Freeze the input, BiRefNet, DSINE, depth and the v2 visibility maps for controlled tests."""
import sys
from pathlib import Path
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
import run_body_generalization as v2
import csv
import numpy as np
import cv2
import torch
from PIL import Image
from geometry_cast_shadow import raymarch_soft_cast_shadows, build_fused_portrait_heightfield
from lighting_adapter import from_directional_light

ROOT=SRC.parent
CACHE=ROOT/'cache/stage6'
OUT=ROOT/'outputs/stage6_semantic'
DATA=ROOT/'data/body_generalization'


def main():
    cv2.setNumThreads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    with (DATA/'sources.csv').open(encoding='utf-8-sig') as f:
        subjects=v2.prepare(DATA,OUT,list(csv.DictReader(f)))
    matte=v2.PortraitMattingExtractor(weights_root=str(ROOT/'weights'))
    for key,b in subjects.items():
        dec=v2.decontaminate_foreground(b['rgb'],matte.extract_alpha(b['rgb']))
        b.update(a=dec.alpha,raw=dec.fg_decontaminated_lin)
        v2.save(b['d']/'alpha.png',v2.unit(b['a']))
        old=ROOT/'outputs/stage5_body_generalization'/key
        for fname in ('input.png','alpha.png'):
            with Image.open(old/fname) as ref,Image.open(b['d']/fname) as now:
                if not np.array_equal(np.asarray(ref),np.asarray(now)):
                    raise RuntimeError(f'Input/matte mismatch: {key} {fname}')
        print('MATCH',key)
    del matte,dec
    v2.release()
    dsine=v2.PortraitNormalEstimator(torch_home=str(ROOT/'cache/torch'))
    for b in subjects.values():
        b['n'],nv=dsine.predict_normals(b['rgb'],b['a'])
        v2.save(b['d']/'normals.png',nv)
    del dsine
    v2.release()
    depth=v2.MonocularDepthExtractor(weights_dir=str(ROOT/'weights/Depth-Anything-V2-Base-hf'))
    for key,b in subjects.items():
        z=build_fused_portrait_heightfield(b['n'],depth.predict_relative_relief(b['rgb']),b['a'])
        v2.save(b['d']/'depth.png',z.depth_vis_srgb)
        np.savez(CACHE/(key+'_geo.npz'),rgb=b['rgb'],a=b['a'],n=b['n'],raw=b['raw'],z=z.height_px,seed=b['seed'])
        for tag,az,_ in v2.LIGHTS:
            l=from_directional_light(26.,az,light_rgb=v2.KEY,ambient_rgb=v2.STUDIO_AMBIENT_RGB).dominant_dir
            sh=raymarch_soft_cast_shadows(z.height_px,b['n'],b['a'],l,cone_angle_deg=3.2,num_rays=16,num_steps=56,wall_offset_frac=.085)
            np.savez(CACHE/f'{key}_{tag}_vis.npz',fg=sh.visibility_fg,wall=sh.visibility_wall)
            v2.save(b['d']/f'{tag}_shadow.png',sh.shadow_vis_srgb)
        print('GEOMETRY',key)
    print('GEOMETRY_DONE',len(subjects))


if __name__=='__main__': main()
