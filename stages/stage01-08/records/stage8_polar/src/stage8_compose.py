"""Matched interventions. Do not read reference images in this module."""
import sys,argparse
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
import stage6_render as core
from stage7_render import enhance
from stage8_generate import inputs
from geometry_cast_shadow import CastShadowResult,apply_geometry_cast_shadow_to_relit
from lighting_adapter import srgb_to_linear
from run_stage3_experiments import build_polar_conds,load_portrait_stage2_bundle
from normal_and_sh_prior import render_physical_sh_prior_relit
from quotient_fidelity_fusion import fuse_relighting_quotient_dichromatic


def historical(s,tag,vis):
    key=SIDES[tag][0]; c=build_polar_conds()[key][2]
    b=load_portrait_stage2_bundle(str(ROOT),'POLAR',f'POLAR_{s}_C13_even-light')
    a,n=b['alpha'],b['normals_cam'];bg=c.background_srgb
    _,_,m1=render_physical_sh_prior_relit(b['fg_clean_lin'],n,a,b['shading_in'],c,use_bokeh_bg=False)
    m2=load(OLD/f'polar_{s}_{key}_M2_vanilla_fc.png')
    m3=load(OLD/f'polar_{s}_{key}_M3_guided_fc_raw.png')
    q=fuse_relighting_quotient_dichromatic(fg_clean_lin=b['fg_delit_lin'],gen_relit_srgb=m3,alpha=a,target_bg_srgb=bg,
            normals_cam=n,dominant_dir=c.dominant_dir,blinn_sheen_weight=.14)
    m5=apply_geometry_cast_shadow_to_relit(q.relit_fg_lin,n,a,bg,CastShadowResult(vis,np.ones_like(a),None),
            c.dominant_dir,key_rgb=(1.08,1.05,1.),ambient_rgb=(.02,)*3,shading_damping=.12,wall_shadow_strength=0.)
    m3_display=core.composite_linear(srgb_to_linear(m3),bg,a)
    return {'input':b['rgb'],'M1':m1,'M2':m2,'M3':m3_display,'M4':q.composited_srgb,'M5v2':m5}


def forward(s,tag,b,c,maps,raw,variant):
    b=inputs(b,variant)
    if variant=='no_refine':b=dict(b,fine=b['alb'])
    guide,rad=core.prior(b,c)
    vkey=variant if variant in ('no_bias','depth_only') else 'full'
    v=maps[vkey] if variant!='no_cast' else np.ones_like(b['a'])
    vis=CastShadowResult(v,np.ones_like(v),None) if variant!='no_cast' else None
    if variant in ('no_ic','no_quotient'):
        # Feeding rolloff(rad) makes log gain exactly zero, i.e. bypasses IC-Light and its quotient.
        # Feeding the original IC result instead of the quotient changes only the residual's source.
        surrogate=core.rolloff(rad) if variant=='no_ic' else srgb_to_linear(raw)
        with patch.object(core,'fuse_relighting_quotient_dichromatic',return_value=SimpleNamespace(relit_fg_lin=surrogate)):
            _,pre=core.compose(b,c,guide,rad,raw,vis,False)
    else:
        _,pre=core.compose(b,c,guide,rad,raw,vis,False)
    src=pre if variant=='no_face' else core.face_aware(pre,b)
    out=enhance(b,src,c.background_srgb,c.radiance_sh,c.irradiance_sh,v,0. if variant=='S6' else STRENGTH)[0]
    return out


def main():
    cv2.setNumThreads(2)
    parser=argparse.ArgumentParser();parser.add_argument('--subset',nargs='+',choices=LABELS);args=parser.parse_args()
    keep=args.subset or tuple(LABELS)
    for s in SUBJECTS:
        b=person(s)
        for tag in SIDES:
            d=folder(s,tag);d.mkdir(parents=True,exist_ok=True);c=lighting(tag)
            with np.load(visfile(s,tag),allow_pickle=False) as z:maps=dict(z)
            if any(v in keep for v in BASES):
                for method,im in historical(s,tag,maps['M5v2']).items():
                    if method in keep: save(d/(method+'.png'),resize(im))
            for variant in ('S7',*ABLATIONS):
                if variant not in keep: continue
                raw_key=variant if variant in ('no_delight','global_fit','ramp_guide') else 'full'
                raw=load(CACHE/f'{s}_{tag}_{raw_key}.png')
                im=forward(s,tag,b,c,maps,raw,variant)
                path=d/(variant+'.png')
                if variant in ('S6','S7'):
                    diff=np.abs(im.astype('int16')-load(path).astype('int16'))
                    assert diff.max()==0,(path,diff.max(),diff.mean())
                else: save(path,im)
            print(s,tag,'MATCHED',len(keep))
    if all((folder(s,t)/(m+'.png')).is_file() for s in SUBJECTS for t in SIDES for m in LABELS):
        write_json(OUT/'prediction_hashes.json',{str(p.relative_to(OUT)):digest(p) for p in sorted((OUT/'predictions').glob('*/*.png'))})
    print('COMPOSE_DONE')


if __name__=='__main__':main()
