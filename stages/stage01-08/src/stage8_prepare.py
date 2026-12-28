"""Reuse the unchanged stage-6/7 portrait loader, intercepting intermediates for matched ablations."""
import sys,os,gc
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
import run_body_generalization as v2
from run_stage3_experiments import build_polar_conds,load_portrait_stage2_bundle
import stage6_person as sp
import stage6_segment as seg
import stage6_fit as fit
import geometry_cast_shadow as geo
import torch


def capture(s):
    aux={};orig=geo._poisson_fft_neumann
    def intercept(p,q,*args,**kwargs):
        prior=kwargs.get('z_prior')
        if prior is not None:aux['prior']=prior.copy()
        return orig(p,q,*args,**kwargs)
    def recover(raw,a,n,sem):
        aux['raw']=raw;aux['sem']=sem
        return fit.recover(raw,a,n,sem)
    with patch.object(geo,'_poisson_fft_neumann',intercept),patch.object(sp,'recover',recover):
        b=sp.load_subject(source(s))
    assert int(b['seed'])==SEED and b['a'].shape==(768,768)
    a=b['a'];prior=aux.pop('prior');z=np.maximum(prior-np.percentile(prior[a>.25],3),0.)*np.clip(a/.25,0.,1.)
    edge=np.clip(1.-np.abs(a-.35)/.35,0.,1.);z=z*(1.-.6*edge)+.6*edge*cv2.GaussianBlur(z,(5,5),1.1)
    b.update(aux);b['z_depth']=z.astype(np.float32)
    # Same recovery code but a single unlabelled material and no skin-specific donor.
    neutral=np.zeros_like(b['sem']);neutral[...,4]=1.
    with patch.object(fit,'cloth_materials',lambda rgb,w:[w]):
        g=fit.recover(b['raw'],a,b['n'],neutral)[0]
        import stage6_refine as fine
        with patch.object(fine,'cloth_materials',lambda rgb,w:[w]):
            b['global_fine']=fine.refine(g,neutral,a,b['raw'])
    b['global_alb']=g
    return b


def main():
    cv2.setNumThreads(2);assert torch.cuda.is_available() and torch.cuda.device_count()==1
    conds=build_polar_conds(); dest=OUT/'conditions';dest.mkdir(parents=True,exist_ok=True)
    save(dest/'dark.png',np.full((768,768,3),24,np.uint8))
    for tag,(key,code,angle) in SIDES.items():
        gt,_,c,_=conds[key];assert gt==code
        np.savez(dest/f'{tag}.npz',radiance_sh=c.radiance_sh,irradiance_sh=c.irradiance_sh)
        now=lighting(tag)
        assert np.allclose(now.dominant_dir,c.dominant_dir,atol=1e-8) and np.allclose(now.irradiance_sh,c.irradiance_sh)
        assert np.all(now.background_srgb==24)
        print(tag,code,angle,now.dominant_dir)
    for s in SUBJECTS:
        done=CACHE/f'{s}.ready'
        if done.exists():continue
        b=capture(s);print('LOADED',s,flush=True)
        np.savez(CACHE/f'{s}_features.npz',**b)
        for key,im in [('input',b['rgb']),('matte',v2.unit(b['a'])),('face',v2.unit(b['face']))]: save(OUT/'masks'/f'{s}_{key}.png',im)
        # Replay the fourth-stage v2 control with the original 750 px features and depth.
        old=load_portrait_stage2_bundle(str(ROOT),'POLAR',f'POLAR_{s}_C13_even-light')
        depth=v2.MonocularDepthExtractor(weights_dir=str(ROOT/'weights/Depth-Anything-V2-Base-hf'))
        z4=geo.build_fused_portrait_heightfield(old['normals_cam'],depth.predict_relative_relief(old['rgb']),old['alpha']).height_px
        del depth;v2.release()
        for tag,(key,_,_) in SIDES.items():
            c=lighting(tag);maps={}
            for kind in ('full','depth_only','no_bias'):
                z=b['z_depth'] if kind=='depth_only' else b['z']
                maps[kind]=geo.raymarch_soft_cast_shadows(z,b['n'],b['a'],c.dominant_dir,cone_angle_deg=7.,num_rays=16,num_steps=56,receiver_plane_bias=kind!='no_bias').visibility_fg
            maps['M5v2']=geo.raymarch_soft_cast_shadows(z4,old['normals_cam'],old['alpha'],conds[key][2].dominant_dir,cone_angle_deg=2.2,num_rays=16,num_steps=56,receiver_plane_bias=True).visibility_fg
            assert all(np.isfinite(x).all() and x.min()>=0. and x.max()<=1.00001 for x in maps.values())
            np.savez(visfile(s,tag),**maps)
            print('VIS',s,tag,flush=True)
        done.touch();del b,old;gc.collect()
    write_json(OUT/'protocol.json',dict(subjects=SUBJECTS,lights=SIDES,background_srgb=24,stage7_seed=SEED,strength=STRENGTH,methods=LABELS,
        source_sha256={s:digest(source(s)) for s in SUBJECTS},frozen_code_sha256={p.name:digest(p) for p in sorted((ROOT/'src').glob('*.py')) if p.name.startswith(('stage6_','stage7_')) or p.name in ('geometry_cast_shadow.py','normal_and_sh_prior.py','lighting_adapter.py','arcface_and_metrics.py','iclight_relighter.py','quotient_fidelity_fusion.py','foreground_matting.py')}))
    print('PREPARED')


if __name__=='__main__':main()
