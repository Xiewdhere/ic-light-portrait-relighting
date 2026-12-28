"""Reproducible checks: light I/O, the two pre-render diffuse estimators and white-cloth protection.
The perturbations are applied to linear project foreground RGB. Normals, geometry, parsing
and matte are identical for both views. No perturbed photo is used in a rendered example.
"""
from pathlib import Path
import csv,sys,json
import numpy as np
from PIL import Image
import cv2
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from stage6_fit import recover, CACHE,ROOT,OUT,LUMA
from stage6_refine import refine
from stage6_light import light,read_sh,examples,key_fraction
from lighting_adapter import from_directional_light,linear_to_srgb
from normal_and_sh_prior import restore_clipped_skin_highlights, estimate_input_portrait_sh,build_delit_intrinsic_foreground


def test_light():
    stage1=ROOT/'outputs/stage1_lighting_preview'
    cases=examples(ROOT)
    hdr=light(768,512,**cases['hdr'])
    f=stage1/'blocky_photo_studio_2k_sh_yaw0.npz'
    sh=light(768,512,sh=f,background=stage1/'blocky_photo_studio_2k_bg_bokeh_yaw0.png')
    assert np.allclose(sh.irradiance_sh,hdr.irradiance_sh,atol=1e-7)
    np.testing.assert_array_equal(sh.background_srgb,hdr.background_srgb)
    irr=read_sh(f,'irradiance_sh')[1]
    assert np.allclose(irr,hdr.irradiance_sh)
    for az,tag in [(-36,'left36'),(36,'right36')]:
        sh2=light(768,512,sh=stage1/'polar_calibrated_directional_sh.npz',sh_key=tag+'_irradiance_sh')
        assert np.allclose(sh2.irradiance_sh,from_directional_light(0,az).irradiance_sh)
    try: read_sh(f,'dominant_dir')
    except ValueError: pass
    else: raise AssertionError('Rejected wrong key')
    try: light(640,400,hdr=f,sh=f)
    except ValueError: pass
    else: raise AssertionError('Conflicting light inputs')
    meta={}
    for name,kw in cases.items():
        c=light(768,512,**kw)
        assert c.background_srgb.shape==(768,512,3) and np.all(np.isfinite(c.radiance_sh))
        meta[name]=dict(source={k:v.name for k,v in kw.items()},dominant_xyz=c.dominant_dir.round(5).tolist(),first_moment=round(key_fraction(c),5))
    meta['exr_to_stage1_sh_max_difference']=float(np.max(np.abs(irr-hdr.irradiance_sh)))
    print('Light inputs OK:',meta)
    (OUT/'light_tests.json').write_text(json.dumps(meta,indent=2))


def legacy(raw,n,a):
    fixed=restore_clipped_skin_highlights(raw,n,a)
    _,sh=estimate_input_portrait_sh(fixed,n,a)
    return build_delit_intrinsic_foreground(raw,n,a,sh)


def diff(x,y,mask):
    # Remove one overall exposure scalar; compare spatial patterns, in exposure stops.
    d=np.log2(((x@LUMA)[mask]+.001)/((y@LUMA)[mask]+.001))
    # Preserve the original MAD. A bimodal, near-binary shadow can give MAD~0 solely
    # because one side occupies >50% of the mask. Also report centered RMS across ALL pixels.
    return round(float(np.median(np.abs(d-np.median(d)))),5),round(float(np.std(d)),5)


def controlled():
    rows=[]
    for i in range(1,11):
        pid=f'B{i:02}'
        with np.load(CACHE/f'{pid}_geo.npz',allow_pickle=False) as z:
            raw,n,a=z['raw'],z['n'],z['a']
        sem=np.load(CACHE/f'{pid}_sem.npy',allow_pickle=False).astype('float32')
        ok=(a>.98)&((raw@LUMA)>.025)&(sem[...,2:5].sum(2)>.72)
        assert ok.sum()>1000
        # Identical attenuation range. No added saturation or clipping. Profiles chosen
        # independently of the estimated surface normals and of the fitting features.
        h,w=a.shape; u,v=np.meshgrid(np.linspace(-1,1,w,dtype='float32'),np.linspace(-1,1,h,dtype='float32'))
        profiles={'broad':np.sin(1.45*u+.27*v), 'hard':np.tanh((.82*u+.57*v-.04)/.015)}
        for kind,t in profiles.items():
            p=raw*(.60+.37*t)[...,None]; q=raw*(.60-.37*t)[...,None]
            baseline=diff(p,q,ok)
            before=diff(legacy(p,n,a),legacy(q,n,a),ok)
            aa=recover(p,a,n,sem)[0]; bb=recover(q,a,n,sem)[0]
            coarse=diff(aa,bb,ok)
            after=diff(refine(aa,sem,a,p),refine(bb,sem,a,q),ok)
            rows.append(dict(case=pid,profile=kind,valid_px=int(ok.sum()),perturbed_EV=baseline[0],previous_EV=before[0],coarse_EV=coarse[0],semantic_EV=after[0],
                             perturbed_rms_EV=baseline[1],previous_rms_EV=before[1],coarse_rms_EV=coarse[1],semantic_rms_EV=after[1]))
            print(pid,kind,baseline,before,after)
        if i==4:
            old=restore_clipped_skin_highlights(raw,n,a)
            alb,corrected,repair,_,_=recover(raw,a,n,sem)
            rect=np.zeros_like(ok);rect[380:480,175:330]=True
            rgb=linear_to_srgb(raw); rect&=(a>.99)&(rgb.min(2)>=220)&(np.ptp(rgb,axis=2)<=15)
            stats={}
            for tag,im in [('input',rgb),('previous',linear_to_srgb(old)),('new',linear_to_srgb(corrected))]:
                s=im[rect].astype(float)
                stats[tag]=dict(count=len(s),changed=int(np.any(s!=rgb[rect],axis=1).sum()),median=np.median(s,axis=0).tolist(),median_R_minus_B=float(np.median(s[:,0]-s[:,2])))
            Image.fromarray(linear_to_srgb(old)).save(OUT/'B04'/'previous_restore.png')
            (OUT/'white_test.json').write_text(json.dumps(stats,indent=2))
            print('WHITE',stats)
    with (OUT/'relight_stress.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    for kind in profiles:
        rr=[r for r in rows if r['profile']==kind]
        for suffix in ['_EV','_rms_EV']:
            print(kind,suffix,'mean',*[round(np.mean([r[k+suffix] for r in rr]),5) for k in ('perturbed','previous','semantic')],
                  'improved',sum(r['semantic'+suffix]<r['previous'+suffix] for r in rr))


if __name__=='__main__':
    cv2.setNumThreads(2)
    test_light();controlled()
