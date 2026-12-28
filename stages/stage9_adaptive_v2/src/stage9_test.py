"""Analytic fixtures independent of any measured portrait or real target lighting."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import cv2
import torch
import run_body_generalization
from geometry_cast_shadow import raymarch_soft_cast_shadows as legacy
from stage9_shadow import visibility, apply_shadow
from stage9_exposure import meter, apply_exposure, light_meter
from lighting_adapter import from_directional_light, linear_to_srgb, srgb_to_linear


def main():
    cv2.setNumThreads(2); torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    a = np.ones((144,192),np.float32); z = a*5
    n = np.zeros((*a.shape,3),dtype=np.float32);n[...,2] = 1
    for deg in [0,36,81]:
        l = from_directional_light(0,deg,bg_size=32); d=l.dominant_dir
        old = legacy(z,n,a,d,cone_angle_deg=7,num_rays=16,device=device).visibility_fg
        v = visibility(z,a,d,7,device)
        print('PLANE',deg,'old mean',float(old.mean()),'new min/max',float(v.min()),float(v.max()))
        assert v.min()==v.max()==1 and old.mean()<.95
    # A vertical ridge of height 20 with a 45 degree light casts 20 px to the left.
    z[:,96:102]+=20
    for sign in (1,-1):
        d=from_directional_light(0,45*sign,bg_size=32).dominant_dir
        v=visibility(z,a,d,0,device,rays=1)
        row=v[72]; xs=np.flatnonzero(row<.5)
        expected=np.arange(76,96) if sign==1 else np.arange(102,122)
        iou=len(np.intersect1d(xs,expected))/len(np.union1d(xs,expected))
        print('RIDGE',45*sign,'predicted',xs[0],xs[-1],'expected',expected[0],expected[-1],'IoU',round(iou,3))
        assert iou>=.75 and not (row[96:102]<.5).any()
        assert (row[107:] if sign==1 else row[:91]).min()>.99
    # A convex cheek profile cannot cast onto itself beyond its terminator.
    # The last expression dips below the ray before a detached second ridge;
    # an infinite tangent-plane bias would also discard that true blocker.
    x=np.arange(a.shape[1],dtype=np.float32)[None,:]
    d=from_directional_light(0,45,bg_size=32).dominant_dir
    curved=a*(180.-.012*(x-115.)**2)
    v=visibility(curved,a,d,0,device,rays=1)
    assert v[12:-12,12:170].min()>.99
    split=a*(10+2*np.clip(x-30.,0,16))
    split[:,72:84]+=48.
    v=visibility(split,a,d,0,device,rays=1)
    assert v[72,40]<.05, float(v[72,40])
    print('CONVEX / DETACHED passed',float(v[72,40]))
    # Back-facing key, no phantom blocker outside the matte, no pixel drift on backdrop.
    assert visibility(z,a,np.array([0.,0.,-1.]),7,device).min()==1
    a[:,:48]=0; z[:,:48]=100
    v=visibility(z,a,np.array([-.8,0.,.6]),7,device)
    assert v[:,:90].min()==1
    ref = np.full(n.shape,124,dtype=np.uint8); bg=ref.copy(); bg[:,:48]=180
    ref[:,:48]=180
    b=dict(a=a,n=n,rgb=ref,skin=a,face=a)
    l = from_directional_light(0,36,ambient_rgb=(.02,)*3,bg_size=32)
    ev,info=meter(b,l.radiance_sh,l.irradiance_sh)
    assert info['incident_ev']<0 and not info['input_lift_ev']
    assert abs(info['ambient_estimate']-.02)<1.e-5
    assert np.array_equal(apply_exposure(ref,bg,a,0*ev),ref)
    assert np.array_equal(apply_shadow(ref,bg,b,l.irradiance_sh,l.dominant_dir,.8,np.ones_like(a)),ref)
    for stops in [-2.,1.25]:
        r=apply_exposure(ref,bg,a,stops*np.ones_like(a))
        assert np.array_equal(r[a==0],ref[a==0]) and r.max()<255 and np.ptp(r,axis=2).max()==0
    # A dark photo with no bright background is not sufficient evidence to lift the subject.
    dim=np.full(n.shape,45,np.uint8); b.update(rgb=dim)
    unif=np.zeros((3,9)); unif[:,0]=np.sqrt(4*np.pi)*.62
    assert not np.any(meter(b,unif,unif)[0]); dim[a==0]=209
    assert meter(b,unif,unif)[1]['input_lift_ev']>0
    print('OK no phantom blockers, neutral gain, absolute energy, dark-light gating, background, highlight shoulder')


if __name__=='__main__': main()
