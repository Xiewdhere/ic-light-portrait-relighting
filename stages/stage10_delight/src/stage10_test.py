"""Neutral-layer stress test on the frozen ten development portraits. No paired GT."""
from pathlib import Path
import sys,argparse
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage10 import ROOT,OUT
from stage6_fit import recover,prob_parts,LUMA
from stage6_refine import refine
from stage6_face import face_aware
from stage10_field import estimate,transfer
from stage8_evaluate import write_csv
from lighting_adapter import linear_to_srgb,srgb_to_linear


def tests(out):
    cv2.setNumThreads(2); rows=[]; cache=ROOT/'cache/stage6'
    for i in range(1,11):
        pid=f'B{i:02}'
        with np.load(cache/f'{pid}_geo.npz',allow_pickle=False) as z:a,raw,n=z['a'],z['raw'],z['n']
        sem=np.load(cache/f'{pid}_sem.npy').astype('float32');skin,cloth=prob_parts(sem,a)
        fg=(a>.98)&((raw@LUMA)>.025)&(sem[...,2:5].sum(2)>.72)
        masks={'person':fg,'face':fg&(sem[...,3]>.65),'cloth':fg&(cloth>.7)}
        h,w=a.shape;u,v=np.meshgrid(np.linspace(-1,1,w,dtype='float32'),np.linspace(-1,1,h,dtype='float32'))
        # Keep S6 convention for the first two fields. The third is a harder slatted cast.
        profiles={'broad':np.sin(1.45*u+.27*v),'hard':np.tanh((.82*u+.57*v-.04)/.015),
                  'slats':np.tanh(9*np.sin(22*v-4*u))}
        gray=np.full_like(raw,156,dtype='uint8')
        for tag,s in profiles.items():
            versions=[]
            for sign in (1,-1):
                j=raw*(.60+sign*.37*s[...,None])
                orig=linear_to_srgb(j);b=dict(rgb=orig,a=a,skin=skin,cloth=cloth,face=sem[...,3])
                base=refine(recover(j,a,n,sem)[0],sem,a,j)
                neutral=linear_to_srgb(base*a[...,None]+.36*(1.-a[...,None]))
                g,t,proxy,stats=estimate(b,neutral)
                imp=linear_to_srgb(proxy);new=transfer(imp,gray,a,g,t)
                assert np.array_equal(transfer(imp,gray,a,0*g,0*t),imp)
                versions.append([np.log2(.005+srgb_to_linear(im)@LUMA) for im in (orig,imp,new)])
            for label,m in masks.items():
                if m.sum()<200:continue
                vals=[float(np.std((l-r)[m])) for l,r in zip(*versions)]
                rows.append(dict(case=pid,profile=tag,region=label,input_ev=vals[0],s9proxy_ev=vals[1],s10proxy_ev=vals[2]))
        print('TESTED',pid)
    out.mkdir(exist_ok=True,parents=True);write_csv(out/'stress.csv',rows); summary=[]
    for tag in profiles:
        for label in masks:
            rs=[r for r in rows if (r['profile'],r['region'])==(tag,label)]
            if not rs:continue
            stats=dict(profile=tag,region=label,n=len(rs),improved=sum(r['s10proxy_ev']+1e-6<r['s9proxy_ev'] for r in rs),
                  worse=sum(r['s10proxy_ev']>r['s9proxy_ev']+1e-6 for r in rs),**{k:float(np.mean([r[k] for r in rs])) for k in ('input_ev','s9proxy_ev','s10proxy_ev')})
            summary.append(stats);print(stats)
    write_csv(out/'stress_summary.csv',summary)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=OUT/'metrics');tests(a.parse_args().out)
