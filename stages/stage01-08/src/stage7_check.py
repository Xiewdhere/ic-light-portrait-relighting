"""Stage 7 diagnostics. Fix region selection to the input and never pick masks from a result.
This is a directional response diagnostic, not a measure of relighting accuracy.
"""
from pathlib import Path
import sys,argparse,csv,json,itertools
import numpy as np
import cv2
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from stage7_render import CACHE,OUT,TAGS,read,enhance,srgb_to_linear,LUMA,ROOT
from evaluate_body_generalization import score_pair
from arcface_and_metrics import ArcFaceEvaluator


def lum(x): return srgb_to_linear(x)@LUMA


def control_tests():
    work=CACHE/'B06'
    with np.load(work/'person.npz') as pack: b=dict(pack)
    src=read(work/'hdr_relit.png'); bg=read(work/'hdr_background.png')
    vis=np.load(work/'hdr_visibility.npy')
    with np.load(work/'hdr_light.npz') as pack: rad,irr=pack['radiance_sh'],pack['irradiance_sh']
    args=(b,src,bg,rad,irr,vis)
    zero=enhance(*args,0)[0]; assert np.array_equal(zero,src)
    unif=np.zeros_like(rad);unif[:,0]=1
    assert np.array_equal(src,enhance(b,src,bg,unif,unif,vis,1)[0])
    assert np.array_equal(src,enhance(b,src,bg,0*unif,0*unif,vis,1)[0])
    for bad in (-.1,2.,np.nan):
        try: enhance(*args,bad)
        except ValueError: pass
        else: raise AssertionError('invalid strength accepted')
    # Scaling all SH coefficients retains angular response at the same reference exposure.
    v=enhance(*args,1.)[0]
    vs=enhance(b,src,bg,rad*2,irr*2,vis,1.)[0]
    assert np.max(abs(v.astype(float)-vs))<=1
    print('OK zero/ambient/invalid/SH-scale invariants')


def regions(b):
    # Test on a fixed skin zone and an independent torso zone; reject silhouettes.
    a=b['a']; fg=(a>.98); face=fg&(b['face']>.65)
    if face.sum()<200: raise RuntimeError('No face measurement area')
    ys,xs=np.nonzero(face); low,high=np.percentile(ys,[20,84]);fx=np.median(xs)
    central=face&(np.arange(a.shape[0])[:,None]>=low)&(np.arange(a.shape[0])[:,None]<=high)
    left=central&(np.arange(a.shape[1])[None,:]<fx);right=central&~left
    body=fg&(np.arange(a.shape[0])[:,None]>(np.percentile(ys,98)+.08*(high-low)))
    assert left.sum()>90 and right.sum()>90 and body.sum()>300
    return fg,face,body,left,right


def evaluate(out,ids):
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l'))
    table=[];pairs=[]
    for pid in ids:
        dest=out/pid; work=CACHE/pid
        with np.load(work/'person.npz',allow_pickle=False) as z: b=dict(z)
        fg,face,body,left,right=regions(b)
        ref=b['rgb']; pts=arc.detect_5landmarks(ref)
        fixed={}
        for t in TAGS:
            old=read(dest/f'{t}_old.png');new=read(dest/f'{t}_new.png'); bg=read(dest/f'{t}_background.png')
            assert np.array_equal(old,read(work/f'{t}_relit.png'))
            assert np.array_equal(bg,read(work/f'{t}_background.png'))
            assert np.array_equal(old[b['a']<.16],new[b['a']<.16])
            fixed[t]={}; stats={'case':pid,'light':t}
            for v,pix in [('old',old),('new',new)]:
                ind,can=score_pair(arc,ref,pix,pts)
                y=lum(pix); fixed[t][v]=np.log2(.005+y)
                stats.update({v+'_arcface':ind,v+'_aligned':can,v+'_mean_y':float(y[fg].mean()),
                    v+'_face_LminusR_ev':float(np.log2((np.mean(y[left])+.005)/(np.mean(y[right])+.005))),
                    v+'_any_channel_clip_pct':float(100*(pix[fg].max(axis=1)==255).mean())})
            stats['mean_y_change_pct']=100*(stats['new_mean_y']/stats['old_mean_y']-1.)
            table.append(stats)
        for t1,t2 in itertools.combinations(TAGS,2):
            rec={'case':pid,'pair':t1+'-'+t2}
            for region,m in [('face',face),('body',body),('all',fg)]:
                for v in ('old','new'):
                    delta=fixed[t1][v][m]-fixed[t2][v][m]
                    rec[v+'_'+region+'_EV']=float(np.std(delta))
            pairs.append(rec)
    def avg(rows,key):
        x=[r[key] for r in rows if r[key] is not None]
        return round(float(np.mean(x)),5) if x else None
    summary={}
    for v in ('old','new'):
        summary[v]={k:avg(pairs,f'{v}_{k}_EV') for k in ('face','body','all')}
        summary[v].update({k:avg(table,v+'_'+k) for k in ('arcface','aligned','any_channel_clip_pct')})
        summary[v]['face_detection_count']=sum(r[v+'_arcface'] is not None for r in table)
        summary[v]['min_arcface']=min((r[v+'_arcface'] for r in table if r[v+'_arcface'] is not None),default=None)
    summary['max_abs_mean_y_change_pct']=max(abs(r['mean_y_change_pct']) for r in table)
    summary['pairs_with_more_face_change']=sum(r['new_face_EV']>r['old_face_EV'] for r in pairs)
    summary['n_pairs']=len(pairs);summary['n_renders']=len(table)
    for name,rows in [('samples',table),('pairs',pairs)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
    print('Summary',summary)
    for r in table:
        print(r['case'],r['light'],'L-R EV',round(r['old_face_LminusR_ev'],2),round(r['new_face_LminusR_ev'],2),'Arc',r['old_arcface'],r['new_arcface'],'change %',round(r['mean_y_change_pct'],3))


if __name__=='__main__':
    cv2.setNumThreads(2)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--cases',nargs='+',default=['B06','B04','B05','CFD_AF_216_NT'])
    a=p.parse_args();control_tests();evaluate(a.out,a.cases)
