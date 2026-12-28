"""Only this scoring stage and the figure generator read real OLAT target photographs.
The historical evaluator is preserved, alongside true foreground-only and face diagnostics.
"""
import sys,csv,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
from arcface_and_metrics import ArcFaceEvaluator,PerceptualMetricEvaluator
from evaluate_body_generalization import score_pair,Y
import torch


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)


def region(s):
    p=ROOT/'outputs/stage2_matting_normals_prior/portrait_cache'/f'POLAR_{s}_C13_even-light_stage2.npz'
    with np.load(p,allow_pickle=False) as z:a=z['alpha'].astype('float32')
    with np.load(CACHE/f'{s}_features.npz',allow_pickle=False) as z:fp=resize(z['face'])
    # Same high-confidence input mask in all methods, never fitted to prediction or target.
    face=(fp>.65)&(a>.98)
    y,x=np.nonzero(face);lo,hi=np.percentile(y,[20,84]);cx=np.median(x)
    rows,cols=np.indices(a.shape)
    band=face&(rows>=lo)&(rows<=hi)
    left=band&(cols<cx);right=band&~left
    assert min(left.sum(),right.sum())>2000 and a.shape==(750,750)
    return a,face,left,right


def contrast(y,left,right):
    return float(np.log2((y[left].mean()+.005)/(y[right].mean()+.005)))


def psnr(x,y,m):
    return float(-10*np.log10(max(np.mean(np.square(x[m]-y[m]),dtype=np.float64),1e-12)))


def evaluate_one(im,gt,ref,region,kps,arc,metric):
    a,face,left,right=region
    im=resize(im); assert im.shape==gt.shape==ref.shape
    pv,ss,lp,_=metric.evaluate_against_gt(im,gt,a)
    p=im.astype('float32')/255.;g=gt.astype('float32')/255.;fg=a>.5
    k=float(np.clip(np.sum(p[fg]*g[fg])/max(np.sum(p[fg]**2),1e-6),.35,2.8))
    pa=np.clip(k*p,0.,1.)
    # Cross-check the historical score (full-canvas normalisation after soft masking).
    assert abs(pv-psnr(pa*a[...,None],g*a[...,None],np.ones_like(fg)))<1e-4
    ind,aligned=score_pair(arc,ref,im,kps)
    yi=Y(im);yg=Y(gt)
    ev=contrast(yi,left,right);true=contrast(yg,left,right)
    logerr=np.log2((yi[face]+.005)/(yg[face]+.005))
    return dict(hist_psnr=pv,hist_ssim=ss,hist_lpips=lp,scale=k,raw_fg_psnr=psnr(p,g,fg),aligned_fg_psnr=psnr(pa,g,fg),
                aligned_face_psnr=psnr(pa,g,face),arc_fixed=aligned,arc_ind=ind,
                pred_lr_ev=ev,gt_lr_ev=true,lr_error_ev=abs(ev-true),direction_same=int(ev*true>0),
                face_log_rms_ev=float(np.std(logerr)),raw_face_luma_ratio=float(yi[face].mean()/yg[face].mean()))


def avg(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(values)),7) if values else None


KEYS=('hist_psnr','hist_ssim','hist_lpips','raw_fg_psnr','aligned_fg_psnr','aligned_face_psnr','arc_fixed','arc_ind','lr_error_ev','face_log_rms_ev','raw_face_luma_ratio')
SIGNS={'hist_psnr':1,'hist_ssim':1,'hist_lpips':-1,'arc_fixed':1,'lr_error_ev':-1,'raw_fg_psnr':1,'aligned_fg_psnr':1,'face_log_rms_ev':-1}


def aggregate(records,output):
    overview=[];ablation=[];per_subject=[];full=[r for r in records if r['method']=='S7']
    for v,name in {**LABELS,**EXTRAS}.items():
        rows=[r for r in records if r['method']==v]
        assert [r['pair'] for r in rows]==[r['pair'] for r in full] and len(rows)==6
        summary=dict(method=v,label=name,n=len(rows),**{key:avg(rows,key) for key in KEYS},
                     direction_hits=sum(r['direction_same'] for r in rows),arc_ind_n=sum(r['arc_ind'] is not None for r in rows),
                     mean_abs_lr_ev=round(float(np.mean([abs(r['pred_lr_ev']) for r in rows])),5),
                     gt_mean_abs_lr_ev=round(float(np.mean([abs(r['gt_lr_ev']) for r in rows])),5))
        overview.append(summary)
        print(v,*[round(summary[k],5) for k in ('hist_psnr','hist_ssim','hist_lpips','arc_fixed','lr_error_ev','raw_fg_psnr','face_log_rms_ev')],flush=True)
        for s in SUBJECTS:
            both=[r for r in rows if r['subject']==s];assert len(both)==2
            per_subject.append(dict(method=v,subject=s,**{key:avg(both,key) for key in KEYS}))
        if v in ABLATIONS:
            r=dict(removed=v,label=name)
            for k,sign in SIGNS.items():
                gain=np.array([sign*(a[k]-b[k]) for a,b in zip(full,rows)])
                r[k+'_benefit']=round(float(gain.mean()),7)
                r[k+'_wins']=int(np.sum(gain>1e-6));r[k+'_losses']=int(np.sum(gain<-1e-6))
                r[k+'_subject_wins']=int(np.sum(gain.reshape(3,2).mean(axis=1)>1e-6))
            ablation.append(r)
    write_csv(output/'by_method.csv',overview);write_csv(output/'by_subject.csv',per_subject)
    write_csv(output/'ablation.csv',ablation);write_csv(output/'final_six.csv',full)
    write_json(output/'results.json',dict(summary=overview,ablation=ablation))


def main():
    cv2.setNumThreads(2);torch.set_num_threads(2)
    # --warm computes scores of already closed branches, without publishing partial summaries.
    warm='--warm' in sys.argv
    if not warm:
        hashes=json.loads((OUT/'prediction_hashes.json').read_text());assert len(hashes)==len(LABELS)*6
        hashes.update(json.loads((OUT/'extra_hashes.json').read_text()))
        assert len(hashes)==6*(len(LABELS)+len(EXTRAS))
        assert all(digest(OUT/k)==v for k,v in hashes.items())
    assert (ROOT/'cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth').exists()
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l')); metric=PerceptualMetricEvaluator(device='cpu')
    records=[];gt_hash={};memo=CACHE/'scores';memo.mkdir(exist_ok=True)
    for s in SUBJECTS:
        ref=load(source(s));masks=region(s);kps=arc.detect_5landmarks(ref);assert kps is not None
        a,face,left,right=masks
        save(OUT/'masks'/f'{s}_eval_alpha.png',np.round(a*255).astype('uint8'))
        save(OUT/'masks'/f'{s}_eval_face.png',face.astype('uint8')*255)
        save(OUT/'masks'/f'{s}_eval_lr.png',np.stack((left,right,np.zeros_like(left)),axis=-1).astype('uint8')*255)
        for t,(_,code,az) in SIDES.items():
            key=f'{s}_{t}';real=DATA/'references'/f'POLAR_{s}_C13_light-{code}.png'
            gt=load(real);gt_hash[key]=digest(real)
            for v,label in {**LABELS,**EXTRAS}.items():
                path=(folder(s,t) if v in LABELS else OUT/'extra'/key)/(v+'.png')
                if warm and not path.is_file(): continue
                signature=hashlib.sha256((digest(path)+gt_hash[key]+digest(Path(__file__))+digest(source(s))).encode()+b''.join(mask.tobytes() for mask in masks)).hexdigest()
                stored=memo/f'{signature}.json'
                if stored.exists():scores=json.loads(stored.read_text())
                else:
                    scores=evaluate_one(load(path),gt,ref,masks,kps,arc,metric)
                    write_json(stored,scores)
                records.append(dict(pair=key,subject=s,side=t,azimuth=az,gt_code=code,method=v,label=label,**scores))
            print('SCORED',key,len(records),flush=True)
    if warm:
        print('WARMED',len(records));return
    assert len(records)==6*(len(LABELS)+len(EXTRAS))
    write_csv(OUT/'per_image.csv',records);write_json(OUT/'gt_hashes.json',gt_hash)
    aggregate(records,OUT);print('EVALUATION_DONE',len(records))


if __name__=='__main__':main()
