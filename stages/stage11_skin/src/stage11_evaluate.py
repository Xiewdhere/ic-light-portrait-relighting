"""Same input-based regions as S8 and P1. Only this file and gallery read OLAT GT."""
from pathlib import Path
import sys,argparse,json
import cv2,torch,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage11 import OUT,ROOT,SRC,LEVELS,cases,data,digest,record,read
from stage7_check import regions,lum
import stage8_evaluate as p8
from stage8_evaluate import write_csv,avg,contrast
from arcface_and_metrics import ArcFaceEvaluator,PerceptualMetricEvaluator
from evaluate_body_generalization import score_pair


def bright_stats(y,m):
    q50,q99=np.percentile(y[m],[50,99]);return float(np.log2((q99+.005)/(q50+.005)))


def texture(y,z,m):
    # Proxy only: consistency with the existing small-scale pattern, not a
    # demonstration of detail recovery in clipped parts of the input.
    def hp(v):
        a=np.log2(v+.005);return (a-cv2.GaussianBlur(a,(0,0),1.4))[m]
    p=hp(y);q=hp(z)
    return float(p@q/max(float(np.linalg.norm(p)*np.linalg.norm(q)),1.e-8))


def high_mask(y,mask):
    ix=np.flatnonzero(mask);n=max(1,len(ix)//20)
    sel=ix[np.argpartition(y.ravel()[ix],-n)[-n:]];m=np.zeros(y.size,bool);m[sel]=True
    return m.reshape(y.shape)


def evaluate(out):
    cv2.setNumThreads(2);torch.set_num_threads(2)
    protocol=json.loads((out/'protocol.json').read_text()); assert not protocol['preview']
    assert all(digest(SRC/k)==h for k,h in protocol['code'].items())
    expected=json.loads((out/'hashes.json').read_text());assert len(expected)==198
    assert all(digest(out/name)==h for name,h in expected.items())
    print('FROZEN_OK',len(expected))
    d=out/'metrics';d.mkdir(exist_ok=True); records=[]; polar=[];moves=[]
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l')); lp=PerceptualMetricEvaluator(device='cpu')
    for g,key,path in cases():
        sub=out/g/key;info=json.loads((sub/'settings.json').read_text());b,rad=data(path)
        src=b['rgb'];fg,face,torso,left,right=regions(b);base=read(sub/'off.png');yo=lum(base)
        face_in=cv2.erode(face.astype('uint8'),np.ones((5,5),np.uint8))>0
        pts=arc.detect_5landmarks(src);assert pts is not None
        outside=(b['a']<=.92)|(b['skin']<=.35)|(b['cloth']>=.15)|(b['face']<=.32)
        sign=int(-np.sign(info['direction'][0]))
        if g=='polar':
            s,t=key.split('_');target=read(p8.OUT/'references'/(key+'.png'))
            ref=read(p8.source(s)); kp=arc.detect_5landmarks(ref); masks=p8.region(s); m=masks[1];gt=lum(target)
            gt_bright=high_mask(gt,m);gt_range=bright_stats(gt,m)
        for tag in LEVELS:
            pix=read(sub/(tag+'.png'));y=lum(pix); ev=contrast(y,left,right)
            delta=y-yo; v=delta[face]
            assert np.array_equal(pix[outside],base[outside]) and not np.any((pix==255)&(base<255))
            if g=='polar':
                im=p8.resize(pix);yp=lum(im);bright=high_mask(yp,m)
                score=p8.evaluate_one(pix,target,ref,masks,kp,arc,lp)
                loc=float((bright & gt_bright).sum()/(bright | gt_bright).sum())
                top_error=float(np.abs(yp[gt_bright]-gt[gt_bright]).mean())
                polar.append(dict(case=key,variant=tag,**score,bright_iou=loc,gt_bright_mae=top_error,
                   range_error_ev=abs(bright_stats(yp,m)-gt_range),range_ev=bright_stats(yp,m),gt_range_ev=gt_range))
            ind,fix=score_pair(arc,src,pix,pts) if g=='ppm' else (None,None)
            high=np.maximum(delta,0)*face
            if tag!='off':
                l=float(high[left].sum());r=float(high[right].sum())
                moves.append(dict(group=g,case=key,variant=tag,sign=sign,added_L=l,added_R=r,expected=int(sign*(l-r)>0),
                   gain_fraction_on_lit_side=(l if sign>0 else r)/max(l+r,1.e-9)))
            records.append(dict(group=g,case=key,variant=tag,arc_ind=ind,arc_fixed=fix,sign=sign,lr_ev=ev,
                   hit=int(ev*sign>0),clear=int(ev*sign>.10),p99_gain=float(np.percentile(v,99)),
                   face_y_change_pct=float(100*v.mean()/max(yo[face].mean(),.001)),
                   mean_abs_code=float(np.abs(pix[face].astype(float)-base[face]).mean()),
                   face_texture_cos=texture(y,yo,face_in),clip_new=int(((pix==255)&(base<255)).sum()),
                   outside_change=int(np.any(base[outside]!=pix[outside],axis=1).sum()),changed=int(np.any(pix!=base))))
        if g=='polar' or len(records)%30==0: print('SCORED',g,key,flush=True)
    assert (len(records),len(polar),len(moves))==(198,18,132)
    summary=[]; pp=[]
    for tag in LEVELS:
        r=[x for x in polar if x['variant']==tag]
        a=dict(variant=tag,**{k:avg(r,k) for k in ('raw_fg_psnr','aligned_fg_psnr','hist_psnr','hist_ssim','hist_lpips','arc_fixed','lr_error_ev','raw_face_luma_ratio','bright_iou','gt_bright_mae','range_error_ev','range_ev','gt_range_ev')})
        summary.append(a);print('POLAR',a)
        r=[x for x in records if x['group']=='ppm' and x['variant']==tag];assert len(r)==52
        row=dict(variant=tag,n=len(r),detected=sum(x['arc_ind'] is not None for x in r),changed=sum(x['changed'] for x in r),
              hits=sum(x['hit'] for x in r),clear=sum(x['clear'] for x in r),max_abs_mean_y_change_pct=max(abs(x['face_y_change_pct']) for x in r),
              **{k:avg(r,k) for k in ('arc_ind','arc_fixed','face_y_change_pct','p99_gain','mean_abs_code','face_texture_cos','clip_new','outside_change')})
        pp.append(row);print('PPM',row)
        if tag!='off':
            r=[x for x in moves if x['group']=='polar' and x['variant']==tag]
            print('LIT_SIDE',tag,sum(x['expected'] for x in r),'/6',avg(r,'gain_fraction_on_lit_side'))
    for name,items in [('diagnostics',records),('polar_cases',polar),('polar_summary',summary),('ppm_summary',pp),('direction',moves)]:write_csv(d/(name+'.csv'),items)
    print('EVALUATION_DONE')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=OUT);evaluate(ap.parse_args().out)
