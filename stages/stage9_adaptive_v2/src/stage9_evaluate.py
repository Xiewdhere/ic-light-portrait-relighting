"""Frozen Stage 8 / P1 region definitions. Only scoring reads paired targets."""
import csv,json,sys,argparse
from pathlib import Path
import cv2,numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage9 import ROOT,OUT,METHODS,cases,digest,record,read
import stage8_evaluate as p8
from stage7_check import regions,lum
from evaluate_body_generalization import score_pair
from arcface_and_metrics import ArcFaceEvaluator,PerceptualMetricEvaluator


def average(rs,key):
    vals=[x[key] for x in rs if x[key] is not None]
    return round(float(np.mean(vals)),6) if vals else None


def verify(out):
    expected=json.loads((out/'hashes.json').read_text())
    assert len(expected)==264
    for name,h in expected.items():
        if digest(out/name)!=h:raise ValueError('Changed prediction '+name)
    protocol=json.loads((out/'protocol.json').read_text())
    assert protocol['cases']==[g+'/'+k for g,k,_ in cases()]
    assert protocol['source_list_sha']==digest(ROOT/'outputs/p1_indep/ppm_keep.txt')
    for name in ('stage9.py','stage9_shadow.py','stage9_exposure.py'):
        assert protocol['code'][name]==digest(ROOT/'src'/name),name


def scores_polar(out,arc):
    net=PerceptualMetricEvaluator(device='cpu'); rows=[]
    for group,key,p in cases():
        if group!='polar':continue
        s,t=key.split('_'); rgb=read(p8.source(s)); mask=p8.region(s); face=mask[1]
        kp=arc.detect_5landmarks(rgb)
        gt=read(p8.DATA/'references'/f'POLAR_{s}_C13_light-{p8.SIDES[t][1]}.png')
        for method in METHODS:
            im=read(out/group/key/(method+'.png'))
            scores=p8.evaluate_one(im,gt,rgb,mask,kp,arc,net)
            scores['abs_face_exposure_ev']=abs(float(np.log2(scores['raw_face_luma_ratio'])))
            scores['raw_face_psnr']=p8.psnr(p8.resize(im).astype('float32')/255.,gt.astype('float32')/255.,face)
            rows.append(dict(case=key,method=method,**scores))
    base={r['case']:r for r in rows if r['method']=='S7'}
    keys=(*p8.KEYS,'abs_face_exposure_ev','raw_face_psnr')
    with (p8.OUT/'final_six.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            for k in p8.KEYS:
                assert abs(base[r['pair']][k]-float(r[k]))<.0002,('Baseline drift',r['pair'],k)
    summary=[]
    for m in METHODS:
        rs=[r for r in rows if r['method']==m]; assert len(rs)==6
        row=dict(method=m,n=len(rs),**{k:average(rs,k) for k in keys},direction_hits=sum(r['direction_same'] for r in rs))
        for k,sign in [('raw_fg_psnr',1),('abs_face_exposure_ev',-1),('lr_error_ev',-1),('hist_lpips',-1),('arc_fixed',1)]:
            row[k+'_wins_vs_s7']=sum(sign*(r[k]-base[r['case']][k])>1e-6 for r in rs)
        summary.append(row);print('POLAR',row)
    return rows,summary


def cheek_ratio(im,side):
    # Same normalized crop and same trace as check_cheek_profiles.py; measured
    # here on S7/S9, not on the compressed, differently scaled stage-4 JPEG.
    h,w=im.shape[:2]; u,v=(.2,.56) if side=='R' else (.44,.8)
    zone=im[round(.28*h):round(.80*h),round(u*w):round(v*w)]
    y=lum(cv2.resize(zone,(277,400),interpolation=cv2.INTER_AREA))
    row=np.arange(224,317); trace=(105,110,115,125,130) if side=='R' else (172,160,155,145,145)
    col=np.rint(np.interp(row,[224,250,276,302,316],trace)).astype(int)
    def strip(dx):return float(np.median(y[row[:,None],col[:,None]+dx+np.arange(-3,4)]))
    return {f'ratio_{dx}':strip(0)/max(strip(dx*(-1 if side=='R' else 1)),1.e-6) for dx in (14,18,22)}


def diagnostics(out,arc):
    rows=[]; checks=[]; body=[]; old={}
    with (ROOT/'outputs/p1_indep/metrics/samples.csv').open() as f:
        for r in csv.DictReader(f):old[f"{int(r['id']):03d}_{r['light']}"]=r
    for g,key,path in cases():
        if g=='polar':continue
        dest=out/g/key; stats=json.loads((dest/'settings.json').read_text())
        with np.load(path/'reference/person.npz',allow_pickle=False) as p: b=dict(p)
        rgb=b['rgb'];fg,face,torso,left,right=regions(b); points=arc.detect_5landmarks(rgb)
        ref_y=lum(rgb); input_ev=p8.contrast(ref_y,left,right)
        for m in METHODS:
            im=read(dest/(m+'.png'));y=lum(im)
            if g=='cheek':
                checks.append(dict(case=key,method=m,**cheek_ratio(im,key[-1])))
            elif g=='body':
                no=lum(read(dest/('S9_no_cast.png' if m in ('S9','exposure') else 'no_cast.png')))
                mask=torso
                dist=np.log2((no+.005)/(y+.005))
                body.append(dict(case=key,method=m,vis_lt_095=stats[('new' if m in ('S9','shadow') else 'old')+'_vis_lt_0.95'],
                     vis_lt_05=stats[('new' if m in ('S9','shadow') else 'old')+'_vis_lt_0.5'],
                     torso_darkened_01_pct=100*float((dist[mask]>.1).mean()),torso_p99_drop_ev=float(np.percentile(dist[mask],99)),
                     torso_median_drop_ev=float(np.median(dist[mask])),torso_mean_drop_ev=float(dist[mask].mean())))
            else:
                ev=p8.contrast(y,left,right); ind,fix=score_pair(arc,rgb,im,points); sign=np.sign(-stats['dir'][0])
                if m=='S7':
                    assert abs(float(old[key]['new_face_LR_ev'])-ev)<.0001
                    assert abs(float(old[key]['new_arcface'])-ind)<.0002
                rows.append(dict(case=key,method=m,light=key.split('_')[1],arc=ind,arc_fixed=fix,input_ev=input_ev,final_ev=ev,
                    target_sign=int(sign),same_side=int(ev*sign>0),clear_side=int(ev*sign>.10),
                    face_mean_y=float(y[face].mean()),face_median_y=float(np.median(y[face])),input_lift_ev=stats['input_lift_ev'],
                    fg_clip_pct=100*float((im[fg].max(1)==255).mean())))
    summary=[]
    for m in METHODS:
        for lamp in ('blocky','polar','both'):
            rs=[r for r in rows if r['method']==m and (lamp=='both' or r['light']==lamp)]
            assert len(rs)==(52 if lamp=='both' else 26)
            row=dict(method=m,light=lamp,n=len(rs),arc=average(rs,'arc'),arc_fixed=average(rs,'arc_fixed'),
                detected=sum(r['arc'] is not None for r in rs),arc_min=min(r['arc'] for r in rs if r['arc'] is not None),
                hits=sum(r['same_side'] for r in rs),hits_above_01=sum(r['clear_side'] for r in rs),
                signed_strength=float(np.mean([r['target_sign']*r['final_ev'] for r in rs])),mean_clip_pct=average(rs,'fg_clip_pct'))
            summary.append(row)
            if lamp=='both':print('PPM',row)
    return rows,summary,body,checks


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT); args=parser.parse_args(); out=args.out
    cv2.setNumThreads(2); torch.set_num_threads(2)
    verify(out); print('HASHES_VERIFIED')
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l'))
    polar,summary=scores_polar(out,arc)
    d=out/'metrics';d.mkdir(exist_ok=True)
    p8.write_csv(d/'polar_cases.csv',polar);p8.write_csv(d/'polar_summary.csv',summary)
    ppm,overall,body,cheeks=diagnostics(out,arc)
    for k,rs in [('ppm_cases',ppm),('ppm_summary',overall),('body',body),('cheek',cheeks)]:p8.write_csv(d/(k+'.csv'),rs)
    print('EVALUATED',len(polar),len(ppm),len(body),len(cheeks))


if __name__=='__main__':main()
