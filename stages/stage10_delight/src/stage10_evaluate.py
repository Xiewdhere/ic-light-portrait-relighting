"""Evaluate all fixed inputs against original stage 9; photo IDs only appear in scoring."""
import sys,json,csv,argparse
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage10 import cases, OUT, S9, ROOT, read, digest, record
from stage10_local import boxes
from stage7_check import regions,lum
from stage8_evaluate import contrast,write_csv
from evaluate_body_generalization import score_pair
from arcface_and_metrics import ArcFaceEvaluator
from stage6_face import face_aware
from lighting_adapter import srgb_to_linear


def avg(rows,k):
    vals=[float(r[k]) for r in rows if r[k] is not None];return round(float(np.mean(vals)),6) if vals else None


def evaluate(out):
    cv2.setNumThreads(2)
    hashes=json.loads((out/'hashes.json').read_text())
    assert len(hashes)==132 and all(digest(out/k)==h for k,h in hashes.items())
    from stage10 import SRC
    assert all(digest(SRC/k)==h for k,h in json.loads((out/'protocol.json').read_text())['frozen'].items())
    results=out/'metrics';results.mkdir(exist_ok=True)
    raw=[]; checks=[]; byimg=[]; seen=set()
    with (S9/'metrics/ppm_cases.csv').open(encoding='utf-8-sig') as f: prev={r['case']:r for r in csv.DictReader(f) if r['method']=='S9'}
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l'))
    for g,k,src in cases():
        p=out/g/k;info=json.loads((p/'settings.json').read_text()); same=not info['changed']
        with np.load(src/'reference/person.npz',allow_pickle=False) as pack:b=dict(pack)
        fg,face,body,left,right=regions(b);ref=b['rgb'];yin=lum(ref); in_lr=contrast(yin,left,right)
        if info['input_sha256'] not in seen:
            n=read(src/'reference/neutral_refined.png'); proxy=face_aware(n,b)
            byimg.append(dict(first_case=k,group=g,face_level=info['face_strength'],body_level=info['body_strength'],area_pct=info['active_pct'],
                raw_lr=in_lr,neutral_lr=contrast(lum(n),left,right),protected_lr=contrast(lum(proxy),left,right),
                corrected_lr=contrast(lum(read(p/'recovered.png') if not same else proxy),left,right)))
            seen.add(info['input_sha256'])
        s9=read(p/'S9.png');s10=read(p/'S10.png');assert same==np.array_equal(s9,s10)
        assert np.array_equal(s9[b['a']<=.76],s10[b['a']<=.76]); assert np.array_equal(s9,read(S9/g/k/'S9.png'))
        points=arc.detect_5landmarks(ref) if not same and g=='ppm' else None
        lamp=json.loads((S9/g/k/'settings.json').read_text())['dir'][0]; sign=int(-np.sign(lamp))
        for method,im in [('S9',s9),('S10',s10)]:
            y=lum(im); lr=contrast(y,left,right)
            a=af=None
            if g=='ppm':
                if method=='S9' or same:
                    a,af=float(prev[k]['arc']),float(prev[k]['arc_fixed'])
                    assert abs(lr-float(prev[k]['final_ev']))<1.e-5
                else:a,af=score_pair(arc,ref,im,points)
                for area,diff in boxes(im,k).items():
                    checks.append(dict(case=k,patch=area,method=method,original_ev=boxes(ref,k)[area],signed_ev=diff,abs_ev=abs(diff)))
            raw.append(dict(group=g,case=k,method=method,identical=int(same),lr_ev=lr,sign=sign,hit=int(sign*lr>0),clear=int(sign*lr>.1),
                arc=a,arc_fixed=af,face_y=float(np.median(y[face])),clip_pct=100*float(np.mean(im[fg].max(1)==255)),
                changed_pct=100*float(np.mean(np.any(s10[fg]!=s9[fg],axis=1))),changed_face_pct=100*float(np.mean(np.any(s10[face]!=s9[face],axis=1)))))
    summary=[]
    for tag in ('all','blocky','polar','changed'):
        for method in ('S9','S10'):
            rs=[r for r in raw if r['method']==method and r['group']=='ppm' and (tag=='all' or r['case'].endswith('_'+tag) or (tag=='changed' and not r['identical']))]
            summary.append(dict(subset=tag,method=method,n=len(rs),changed=sum(not r['identical'] for r in rs),detect=sum(r['arc'] is not None for r in rs),
                arc=avg(rs,'arc'),arc_fixed=avg(rs,'arc_fixed'),hits=sum(r['hit'] for r in rs),clear=sum(r['clear'] for r in rs),clip_pct=avg(rs,'clip_pct')))
    assert len(byimg)==32 and len(raw)==132 and len(checks)==20
    for key,r in [('cases',raw),('summary',summary),('local',checks),('inputs',byimg)]:write_csv(results/(key+'.csv'),r)
    for tag in ('polar','body','cheek','ppm'):
        rs=[r for r in raw if r['group']==tag and r['method']=='S10']
        print(tag,'unchanged',sum(r['identical'] for r in rs),'/',len(rs))
    for row in summary:print(row)
    for r in raw:
        if r['group']=='ppm' and r['method']=='S10' and (not r['clear'] or r['case'].startswith(('029','068','069'))):print(r['case'],round(r['lr_ev'],3),r['arc'])
    print('EVALUATED')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=OUT);evaluate(a.parse_args().out)
