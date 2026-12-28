"""Fixed 60% strength ablation. No method selected per subject or lamp."""
from pathlib import Path
import sys,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage10 import cases,render,read,write,ROOT,S9,OUT,record,digest
from stage7_check import lum,regions
from stage8_evaluate import write_csv,contrast
from stage10_local import boxes
from stage9_gallery import sheet,photo
from arcface_and_metrics import ArcFaceEvaluator
from evaluate_body_generalization import score_pair
import numpy as np
import cv2
cv2.setNumThreads(2)


def run():
    arc=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l'))
    with (OUT/'metrics/cases.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    original={r['case']:r for r in rows if r['method']=='S9'}
    res=[];areas=[];hashes={};inputs={}
    for group,k,p in cases():
        if group!='ppm':continue
        inputs[k]=p; d=OUT/group/k
        old=original[k]
        if int(old['identical']):
            a=read(d/'S9.png');write(d/'mild.png',a)
            ind,fix,lr=float(old['arc']),float(old['arc_fixed']),float(old['lr_ev'])
        else:
            test=ROOT/'cache/stage10/mild'/k
            render(p,S9/group/k,test,.60);a=read(test/'S10.png');write(d/'mild.png',a)
            with np.load(p/'reference/person.npz') as z:b=dict(z)
            ref=b['rgb'];fg,f,t,l,r=regions(b);lr=contrast(lum(a),l,r)
            ind,fix=score_pair(arc,ref,a,arc.detect_5landmarks(ref))
            assert np.array_equal(read(d/'S9.png')[b['a']==0],a[b['a']==0])
        hashes['ppm/'+k+'/mild.png']=digest(d/'mild.png')
        sign=int(old['sign']);res.append(dict(case=k,changed=1-int(old['identical']),arc=ind,arc_fixed=fix,lr_ev=lr,hit=int(sign*lr>0),clear=int(sign*lr>.1)))
        for tag,v in boxes(a,k).items():areas.append(dict(case=k,patch=tag,signed_ev=v,abs_ev=abs(v)))
    assert len(res)==len(hashes)==52 and len(areas)==10
    write_csv(OUT/'metrics/mild.csv',res);write_csv(OUT/'metrics/mild_local.csv',areas);record(OUT/'mild_hashes.json',hashes)
    print('MILD',len(res),sum(r['hit'] for r in res),sum(r['clear'] for r in res),'Arc',np.mean([r['arc'] for r in res]),'min',min((r['arc'],r['case']) for r in res))
    print('selected',[(r['case'],round(r['lr_ev'],3),r['arc']) for r in res if r['case'].startswith(('029','068','069')) or not r['clear']]); print('local',areas)
    images=[]
    for key,box in [('029_polar',(72,230,384,542)),('068_blocky',(125,315,533,723)),('069_blocky',(161,111,502,452)),('069_polar',(161,111,502,452))]:
        imgs=[photo(inputs[key]/'input.png')]+[photo(OUT/'ppm'/key/(name+'.png')) for name in ('S9','mild','S10')]
        images.append((f"PPM {int(key[:3])}  ·  "+('左侧单灯' if key.endswith('polar') else '右侧环境光'),[im.crop(box) for im in imgs]))
    sheet(OUT/'photos/09_strength.jpg','旧光校正强度   /   同一底图、同一曝光和投影',['原始输入','S9 未额外校正','S10 柔和 0.60','S10 完整 1.00'],images,310,310)
    print('MILD_VERIFIED')


if __name__=='__main__':run()
