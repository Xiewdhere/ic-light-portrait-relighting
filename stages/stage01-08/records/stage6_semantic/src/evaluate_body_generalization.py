"""CPU diagnostics for stage 5. No ground-truth images are assumed.
Face matching only compares the source to its own outputs. No embeddings are saved.
Row-wise outer thirds of the lower foreground are a proxy, not semantic body labels.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['USE_TF'] = '0'
import sys
from pathlib import Path
import csv
import json
import argparse
import cv2
import numpy as np
from PIL import Image
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from arcface_and_metrics import ArcFaceEvaluator


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def Y(im):
    c = im.astype(np.float32)/255
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4) @ np.array([.2126,.7152,.0722],np.float32)


def masks(alpha, start):
    # Exclude uncertain boundaries and split each scanline separately so a tilted
    # or off-centre torso does not simply get assigned to a single side.
    fg = cv2.erode((alpha>=248).astype('uint8'), np.ones((7,7),np.uint8)) > 0
    fg[:round(start*len(fg))] = False
    a, b = np.zeros_like(fg), np.zeros_like(fg)
    for row in np.flatnonzero(fg.sum(axis=1)>=36):
        xs = np.flatnonzero(fg[row]); count = len(xs)//3
        a[row,xs[:count]] = True
        b[row,xs[-count:]] = True
    if min(a.sum(), b.sum())<250:
        raise ValueError('Insufficient reliable foreground')
    return fg,a,b


def score_pair(face, ref, pred, k_ref):
    # Never silently count a fallback to fixed alignment as independent redetection.
    if k_ref is None:
        return None, None
    aligned, matrix = face.align_face_112(ref, k_ref)
    feature = face.extract_embedding_from_112(aligned)
    def score(im):
        return round(float(feature @ face.extract_embedding_from_112(im)),5)
    fixed = score(cv2.warpAffine(pred,matrix,(112,112)))
    kp = face.detect_5landmarks(pred,score_thresh=.25)
    if kp is None:
        return None, fixed
    return score(face.align_face_112(pred,kp)[0]), fixed


def evaluate(data,out):
    with (data/'sources.csv').open(encoding='utf-8-sig') as f:
        samples = list(csv.DictReader(f))
    result=[]
    face = ArcFaceEvaluator(weights_dir=str(SRC.parent/'weights'/'buffalo_l'))
    for row in samples:
        pid = row['case']; d=out/pid
        source=image(d/'input.png')
        kps=face.detect_5landmarks(source)
        a=image(d/'alpha.png')[:,:,0]
        body,left,right=masks(a,float(row['body_start_frac']))
        record={'case':pid,'pexels_id':row['pexels_id'],'body_start_frac':row['body_start_frac'],
                'body_px':int(body.sum()),'each_side_px':int(left.sum()),
                'ref_eye_distance_px':None if kps is None else round(float(np.linalg.norm(kps[0]-kps[1])),2)}
        lights={}
        for side in ('L','R'):
            final=image(d/f'{side}_relit.png')
            base=image(d/f'{side}_nocast.png')
            assert source.shape==base.shape==final.shape
            ind,fix=score_pair(face,source,final,kps)
            record[f'{side}_arcface_ind']=ind
            record[f'{side}_arcface_fixed']=fix
            lights[side]=Y(final)
            delta=Y(base)-lights[side]
            # Fraction darkened by at least 10% of pre-cast Y, AND .005 absolute.
            cast=(delta>=np.maximum(.1*Y(base),.005)) & body
            record[f'{side}_cast_pct']=round(float(100*cast.sum()/body.sum()),3)
            # Absolute left-right imbalance in final image, sensitive to albedo and pose.
            record[f'{side}_outer_L_minus_R_EV']=round(float(np.log2((.01+lights[side][left].mean())/(.01+lights[side][right].mean()))),4)
        shift=np.log2((lights['L']+.01)/(lights['R']+.01))
        record['left_response_EV']=round(float(np.median(shift[left])),4)
        record['right_response_EV']=round(float(np.median(-shift[right])),4)
        record['both_respond']=int(record['left_response_EV']>0 and record['right_response_EV']>0)
        record['final_side_flips']=int(record['L_outer_L_minus_R_EV']>0 and record['R_outer_L_minus_R_EV']<0)
        result.append(record)
        print(pid,ind,fix,record['left_response_EV'],record['right_response_EV'],record['both_respond'],record['final_side_flips'])
    with (out/'body_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=result[0].keys());w.writeheader();w.writerows(result)
    summary={'portraits':len(result),'relit_images':2*len(result),'body_both_respond':sum(r['both_respond'] for r in result),
             'body_final_side_flips':sum(r['final_side_flips'] for r in result)}
    for stat in ('arcface_ind','arcface_fixed','cast_pct'):
        values=[r[f'{s}_{stat}'] for r in result for s in ('L','R') if r[f'{s}_{stat}'] is not None]
        summary[stat]={'n':len(values),'mean':round(float(np.mean(values)),5) if values else None,
                       'min':min(values,default=None),'max':max(values,default=None)}
    print(summary)
    (out/'body_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=SRC.parent/'data'/'body_generalization')
    parser.add_argument('--out',type=Path,default=SRC.parent/'outputs'/'stage5_body_generalization')
    args=parser.parse_args()
    cv2.setNumThreads(2)
    evaluate(args.data,args.out)
