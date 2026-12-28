"""Recover the exact S9 occlusion for PPM only; don't modify the archived experiment."""
import sys,json
from pathlib import Path
import cv2,numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage9 import OUT as S9,ROOT,cases,HeightFields,digest,record,visibility,cone
from stage9_exposure import light_meter

CACHE=ROOT/'cache/stage11'


def main():
    cv2.setNumThreads(2);torch.set_num_threads(2)
    if torch.cuda.device_count()!=1:raise RuntimeError('Expected one idle GPU')
    fields=HeightFields('cuda'); hashes={};CACHE.mkdir(exist_ok=True,parents=True)
    for group,key,p in cases():
        if group!='ppm':continue
        ref=p/'reference'; path=CACHE/(key+'.npy');s=json.loads((S9/group/key/'settings.json').read_text())
        assert digest(p/'input.png')==s['input_sha256']
        with np.load(ref/'person.npz',allow_pickle=False) as pack:b=dict(pack)
        with np.load(ref/'custom_light.npz',allow_pickle=False) as pack:d=pack['dominant_dir'];rad=pack['radiance_sh']
        k=light_meter(rad)[1];assert np.allclose(d,s['dir']) and abs(cone(k)-s['cone'])<1e-5
        if path.exists():v=np.load(path,allow_pickle=False)
        else:
            v=visibility(fields.get(b,None),b['a'],d,cone(k),fields.device)
        for t in (.95,.5,.2):
            actual=float((v[b['a']>.98]<t).mean());expected=s['new_vis_lt_'+str(t)]
            if abs(actual-expected)>1e-5:raise RuntimeError((key,t,actual,expected))
        if not path.exists():
            with path.open('xb') as f:np.save(f,v,allow_pickle=False)
        hashes[path.name]=digest(path)
        if len(hashes)%10==0:print('CHECKED',len(hashes),key)
    assert len(hashes)==52
    record(CACHE/'hashes.json',hashes);print('PPM_VIS_READY',len(hashes))


if __name__=='__main__':main()
