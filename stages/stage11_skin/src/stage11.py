"""S11 is an opt-in layer after S10 mild (or S9); never opens a GT photograph."""
import sys,json,argparse
from pathlib import Path
import cv2,numpy as np
SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
from stage9 import ROOT, OUT as S9, cases, digest, record, read, write
from stage10 import OUT as S10
from stage10_field import estimate,transfer
from stage11_prepare import CACHE
from stage11_skin import prepare,compose,LEVELS
from arcface_and_metrics import ArcFaceEvaluator

OUT=ROOT/'outputs/stage11_skin'


def data(p):
    with np.load(p/'reference/person.npz',allow_pickle=False) as z:b=dict(z)
    with np.load(p/'reference/custom_light.npz',allow_pickle=False) as z:rad=z['radiance_sh']
    return b,rad


def render(p,comparison,dest,detector,*,delight=.60,visibility=None,check=None):
    if not 0<=delight<=1:raise ValueError('De-light strength out of range')
    if dest.exists():raise FileExistsError(dest)
    b,rad=data(p);ref=p/'reference';src=b['rgb'];a=b['a']
    settings=json.loads((comparison/'settings.json').read_text())
    assert settings['baseline_sha256']==digest(p/'custom_new.png') and settings['input_sha256']==digest(p/'input.png')
    assert np.array_equal(src,read(p/'input.png'))
    if visibility is None:
        file=comparison/'new_vis.png'
        if file.is_file():
            visibility=read(file)[...,0].astype('float32')/255.
        elif comparison.resolve().parent==(S9/'ppm').resolve():
            # The historic PPM batch omitted visualizations. Use only its verified map.
            vf=CACHE/(comparison.resolve().name+'.npy')
            if not vf.is_file() or not (CACHE/'hashes.json').is_file():
                raise FileNotFoundError('Run bash src/stage11.sh prepare before reusing PPM archives')
            if digest(vf)!=json.loads((CACHE/'hashes.json').read_text()).get(vf.name):
                raise ValueError('PPM visibility hash mismatch')
            visibility=np.load(vf,allow_pickle=False)
        else:
            raise FileNotFoundError('Need the complete S9 single-image comparison folder, including new_vis.png')
    base=read(comparison/'S9.png')
    if delight:
        g,t,_,_=estimate(b,read(ref/'neutral_refined.png'))
        base=transfer(base,read(ref/'custom_background.png'),a,delight*g,delight*t)
    if check is not None and not np.array_equal(base,read(check)):
        raise RuntimeError('Different baseline: '+str(check))
    pts=detector.detect_5landmarks(src)
    bundle=prepare(b,base,rad,visibility,pts); info=bundle[-1]
    info.update(delight=delight,levels=LEVELS,input_sha256=digest(p/'input.png'),s9_sha256=digest(comparison/'S9.png'),diffuse_loss={})
    dest.mkdir(exist_ok=False,parents=True)
    for name,level in LEVELS.items():
        im,loss=compose(base,bundle,level); info['diffuse_loss'][name]=loss
        assert im.shape==base.shape and np.array_equal(base[bundle[2]==0],im[bundle[2]==0])
        if level==0:assert np.array_equal(im,base)
        write(dest/(name+'.png'),im)
    record(dest/'settings.json',info)
    return info


def batch(dest,detector,preview):
    dest.mkdir(exist_ok=False,parents=True)
    records={}; vv=json.loads((CACHE/'hashes.json').read_text()); h9=json.loads((S9/'hashes.json').read_text())
    h10=json.loads((S10/'mild_hashes.json').read_text())
    frozen={f.name:digest(f) for f in (SRC/'stage11.py',SRC/'stage11_skin.py',SRC/'stage11.sh',SRC/'stage10_field.py',SRC/'stage9_shadow.py')}
    record(dest/'protocol.json',dict(levels=LEVELS,delight=.60,code=frozen,preview=preview,source_list=digest(S10/'ppm_keep.txt')))
    counts={'skip':0,'total':0}
    for g,k,p in cases():
        if preview and k not in ('030_L','030_R','031_R','033_L','072_polar','035_blocky','069_polar','029_polar','B04_blocky','B06_polar'):continue
        c=S9/g/k; target=dest/g/k; check=None; v=None
        assert digest(c/'S9.png')==h9[g+'/'+k+'/S9.png']
        if g=='ppm':
            check=S10/g/k/'mild.png'; assert digest(check)==h10['ppm/'+k+'/mild.png']
            vf=CACHE/(k+'.npy'); assert digest(vf)==vv[vf.name]
            v=np.load(vf,allow_pickle=False)
        elif g in ('polar','cheek'):check=S10/g/k/'S9.png'
        info=render(p,c,target,detector,visibility=v,check=check)
        for tag in LEVELS:
            image=target/(tag+'.png'); records[str(image.relative_to(dest))]=digest(image)
        if info['skip']:print('SKIP',g,k,info['skip']);counts['skip']+=1
        counts['total']+=1
        if preview or counts['total']%12==0:print('OK',g,k,info['diffuse_loss'])
    assert len(records)==(30 if preview else 198)
    record(dest/'hashes.json',records);print('COMPLETE',counts)


if __name__=='__main__':
    cv2.setNumThreads(2)
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='mode',required=True)
    sp=sub.add_parser('batch'); sp.add_argument('--out',default=OUT,type=Path);sp.add_argument('--preview',action='store_true')
    sp=sub.add_parser('reuse');sp.add_argument('source',type=Path);sp.add_argument('comparison',type=Path);sp.add_argument('out',type=Path);sp.add_argument('--delight',type=float,default=.60)
    a=ap.parse_args();det=ArcFaceEvaluator(weights_dir=str(ROOT/'weights/buffalo_l'))
    if a.mode=='batch':batch(a.out,det,a.preview)
    else:print(render(a.source,a.comparison,a.out,det,delight=a.delight))
