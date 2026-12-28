"""Stage 10. Source-only adaptive residual illumination correction for S9 (CPU)."""
import argparse,sys,json,hashlib
from pathlib import Path
import cv2, numpy as np
SRC=Path(__file__).resolve().parent;sys.path.insert(0,str(SRC))
from stage9 import OUT as S9, ROOT, cases, read, write, digest, record
from stage10_field import estimate,transfer
from lighting_adapter import linear_to_srgb

OUT=ROOT/'outputs/stage10_delight'


def render(path,baseline,dest,strength=1.):
    if not 0.<=strength<=1.:raise ValueError('Expected strength from 0 to 1')
    ref=path/'reference'
    settings=json.loads((baseline/'settings.json').read_text())
    assert digest(path/'input.png')==settings['input_sha256']
    assert digest(path/'custom_new.png')==settings['baseline_sha256']
    with np.load(ref/'person.npz',allow_pickle=False) as q:b=dict(q)
    neutral=read(ref/'neutral_refined.png')
    gain,tint,proxy,stats=estimate(b,neutral)
    gain*=strength;tint*=strength
    old=read(baseline/'S9.png');bg=read(ref/'custom_background.png')
    alpha=b['a']; result=transfer(old,bg,alpha,gain,tint)
    assert np.array_equal(old[alpha<=.76],result[alpha<=.76])
    assert old.shape==result.shape and np.array_equal(read(path/'input.png'),b['rgb'])
    stats.update(strength=strength,changed=not np.array_equal(old,result),
                 field_hash=hashlib.sha256(gain.tobytes()+tint.tobytes()).hexdigest(),
                 input_sha256=settings['input_sha256'],s9_sha256=digest(baseline/'S9.png'))
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/'S9.png',old);write(dest/'S10.png',result)
    if stats['changed']:
        neutral0=linear_to_srgb(proxy)
        write(dest/'proxy.png',neutral0);write(dest/'recovered.png',transfer(neutral0,bg,alpha,gain,tint))
    record(dest/'settings.json',stats)
    return stats


def batch(dest,preview):
    dest.mkdir(exist_ok=False,parents=True);hashes={};byinput={};changed=0
    baseline=json.loads((S9/'hashes.json').read_text())
    for g,k,p in cases():
        if preview and not ((g=='ppm' and k[:3] in ['029','068','069','036','070','011']) or (g=='polar' and k=='030_L') or (g=='body' and k=='B04_blocky')):continue
        q=dest/g/k; s=render(p,S9/g/k,q)
        assert baseline[g+'/'+k+'/S9.png']==s['s9_sha256']
        same=byinput.setdefault(s['input_sha256'],s['field_hash']);assert same==s['field_hash'],k
        changed+=int(s['changed'])
        if s['changed'] or preview:print(g,k,*(round(s[x],3) for x in ('face_strength','body_strength','active_pct')))
        for name in ['S9','S10']:hashes[g+'/'+k+'/'+name+'.png']=digest(q/(name+'.png'))
    if not preview:assert len(hashes)==132 and len(byinput)==32
    record(dest/'hashes.json',hashes)
    record(dest/'protocol.json',dict(unique_inputs=len(byinput),field_count=len(set(byinput.values())),changed=changed,
       frozen={p.name:digest(p) for p in [SRC/'stage10.py',SRC/'stage10_field.py',SRC/'stage10.sh',SRC/'stage6_face.py']},
       baseline_hashes_sha256=digest(S9/'hashes.json')))
    print('VERIFIED',len(hashes)//2,'light cases',len(byinput),'inputs',changed,'changed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    a=argparse.ArgumentParser();sub=a.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('batch');p.add_argument('--out',default=OUT,type=Path);p.add_argument('--preview',action='store_true')
    p=sub.add_parser('reuse');p.add_argument('s7',type=Path);p.add_argument('s9',type=Path);p.add_argument('dest',type=Path);p.add_argument('--strength',type=float,default=1.)
    args=a.parse_args()
    if args.mode=='batch':batch(args.out,args.preview)
    else:print(render(args.s7,args.s9,args.dest,args.strength))
