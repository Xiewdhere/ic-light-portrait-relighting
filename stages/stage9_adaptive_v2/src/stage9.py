"""S9 rendering: no paired reference targets. Fixed inputs and exact S7 baseline."""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import cv2
import torch
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
import run_body_generalization as pipeline
from stage7_render import ROOT, read, write, enhance
from stage6_fit import LUMA
from lighting_adapter import from_directional_light, srgb_to_linear, _compute_dominant_direction
from stage9_exposure import meter, apply_exposure
from stage9_shadow import cone, visibility, apply_shadow

CACHE=ROOT/'cache/stage9'
OUT=ROOT/'outputs/stage9_adaptive_v2'
P1=ROOT/'outputs/p1_indep'
METHODS=('S7','exposure','shadow','S9')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def record(p,obj):
    p.write_text(json.dumps(obj, indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def cases():
    for s in ('030','031','033'):
        for side in 'LR':
            key=s+'_'+side
            yield 'polar',key,ROOT/'cache/stage8/ref'/key
    for person in ('B04','B06'):
        for lamp in ('blocky','polar','poly'):
            key=person+'_'+lamp
            p=ROOT/'outputs'/('p1_cast/'+person+'_on' if lamp=='poly' else 'p1_cast2/'+key+'_on')
            yield 'body',key,p
    for side in 'LR':
        key='WM225_'+side
        yield 'cheek',key,CACHE/key
    ids=[int(x.split('|')[0]) for x in (P1/'ppm_keep.txt').read_text().splitlines() if x.strip()]
    assert len(ids)==len(set(ids))==26
    for n in ids:
        for tag in ('blocky','polar'):
            key=f'{n:03d}_{tag}'
            yield 'ppm',key,P1/'run'/key


def prepare():
    """Reconstruct the known cheek regression fixture using the current S7 input path."""
    import stage6_render as base
    from stage6_person import load_subject
    from stage7_render import run_case
    if not torch.cuda.is_available():raise RuntimeError('Preparing new portrait needs an idle GPU')
    CACHE.mkdir(exist_ok=True,parents=True)
    base.CACHE=CACHE/'cheek_ic'; base.CACHE.mkdir(exist_ok=True)
    b=load_subject(ROOT/'data/portrait-relighting-test/CFD/CFD_WM_225_NT.jpg')
    engine=base.Session(True)
    for side in 'LR':
        dest=CACHE/('WM225_'+side);work=dest/'reference'
        if (dest/'custom_new.png').exists():continue
        c=base.studio(side,*b['a'].shape)
        # Plain wall; same portrait path as other S7 cases, no wall shadows.
        engine.run('external',b,'custom',c,work)
        v=base.visibility(b,c,'external','custom',False,True).visibility_fg
        np.save(work/'custom_visibility.npy',v)
        np.savez(work/'person.npz',**{k:b[k] for k in ('rgb','a','n','skin','face','cloth','z')})
        (work/'custom.ready').touch()
        run_case(work,dest,1.,('custom',))
    print('PREPARED')


class HeightFields:
    def __init__(self,device):
        self.net=None;self.device=device; self.previous=None

    def get(self,b,path):
        if 'z' in b:return b['z']
        if path and path.is_file():
            with np.load(path,allow_pickle=False) as c:
                for k in ('rgb','a','n'):
                    assert np.array_equal(b[k],c[k]),(path,k)
                return c['z']
        key=hashlib.sha256(b['rgb'].tobytes()+b['n'].tobytes()+b['a'].tobytes()).hexdigest()
        if self.previous is not None and self.previous[0]==key:return self.previous[1]
        if self.net is None:
            self.net=pipeline.MonocularDepthExtractor(str(ROOT/'weights/Depth-Anything-V2-Base-hf'),device=self.device)
        z=pipeline.build_fused_portrait_heightfield(b['n'],self.net.predict_relative_relief(b['rgb']),b['a']).height_px
        self.previous=(key,z)
        return z


def render(source,dest,fields,features=None,save_control=False):
    ref=source/'reference'
    if not (ref/'custom.ready').exists():raise RuntimeError('Missing stage 7 reference: '+str(ref))
    with np.load(ref/'person.npz',allow_pickle=False) as p: b=dict(p)
    with np.load(ref/'custom_light.npz',allow_pickle=False) as p:
        rad,irr=p['radiance_sh'],p['irradiance_sh']
        d=p['dominant_dir'] if 'dominant_dir' in p else _compute_dominant_direction(rad)
    a=b['a']; fg=a>.98
    strength=json.loads((source/'settings.json').read_text())['custom']['strength']
    nocast=read(ref/'custom_nocast.png'); bg=read(ref/'custom_background.png')
    prev=read(source/'custom_new.png'); base=read(ref/'custom_relit.png')
    oldvis=np.load(ref/'custom_visibility.npy',allow_pickle=False)
    # Fixed inputs for both interventions. Bail out on stale S7 references.
    def boost(im,vis):return enhance(b,im,bg,rad,irr,vis,strength)[0]
    replay=boost(base,oldvis)
    if not np.array_equal(prev,replay):raise RuntimeError('S7 baseline mismatch '+str(source))
    ev,stats=meter(b,rad,irr)
    exp=apply_exposure(prev,bg,a,ev)
    k=stats['concentration']; angle=cone(k)
    if d[2]<.08 or k<.045:
        vis=np.ones_like(a);s=prev.copy()
    else:
        z=fields.get(b,features)
        vis=visibility(z,a,d,angle,fields.device)
        s=boost(apply_shadow(nocast,bg,b,irr,d,k,vis),vis)
    final=apply_exposure(s,bg,a,ev)
    images=dict(S7=prev,exposure=exp,shadow=s,S9=final)
    if save_control:
        no=boost(nocast,np.ones_like(a))
        images.update(no_cast=no,S9_no_cast=apply_exposure(no,bg,a,ev))
    dest.mkdir(exist_ok=False,parents=True)
    stats.update(strength=strength,cone=angle,dir=d.tolist(),input_sha256=digest(source/'input.png'),
                 baseline_sha256=digest(source/'custom_new.png'),ev_p05_50_95=np.percentile(ev[fg],[5,50,95]).tolist())
    for name,v in [('old',oldvis),('new',vis)]:
        assert np.all(np.isfinite(v)) and v.min()>=0. and v.max()<=1.00001
        for cut in (.95,.5,.2):stats[name+'_vis_lt_'+str(cut)]=float((v[fg]<cut).mean())
        if save_control:write(dest/(name+'_vis.png'),np.repeat(np.rint(255*v).astype('uint8')[...,None],3,2))
    for name,x in images.items():
        assert x.shape==prev.shape and np.array_equal(prev[a==0],x[a==0]),name
        write(dest/(name+'.png'),x)
    record(dest/'settings.json',stats)
    return stats


def batch(dest, fields):
    dest.mkdir(exist_ok=False,parents=True)
    files=sorted(SRC.glob('stage9*.py'))+[SRC/'stage9.sh']
    protocol=dict(model='S7 + exposure/visibility 2x2',code={p.name:digest(p) for p in files},
                  cases=[group+'/'+key for group,key,_ in cases()],source_list_sha=digest(P1/'ppm_keep.txt'))
    record(dest/'protocol.json',protocol); outputs={}
    for group,key,path in cases():
        feat=None
        if group=='polar':feat=ROOT/'cache/stage8'/(key[:3]+'_features.npz')
        if group=='body':feat=ROOT/'cache/stage6'/(key[:3]+'_geo.npz')
        sub=dest/group/key; st=render(path,sub,fields,feat,group!='ppm')
        if group=='polar':
            assert np.array_equal(read(sub/'S7.png'),read(ROOT/'outputs/stage8_polar/predictions'/key/'S7.png'))
        print('DONE',group,key,*(round(st[k],3) for k in ('input_lift_ev','incident_ev','old_vis_lt_0.95','new_vis_lt_0.95')),flush=True)
        for m in METHODS:outputs[f'{group}/{key}/{m}.png']=digest(sub/(m+'.png'))
    assert len(outputs)==66*4
    record(dest/'hashes.json',outputs)
    print('ALL_DONE',len(outputs))


if __name__=='__main__':
    cv2.setNumThreads(2); torch.set_num_threads(2)
    parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_subparsers(dest='mode',required=True)
    modes.add_parser('prepare'); p=modes.add_parser('batch');p.add_argument('--out',type=Path,default=OUT)
    p=modes.add_parser('reuse');p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    args=parser.parse_args(); device='cuda' if torch.cuda.is_available() else 'cpu'
    if args.mode=='prepare':prepare()
    elif args.mode=='batch':batch(args.out,HeightFields(device))
    else:
        print(render(args.source,args.out,HeightFields(device),save_control=True));print('SAVED',args.out/'S9.png')
