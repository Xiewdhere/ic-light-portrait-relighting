"""Generate only the terms which actually change the diffusion input. No GT access.
The complete branch calls the original stage-6 session and stage-7 run_case directly.
"""
from pathlib import Path
import sys, argparse, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
import torch
import stage6_render as core
from stage7_render import run_case
from run_stage3_experiments import make_2d_ramp
from iclight_relighter import make_grey127_foreground
from lighting_adapter import linear_to_srgb

VARIANTS=('full','no_delight','global_fit','ramp_guide')


def inputs(b,variant):
    if variant=='no_delight':return dict(b,alb=b['raw'],fine=b['raw'])
    if variant=='global_fit':return dict(b,alb=b['global_alb'],fine=b['global_fine'])
    return b


def make_raw(b,tag,variant,engine):
    c=lighting(tag); v=inputs(b,variant)
    guide,_=core.prior(v,c)
    side='left' if tag=='L' else 'right'
    if variant=='ramp_guide':guide=make_2d_ramp(768,768,side)
    fg=make_grey127_foreground(linear_to_srgb(v['alb']),v['a'])
    return engine.relight_fc(fg_127_uint8=fg,init_guide_uint8=guide,
        prompt=f'natural indoor lighting from the {side}, realistic portrait, natural skin texture, detailed face',
        steps=20,cfg=2.,lowres_denoise=.52,highres_denoise=.22,seed=int(v['seed']))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));args=parser.parse_args()
    cv2.setNumThreads(2); assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert (OUT/'protocol.json').exists()
    for name,sha in json.loads((OUT/'protocol.json').read_text())['frozen_code_sha256'].items(): assert digest(ROOT/'src'/name)==sha
    # Local cache redirect only, to avoid stale runs. No change to the previous code or weights.
    core.CACHE=CACHE/'s6';core.CACHE.mkdir(exist_ok=True)
    session=core.Session(True)
    for variant in args.variants:
        for s in SUBJECTS:
            b=person(s)
            for tag in SIDES:
                target=CACHE/f'{s}_{tag}_{variant}.png'; ref=CACHE/'ref'/f'{s}_{tag}'
                if target.exists() and (variant!='full' or (ref/'custom_new.png').exists()):
                    assert load(target).shape==(768,768,3);print('RESUME',s,tag,variant);continue
                start=time.monotonic()
                if variant=='full':
                    work=ref/'reference';c=lighting(tag)
                    session.run('external',b,'custom',c,work)
                    vis=core.visibility(b,c,'external','custom',False,True)
                    assert vis is not None
                    with np.load(visfile(s,tag)) as m:
                        assert np.allclose(m['full'],vis.visibility_fg,atol=2e-5)
                    np.savez(work/'person.npz',**{k:b[k] for k in ('rgb','a','n','skin','face','cloth')})
                    np.save(work/'custom_visibility.npy',vis.visibility_fg)
                    (work/'custom.ready').touch();run_case(work,ref,STRENGTH,('custom',))
                    # Resolve the exact IC cache produced by the unmodified reference function.
                    fg=make_grey127_foreground(linear_to_srgb(b['alb']),b['a']);guide,_=core.prior(b,c)
                    side='left' if c.dominant_dir[0]<0 else 'right'
                    prompt=f'natural indoor lighting from the {side}, realistic portrait, natural skin texture, detailed face'
                    sig=hashlib.sha256(fg.tobytes()+guide.tobytes()+prompt.encode()+str(SEED).encode()).hexdigest()[:20]
                    raw=load(core.CACHE/f'external_{sig}_ic.png')
                    save(folder(s,tag)/'S7.png',load(ref/'custom_new.png'))
                    save(folder(s,tag)/'S6.png',load(ref/'custom_old.png'))
                else:
                    if session.engine is None:session.engine=core.ICLightEngine(mode='fc',weights_root=str(ROOT/'weights'))
                    raw=make_raw(b,tag,variant,session.engine)
                assert raw.shape==(768,768,3);save(target,raw)
                print('RAW_OK',s,tag,variant,round(time.monotonic()-start,1),'s',flush=True)
            del b
    print('GENERATE_DONE',args.variants)


if __name__=='__main__':main()
