"""Reproduce the stage-6 comparison, same seeds, lighting and background, before enhancement.
Reuse immutable stage-6 feature packs when available; no edits to earlier output folders.
"""
from pathlib import Path
import sys, argparse, hashlib
import numpy as np
import cv2
from PIL import Image
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
import stage6_render as base
from stage6_light import examples,light
ROOT=SRC.parent
CACHE=ROOT/'cache/stage7'
OUT=ROOT/'outputs/stage7_environment'
PEOPLE=('B06','B04','B05','CFD_AF_216_NT')


def export_person(pid,b,kw,session):
    work=CACHE/pid; work.mkdir(parents=True,exist_ok=True)
    np.savez(work/'person.npz',**{k:b[k] for k in ('rgb','a','n','skin','face','cloth','fine')})
    base.save(work/'input.png',b['rgb'])
    for tag,params in kw.items():
        c=light(*b['a'].shape,**params)
        session.run(pid,b,tag,c,work)
        vis=base.visibility(b,c,pid,tag,False,True)
        np.save(work/f'{tag}_visibility.npy',vis.visibility_fg if vis is not None else np.ones_like(b['a']))
        if pid=='B06':
            for k in ('relit','nocast','background'):
                name=f'{tag}_{k}.png'
                ref=np.asarray(Image.open(base.OUT/'environment/B06'/name))
                now=np.asarray(Image.open(work/name))
                assert np.array_equal(now,ref),name
            print('VERIFIED_ST6',tag)
        (work/f'{tag}.ready').touch()


def main():
    cv2.setNumThreads(2)
    CACHE.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    preview='--cached' in sys.argv
    people=('B06',) if preview else PEOPLE
    s=base.Session(not preview); settings=examples(ROOT)
    for pid in people:
        if all((CACHE/pid/f'{tag}.ready').exists() for tag in settings): continue
        if pid.startswith('B'):
            b=base.get(pid)
        else:
            s.engine=None
            from stage6_person import load_subject
            from run_body_generalization import release
            release()
            b=load_subject(ROOT/f'data/portrait-relighting-test/CFD/{pid}.jpg')
        export_person(pid,b,settings,s)
    print('STAGE7_BASE_COMPLETE',len(people)*len(settings))


if __name__=='__main__': main()
