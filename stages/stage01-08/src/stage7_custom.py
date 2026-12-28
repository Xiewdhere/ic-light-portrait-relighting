"""One portrait + one light, optionally with a separate displayed backdrop."""
from pathlib import Path
import argparse,sys
import cv2
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from stage7_base import base,light,CACHE
from stage7_render import run_case
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    who=p.add_mutually_exclusive_group(required=True)
    who.add_argument('--case',choices=[f'B{i:02}' for i in range(1,11)])
    who.add_argument('--portrait',type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    for key in ('photo','hdr','sh'):g.add_argument('--'+key,type=Path)
    p.add_argument('--dest',type=Path,required=True);p.add_argument('--background',type=Path)
    p.add_argument('--yaw',type=float,default=0.);p.add_argument('--sh-key')
    p.add_argument('--strength',type=float,default=1.)
    args=p.parse_args()
    if args.dest.exists():p.error('Choose a new output directory')
    if not 0<=args.strength<=1.5:p.error('--strength must be in [0,1.5]')
    if args.sh_key and not args.sh:p.error('--sh-key requires --sh')
    if args.yaw and not args.hdr:p.error('--yaw requires --hdr')
    cv2.setNumThreads(2)
    if args.portrait:
        from stage6_person import load_subject
        b=load_subject(args.portrait)
    else:b=base.get(args.case)
    c=light(*b['a'].shape,photo=args.photo,hdr=args.hdr,sh=args.sh,sh_key=args.sh_key,background=args.background,yaw=args.yaw)
    label=args.case or 'external'
    work=args.dest/'reference'
    base.Session(True).run(label,b,'custom',c,work)
    vis=base.visibility(b,c,label,'custom',False,True)
    np.savez(work/'person.npz',**{k:b[k] for k in ('rgb','a','n','skin','face','cloth')})
    np.save(work/'custom_visibility.npy',vis.visibility_fg if vis is not None else np.ones_like(b['a']))
    (work/'custom.ready').touch()
    run_case(work,args.dest,args.strength,('custom',))
    print('Saved:',args.dest/'custom_new.png')


if __name__=='__main__':main()
