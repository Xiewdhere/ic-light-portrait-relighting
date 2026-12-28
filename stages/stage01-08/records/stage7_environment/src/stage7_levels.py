"""Pre-render the two optional offline viewer settings, using the exact same operator as custom mode."""
from pathlib import Path
import sys,argparse
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage7_render import read,write,enhance,linear_to_srgb,OUT,CACHE,TAGS


def make(pid,out):
    work=CACHE/pid; dest=out/pid
    with np.load(work/'person.npz',allow_pickle=False) as z: b=dict(z)
    for tag in TAGS:
        src=read(work/f'{tag}_relit.png'); bg=read(work/f'{tag}_background.png')
        vis=np.load(work/f'{tag}_visibility.npy',allow_pickle=False)
        with np.load(work/f'{tag}_light.npz',allow_pickle=False) as z: rad,irr=z['radiance_sh'],z['irradiance_sh']
        for s,label in [(.5,'soft'),(1.35,'bold')]:
            im,fg,_=enhance(b,src,bg,rad,irr,vis,s)
            write(dest/f'{tag}_{label}.png',im)
            write(dest/f'{tag}_fixed_{label}.png',linear_to_srgb(fg+.30*(1.-b['a'][...,None])))
    print('Extra levels',pid)


if __name__=='__main__':
    cv2.setNumThreads(2)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--cases',nargs='+',default=['B06','B04','B05','CFD_AF_216_NT'])
    a=p.parse_args()
    for pid in a.cases:make(pid,a.out)
