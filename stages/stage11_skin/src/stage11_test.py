"""Numerical invariants for a masked specular layer. No image dataset required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,cv2
from lighting_adapter import from_directional_light,srgb_to_linear
from stage11_skin import compose,prepare,LUMA


def run():
    cv2.setNumThreads(2)
    yy,xx=np.indices((240,240),dtype=np.float32);x=(xx-120)/108;y=(120-yy)/108
    a=(x*x+y*y<.92).astype('float32');n=np.stack([x,y,np.sqrt(np.maximum(1-x*x-y*y,0))],-1)
    base=np.full((240,240,3),138,'uint8'); pts=np.array([[84,132],[156,132],[120,163],[98,198],[143,198]],np.float32)
    b=dict(a=a,skin=a,face=a,n=n,cloth=np.zeros_like(a),rgb=base)
    spots=[]
    for az in (-36,36):
        rad=from_directional_light(15.,az,ambient_rgb=(.02,)*3,bg_size=16).radiance_sh
        vis=np.ones_like(a);p=prepare(b,base,rad,vis,pts)
        assert np.array_equal(base,compose(base,p,0)[0]);natural=compose(base,p,1)[0];strong=compose(base,p,2.2)[0]
        assert np.array_equal(base[a==0],strong[a==0])
        assert np.array_equal(base[132,84],strong[132,84]) and np.array_equal(base[198,120],strong[198,120])
        assert np.max(strong)>np.max(natural)>np.max(base)
        gain=(srgb_to_linear(natural)-srgb_to_linear(base))@LUMA
        H=p[-1]['direction']; H=np.array(H)+[0.,0.,1.]; H/=np.linalg.norm(H)
        r,c=np.unravel_index(np.argmax(gain),gain.shape)
        delta=np.hypot(c-120-108*H[0],r-120+108*H[1]);print('peak azimuth',az,'pixel',c,r,'offset from half-vector',round(delta,3))
        assert delta<4;spots.append(c)
        vis[:,100:]=0;occluded=compose(base,prepare(b,base,rad,vis,pts),2.2)[0]
        assert np.array_equal(occluded[vis==0],base[vis==0])
        fabric=np.zeros_like(a);fabric[:120]=1
        protected=compose(base,prepare(dict(b,cloth=fabric),base,rad,np.ones_like(a),pts),1.)[0]
        assert np.array_equal(protected[:120],base[:120])
    assert spots[0]<120<spots[1]
    unif=np.zeros((3,9));unif[:,0]=1.
    for r in (unif,0*unif,from_directional_light(0,175,bg_size=16).radiance_sh):
        assert np.array_equal(base,compose(base,prepare(b,base,r,a,pts),1.)[0])
    for input_points in [None,pts*0]:
        assert np.array_equal(base,compose(base,prepare(b,base,rad,a,input_points),1.)[0])
    assert np.array_equal(base,compose(base,prepare(b,base,rad,np.zeros_like(a),pts),1.)[0])
    print('PASS zero, ambient, backlight, missing landmarks, visibility, eyes, mouth, clothes, background, strength, moving key')
if __name__=='__main__':run()
