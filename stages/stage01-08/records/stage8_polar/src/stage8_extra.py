"""Supplementary locked sensitivity checks. The primary setting stays at 1.0.
Use the unmodified stage-7 enhancement on identical stage-6 RGB and visibility.
Global parsing off is an end-to-end removal *bundle*, not a pure single-module ablation.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
from stage8_compose import forward,enhance,inputs


def extra():
    cv2.setNumThreads(2)
    for s in SUBJECTS:
        b=person(s)
        for t in SIDES:
            d=OUT/'extra'/f'{s}_{t}';d.mkdir(parents=True,exist_ok=True)
            c=lighting(t); src=load(folder(s,t)/'S6.png')
            with np.load(visfile(s,t)) as z:maps=dict(z)
            for val,k in ((.5,'soft'),(1.35,'bold')):
                pred=enhance(b,src,c.background_srgb,c.radiance_sh,c.irradiance_sh,maps['full'],val)[0]
                save(d/(k+'.png'),pred)
            raw=load(CACHE/f'{s}_{t}_global_fit.png')
            simple=inputs(b,'global_fit')
            zeros=np.zeros_like(b['a']); simple.update(skin=zeros,cloth=zeros,face=zeros)
            pred=forward(s,t,simple,c,maps,raw,'no_face')
            save(d/'no_parsing.png',pred)
    write_json(OUT/'extra_hashes.json',{str(p.relative_to(OUT)):digest(p) for p in sorted((OUT/'extra').glob('*/*.png'))})
    print('EXTRA_DONE')


if __name__=='__main__':extra()
