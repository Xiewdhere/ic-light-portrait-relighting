"""Run from project root on titan. No inference; report paired local diagnostics."""
from pathlib import Path
import numpy as np
from PIL import Image
import csv,sys,hashlib,json


def y(path):
    with Image.open(path) as im:a=np.asarray(im.convert('RGB'),np.float32)/255.
    return np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4) @ np.array([.2126,.7152,.0722],np.float32)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    out=root/'outputs/stage9_adaptive_v2';first=root/'outputs/stage9_adaptive';cache=root/'cache/stage9'
    assert sha(cache/'consistency_hdr/S9.png')==sha(cache/'consistency_sh/S9.png')
    assert sha(cache/'demo9_070/comparison/S9.png')==sha(out/'ppm/070_blocky/S9.png')
    # Fixed windows chosen to diagnose failure locations, not ground truth.
    # Boxes in the native output coordinates, with exclusive upper bounds.
    boxes={'polar/031_R':(245,395,275,470),'cheek/WM225_R':(245,435,280,520),
           'cheek/WM225_L':(486,435,524,520),'body/B04_blocky':(230,601,375,650),
           'body/B06_blocky':(197,293,270,355)}
    rows=[]
    for name,(x0,y0,x1,y1) in boxes.items():
        for label,p,m,off in [('S7',out,'S7','no_cast'),('trial1',first,'S9','S9_no_cast'),('S9',out,'S9','S9_no_cast')]:
            a=y(p/name/(off+'.png'));b=y(p/name/(m+'.png'))
            ev=np.log2((a+.005)/(b+.005))[y0:y1,x0:x1]
            pct=np.percentile(ev,[50,90,99])
            rows.append(dict(case=name,version=label,x0=x0,y0=y0,x1=x1,y1=y1,median_drop_ev=pct[0],p90_drop_ev=pct[1],p99_drop_ev=pct[2],pct_above_01=100*float((ev>.1).mean())))
            print(name,label,pct.round(3),round(rows[-1]['pct_above_01'],1))
    with (out/'checks'/'windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    bb=json.loads((out/'hashes.json').read_text()); aa=json.loads((first/'hashes.json').read_text())
    assert all(bb[k]==v for k,v in aa.items() if k.endswith(('/exposure.png','/S7.png')))
    print('First vs second trial S7 and exposure branches match for all 66 cases. Single image and HDR-SH equality OK.')


if __name__=='__main__':check(Path(sys.argv[1]))
