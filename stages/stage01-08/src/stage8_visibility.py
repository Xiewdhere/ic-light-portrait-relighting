"""Diagnostic area of visibility losses, on the same native mask as S7; not a shadow GT."""
from pathlib import Path
import csv,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *

if __name__=='__main__':
    rows=[]
    for sid in SUBJECTS:
        b=person(sid);face=(b['face']>.65)&(b['a']>.98)
        for t in SIDES:
            with np.load(visfile(sid,t),allow_pickle=False) as maps:
                for v in ('full','depth_only','no_bias'):
                    val=maps[v][face]
                    rows.append(dict(pair=f'{sid}_{t}',geometry=v,face_pixels=int(face.sum()),mean_occlusion=float(np.mean(1-val)),
                                     occluded_gt_half_pct=float(100*np.mean(val<.5))))
    with (OUT/'visibility.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
    for v in ('full','depth_only','no_bias'):
        print(v,np.mean([r['occluded_gt_half_pct'] for r in rows if r['geometry']==v]))
