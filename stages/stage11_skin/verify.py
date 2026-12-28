from pathlib import Path
from PIL import Image
import sys,hashlib,csv,json
root=Path(sys.argv[1]).resolve(); out=root/'outputs/stage11_skin'; p=out/'metrics'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(name):
    with (p/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
hashes=json.loads((out/'hashes.json').read_text()); assert len(hashes)==198
pro=json.loads((out/'protocol.json').read_text());assert not pro['preview']
for name,h in pro['code'].items():assert sha(root/'src'/name)==h,name
for f in (out/'src').glob('stage11*'):assert sha(f)==sha(root/'src'/f.name)
html=(out/'compare.html').read_text(); n=0
for name,h in hashes.items():
    f=out/name;assert sha(f)==h,name
    assert f.parent.relative_to(out).as_posix() in html
    with Image.open(f) as im:im.verify()
    if name.startswith('ppm/') and name.endswith('off.png'):
        with Image.open(f) as a,Image.open(root/'outputs/stage10_delight'/f.parent.relative_to(out)/'mild.png') as b:
            assert a.size==b.size and a.tobytes()==b.tobytes();n+=1
assert n==52
for name,count in {'diagnostics':198,'polar_cases':18,'polar_summary':3,'ppm_summary':3,'direction':132}.items():assert len(rows(name))==count
assert all(int(r['clip_new'])==0 and int(r['outside_change'])==0 for r in rows('diagnostics'))
photos=list((out/'photos').glob('*.jpg'));assert len(photos)==10
for f in photos:
    with Image.open(f) as im:im.load()
print('PASS 198 digests, 52 exact mild baselines, metrics, photos, source and viewer paths')
for variant in ('natural','strong'):
    rr=[r for r in rows('polar_cases') if r['variant']==variant]; ref=[r for r in rows('polar_cases') if r['variant']=='off']
    assert [r['case'] for r in rr]==[r['case'] for r in ref]
    print(variant,'wins',[(k,sum((float(r[k])-float(b[k]))*direction>0 for r,b in zip(rr,ref))) for k,direction in [('bright_iou',1),('gt_bright_mae',-1),('raw_fg_psnr',1),('lr_error_ev',-1),('arc_fixed',1),('hist_lpips',-1)]])
    print('unclear PPM',[(r['case'],round(float(r['lr_ev']),3)) for r in rows('diagnostics') if r['group']=='ppm' and r['variant']==variant and not int(r['clear'])])
    pp=[r for r in rows('diagnostics') if r['group']=='polar' and r['variant']==variant]
    print('POLAR detailed gain p99',[(r['case'],round(float(r['p99_gain']),3),round(float(r['face_y_change_pct']),2)) for r in pp])
