"""Validate the portable result folder on titan before direct transfer to PC."""
from pathlib import Path
import csv, argparse, hashlib, json
from PIL import Image


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);args=ap.parse_args()
    root=args.folder
    manifest=json.loads((root/'protocol.json').read_text()); hashes=json.loads((root/'hashes.json').read_text())
    assert len(manifest['cases'])==len(set(manifest['cases']))==66
    assert len(hashes)==264
    for key,h in manifest['code'].items():assert digest(root/'src'/key)==h,key
    for rel,sha in hashes.items():assert digest(root/rel)==sha,rel
    page=(root/'compare.html').read_text()
    for name in manifest['cases']:
        assert '"'+name+'"' in page
        group=root/name; paths=['S7','S9','exposure','shadow']
        if not name.startswith('ppm/'):paths+=['no_cast','S9_no_cast','old_vis','new_vis']
        shapes=set()
        for k in paths:
            with Image.open(group/(k+'.png')) as img:shapes.add(img.size);img.verify()
        assert len(shapes)==1
    for key,n in {'polar_cases':24,'polar_summary':4,'ppm_cases':208,'ppm_summary':12,'body':24,'cheek':8}.items():
        with (root/'metrics'/(key+'.csv')).open(encoding='utf-8-sig') as f:
            assert len(list(csv.DictReader(f)))==n
    assert len(list((root/'photos').glob('*.jpg')))==10
    for f in (root/'photos').glob('*.jpg'):
        with Image.open(f) as im: im.load()
    print('Verified 66 cases, 264 main images, all controls, script fingerprints, six metric tables, photos and offline viewer references.')


if __name__=='__main__':main()
