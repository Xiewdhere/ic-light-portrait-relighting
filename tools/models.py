"""Explicit online preparation of the frozen subset. Normal runs are fully offline."""
import argparse,hashlib,json,shutil,tempfile,os
from pathlib import Path
from urllib.request import urlopen

BASE=Path(__file__).resolve().parents[1]
DS='cache/torch/hub/hugoycj_DSINE-hub_main/'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()


def download(name, expected, target, config):
    target.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        file=Path(folder)/'download'
        if name.startswith(DS) or name in config['direct']:
            url=config['dsine_code']+name[len(DS):] if name.startswith(DS) else config['direct'][name]
            if not url.startswith('https://'):raise ValueError('HTTPS only')
            with urlopen(url,timeout=100) as resp, file.open('xb') as dst:shutil.copyfileobj(resp,dst)
            if name==DS+'models/dsine.py':
                old=b'Encoder(B=5, pretrained=True)';buf=file.read_bytes()
                if buf.count(old)!=1:raise ValueError('Unexpected DSINE code version')
                local=Path(folder)/'dsine_local.py'
                with local.open('xb') as fp:fp.write(buf.replace(old,b'Encoder(B=5, pretrained=False)'))
                file=local
        else:
            from huggingface_hub import hf_hub_download
            _,model,path=name.split('/',2);repo,rev=config['inference'][model]
            file=Path(hf_hub_download(repo_id=repo,filename=path,revision=rev,local_dir=folder))
        if sha(file)!=expected:raise ValueError('SHA-256 mismatch: '+name)
        # Install a verified new file, never replace an existing one.
        os.link(file,target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['list','check','fetch'],default='list',nargs='?')
    p.add_argument('--root',type=Path,default=Path(os.getenv('RELIGHT_ASSETS') or BASE))
    a=p.parse_args();root=a.root.expanduser().resolve()
    spec=json.loads((BASE/'models/required.json').read_text());config=json.loads((BASE/'models/sources.json').read_text());bad=0
    for name,checksum in spec.items():
        if a.action=='list':print(name);continue
        dest=root/name
        if not dest.resolve().is_relative_to(root):raise ValueError(name)
        if a.action=='fetch' and not dest.exists() and not dest.is_symlink():
            print('Fetching',name,flush=True);download(name,checksum,dest,config)
        good=dest.is_file() and sha(dest)==checksum
        if not good:bad+=1;print('Missing or invalid:',name)
    print(len(spec),'files;',bad,'missing or invalid')
    if bad:raise SystemExit(1)


if __name__=='__main__':main()
