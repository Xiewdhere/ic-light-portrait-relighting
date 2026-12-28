"""Command line and safe single-GPU selection. Package verification uses only Python's standard library."""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
CST = timezone(timedelta(hours=8))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def assets():
    if os.getenv('RELIGHT_ASSETS'):
        return Path(os.environ['RELIGHT_ASSETS']).expanduser().resolve()
    if (BASE/'weights').is_dir():
        return BASE
    parent = BASE.parent.parent
    if (parent/'delivery/01_final_v1/lock.json').is_file() and (parent/'weights').is_dir():
        return parent
    return BASE


def check_files(root, table, all_hashes):
    errors = []
    for name, expected in table.items():
        file = root / name
        if not file.is_file():
            errors.append('缺少 ' + name)
        elif all_hashes or name.endswith(('.py','.json','.txt')):
            if sha(file) != expected:
                errors.append('校验失败 ' + name)
    if errors:
        raise ValueError('\n'.join(errors[:12]) + f'\n共 {len(errors)} 处不一致。请核对资源目录和模型版本。')
    return len(table)


def verify():
    files = json.loads((BASE/'SHA256.json').read_text(encoding='utf-8'))
    count = check_files(BASE, files, True)
    print('工程文件校验通过：', count, flush=True)


def gpu(requested):
    def query(*flags):
        return subprocess.check_output(['nvidia-smi',*flags,'--format=csv,noheader,nounits'],
                                       timeout=8, text=True).strip().splitlines()
    if not shutil.which('nvidia-smi'):
        raise ValueError('渲染需要 Linux 和 NVIDIA CUDA 显卡。无显卡可用 verify 或直接打开 index.html。')
    active = set(query('--query-compute-apps=gpu_uuid'))
    allowed = os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed = None if allowed is None else set(allowed.split(','))
    for line in query('--query-gpu=index,uuid,memory.used,utilization.gpu'):
        idx,uid,used,pct = (x.strip() for x in line.split(','))
        if requested != 'auto' and requested != idx:
            continue
        if allowed is not None and idx not in allowed and uid not in allowed:
            continue
        if uid not in active and used.isdigit() and int(used)<16 and pct=='0':
            return idx, uid
    raise ValueError('当前没有满足条件的空闲显卡。指定卡也必须空闲；请稍后再运行。')


def setup(asset):
    if asset == BASE.parent.parent and (asset/'delivery/01_final_v1/lock.json').is_file():
        # The original isolated venv has timm 0.4; only timm was sourced from user site during the frozen runs.
        import site
        os.environ.setdefault('RELIGHT_TIMM_PATH',site.getusersitepackages())
    runtime=BASE/'cache/runtime'
    runtime.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HOME=str(runtime/'hf'),TORCH_HOME=str(asset/'cache/torch'),
        OPENCV_IO_ENABLE_OPENEXR='1', HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled', USE_TF='0', USE_FLAX='0',
        TF_CPP_MIN_LOG_LEVEL='3', TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
    sys.path.insert(0,str(BASE/'src'))


def options():
    parser=argparse.ArgumentParser(description='DIP26-Q2-v1.0 · 单张肖像重光照')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='只校验工程和离线示例，不需要模型或显卡')
    check=sub.add_parser('check',help='核对依赖和模型，不推理，不下载')
    check.add_argument('--full',action='store_true',help='重新计算所有模型文件的 SHA-256')
    demo=sub.add_parser('demo',help='使用内置人像实际推理，与冻结结果逐像素比较')
    demo.add_argument('--mode',choices=['sh','photo','hdr'],default='sh')
    run=sub.add_parser('render',help='使用自己的原片和一种目标光照')
    run.add_argument('--portrait',type=Path,required=True)
    inputs=run.add_mutually_exclusive_group(required=True)
    for name in ['photo','hdr','sh']:
        inputs.add_argument('--'+name,type=Path)
    run.add_argument('--background',type=Path,help='可选的独立显示背景')
    run.add_argument('--yaw',type=float,default=0.,help='只用于 HDR，单位为度')
    run.add_argument('--sh-key',help='NPZ 中的球谐字段或 NPY 的球谐类型')
    for cmd in (run,demo):
        cmd.add_argument('--out',type=Path,help='尚未存在的输出文件夹，默认在 outputs/ 下')
        cmd.add_argument('--gpu',default='auto',help='空卡物理编号，默认自动挑一张')
    args=parser.parse_args()
    if args.command=='render':
        if args.sh_key and not args.sh:parser.error('--sh-key 只用于 --sh')
        if not math.isfinite(args.yaw) or (args.yaw and not args.hdr):parser.error('--yaw 须为有限角度，且仅用于 --hdr')
        if args.sh and args.sh.suffix.lower()=='.npy' and args.sh_key not in ('radiance_sh','irradiance_sh'):
            parser.error('NPY 文件请指定 --sh-key radiance_sh 或 irradiance_sh')
    return args


def main():
    args=options()
    if args.command=='verify':
        verify();return
    if args.command in ('demo','render'):
        if args.command=='demo':
            demo=json.loads((BASE/'examples/demos.json').read_text(encoding='utf-8'))[args.mode]
            files={k:BASE/'examples'/v for k,v in demo['inputs'].items()}
            yaw=0.;key=demo.get('sh_key')
        else:
            files={k:getattr(args,k).expanduser().resolve() for k in ('portrait','photo','hdr','sh','background') if getattr(args,k)}
            yaw=args.yaw;key=args.sh_key
        for path in files.values():
            if not path.is_file():raise ValueError('找不到输入文件：'+str(path))
        now=datetime.now(CST)
        dest=(args.out or BASE/'outputs'/now.strftime('%Y%m%d_%H%M%S_%f')).expanduser().absolute()
        if dest.exists() or dest.is_symlink():raise ValueError('为避免覆盖，请指定新的输出目录：'+str(dest))
        if args.gpu!='auto' and not args.gpu.isdigit():raise ValueError('显卡编号须为非负整数或 auto')
    verify()
    resource=assets();print('模型资源根目录：',resource,flush=True)
    table=json.loads((BASE/'models/required.json').read_text(encoding='utf-8'))
    print('资源文件：',check_files(resource,table,getattr(args,'full',False)),flush=True)
    setup(resource)
    if args.command=='check':
        os.environ['CUDA_VISIBLE_DEVICES']=''
        from pipeline import check_imports
        check_imports()
        print('依赖与资源通过；未执行推理。');return
    if sys.platform!='linux':raise ValueError('请在 Linux GPU 环境渲染。')
    import fcntl
    idx,uid=gpu(args.gpu)
    # Hold a per-GPU advisory lock; recheck the device after obtaining it.
    lock=BASE/'cache/runtime'/('gpu-'+idx+'.lock')
    with lock.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('另一份任务正在启动这张卡，请稍后再试。')
        if gpu(idx)[1]!=uid:raise ValueError('显卡状态已变化，请重新运行。')
        os.environ['CUDA_VISIBLE_DEVICES']=uid
        print('使用空闲显卡：',idx,flush=True)
        from pipeline import render
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.relight-',dir=dest.parent) as tmp:
            result=Path(tmp)/'result';result.mkdir()
            metadata=render(resource,files,key,yaw,result)
            metadata.update(version='DIP26-Q2-v1.0',time=now.isoformat(),inputs={k:{'name':p.name,'sha256':sha(p)} for k,p in files.items()},yaw=yaw,sh_key=key)
            if args.command=='demo':
                from PIL import Image
                import numpy as np
                with Image.open(BASE/'examples'/demo['expected']) as ref,Image.open(result/'relit.png') as new:
                    delta=np.abs(np.asarray(ref,dtype=np.int16)-np.asarray(new,dtype=np.int16))
                    metadata.update(max_pixel_diff=int(delta.max()),mean_pixel_diff=float(delta.mean()))
            metadata['relit_sha256']=sha(result/'relit.png')
            (result/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            dest.mkdir(exist_ok=False)
            for file in result.iterdir():file.rename(dest/file.name)
    print('正式结果：',dest/'relit.png')
    if args.command=='demo':
        print('与冻结版最大通道差：',metadata['max_pixel_diff'])
        if metadata['max_pixel_diff']!=0:raise SystemExit('已经生成输出，但不与定版逐像素一致；请检查驱动、依赖与模型版本。')


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,ImportError,subprocess.SubprocessError) as exc:
        raise SystemExit('运行终止：'+str(exc))
