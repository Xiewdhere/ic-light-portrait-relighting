"""Frozen POLAR protocol. Inference code receives no target photograph."""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/stage8_polar'
CACHE=ROOT/'cache/stage8'
DATA=ROOT/'data/portrait-relighting-test/POLAR'
OLD=ROOT/'outputs/stage3_final_ablation/raw_cache_v2'
SUBJECTS=('030','031','033')
SIDES={'L':('left_-36','000083',-36.),'R':('right_+36','000088',36.)}
SEED=20260
STRENGTH=1.
# Baselines, controls and one-component interventions; no parameter chosen by GT scores.
LABELS={'input':'均匀光原片','M1':'原球谐物理基线','M2':'原 IC-Light 直出','M3':'原球谐引导直出','M4':'原基础版','M5v2':'原几何版 v2',
    'no_delight':'关闭去旧光','global_fit':'去光不分材质','no_refine':'关闭残影精修',
    'ramp_guide':'二维渐变替换球谐引导','no_ic':'关闭扩散残差','no_quotient':'直接使用生成亮度','no_face':'关闭面部保护',
    'depth_only':'纯深度替换泊松融合','no_bias':'关闭接收面坡度偏置','no_cast':'关闭几何投影','S6':'关闭方向增强（第六阶段）','S7':'第七阶段完整方案'}
BASES=tuple(LABELS)[:6]
ABLATIONS=tuple(LABELS)[6:-1]
EXTRAS={'no_parsing':'整体关闭人体分区（联合消融）','soft':'方向增强 0.50','bold':'方向增强 1.35'}


def save(p,im):
    assert im.dtype==np.uint8
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    Image.fromarray(im).save(tmp,format='PNG',compress_level=2);tmp.replace(p)


def load(p):
    with Image.open(p) as f:return np.array(f.convert('RGB'))


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def write_json(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def source(s):return DATA/'inputs'/f'POLAR_{s}_C13_even-light.png'

def person(s):
    with np.load(CACHE/f'{s}_features.npz',allow_pickle=False) as z:return dict(z)

def lighting(tag):
    from stage6_light import light
    return light(768,768,sh=OUT/'conditions'/f'{tag}.npz',background=OUT/'conditions'/'dark.png')

def resize(im):
    return im if im.shape[:2]==(750,750) else cv2.resize(im,(750,750),interpolation=cv2.INTER_LINEAR)

def folder(s,t):return OUT/'predictions'/f'{s}_{t}'

def visfile(s,t):return CACHE/f'{s}_{t}_visibility.npz'
