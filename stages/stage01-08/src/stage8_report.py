"""Photographic comparisons, shown at one scale with no independent contrast or colour adjustment."""
import sys,csv
from pathlib import Path
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage8_common import *
from PIL import ImageDraw,ImageFont


@lru_cache(None)
def font(size):return ImageFont.truetype('/usr/share/fonts/MSYH.TTC',size)


def txt(im,x,y,text,sz=20,center=False,color='#1c413a'):
    ImageDraw.Draw(im).text((x,y),text,font=font(sz),fill=color,anchor='mm' if center else 'lm')


def title(w,h,name,sub):
    canvas=Image.new('RGB',(w,h),'white');txt(canvas,22,35,name,30);txt(canvas,23,78,sub,18,color='#506660')
    ImageDraw.Draw(canvas).line((22,103,w-22,103),fill='#dce6e3',width=2)
    return canvas


def read_image(s,t,k):
    if k=='GT':path=DATA/'references'/f'POLAR_{s}_C13_light-{SIDES[t][1]}.png'
    elif k in EXTRAS:path=OUT/'extra'/f'{s}_{t}'/f'{k}.png'
    else:path=folder(s,t)/f'{k}.png'
    return resize(load(path))


def save_panel(canvas,stem):
    canvas.save(OUT/f'{stem}.jpg',quality=95,optimize=True,subsampling=0)
    print(stem,canvas.size)


def panel(stem,name,sub,keys,headers,subjects,side=243,aligned=False,boxes=False):
    # Every subject-light pair appears once; same viewport and mask within a row.
    rowh=side+32; w=44+(side+6)*len(keys)-6
    canvas=title(w,152+2*len(subjects)*rowh,name,sub)
    for j,head in enumerate(headers):txt(canvas,22+side/2+j*(side+6),129,head,20,True)
    for i,s in enumerate(subjects):
        mask=load(OUT/'masks'/f'{s}_eval_alpha.png')[:,:,:1]/255.
        for lt,t in enumerate(SIDES):
            row=2*i+lt; y=151+row*rowh
            label=f'{s}   '+('左光' if t=='L' else '右光')
            for j,k in enumerate(keys):
                x=22+j*(side+6); im=read_image(s,t,k)
                if aligned:
                    gain=1. if k=='GT' else float(DATA_ROWS[(s,t,k)]['scale'])
                    im=np.rint(np.clip(im.astype(float)*gain,0.,255.)*mask).astype('uint8')
                if boxes:im=im[254:654,175:575]
                pic=Image.fromarray(im).resize((side,side),Image.Resampling.LANCZOS)
                canvas.paste(pic,(x,y))
                if j==0:cap=label
                elif k=='GT':cap='实拍'
                else:
                    r=DATA_ROWS[(s,t,k)]
                    if aligned:cap='PSNR  %.2f dB'%float(r['hist_psnr'])
                    else:cap='左减右  %+.2f EV'%float(r['pred_lr_ev'])
                if k=='GT' and not aligned:cap='实拍  %+.2f EV'%float(DATA_ROWS[(s,t,'S7')]['gt_lr_ev'])
                txt(canvas,x+side*.5,y+side+15,cap,16,True,color='#3f5750')
    save_panel(canvas,stem)


def main():
    cv2.setNumThreads(2)
    global DATA_ROWS
    with (OUT/'per_image.csv').open(encoding='utf-8-sig') as f:DATA_ROWS={(r['subject'],r['side'],r['method']):r for r in csv.DictReader(f)}
    assert len(DATA_ROWS)==6*(len(LABELS)+len(EXTRAS))
    for s in SUBJECTS:
        for t in SIDES:save(OUT/'references'/f'{s}_{t}.png',read_image(s,t,'GT'))
    panel('01_polar_raw','01   POLAR  /  六组原始输出与实拍','未对齐曝光。图下为左右脸亮度差，正数表示画面左侧亮。灯位为左右各 36°，背景灯珠不计入前景误差。',
        ['input','M5v2','S6','S7','GT'],['均匀光输入','第四阶段 v2','关闭增强','最终版 · 1.0','实拍真值'],SUBJECTS,256)
    panel('02_polar_aligned','02   去除整体曝光差后，光影形状是否接近实拍？','仅用于诊断：各方案按实拍拟合单一曝光系数并使用同一前景掩膜。下方分数为历史口径，不能当作原始输出。',
        ['input','M2','M4','M5v2','S6','S7','GT'],['均匀光输入','IC-Light 直出','基础版 M4','几何版 v2','关闭增强','最终版 · 1.0','实拍真值'],SUBJECTS,220,True)
    panel('03_geometry','03   几何投影  /  只改变可见性，其余输入相同','放大检查鼻翼、口周与下颌。各列同一张扩散底图，显示原始输出，不使用真值调节亮度。',
        ['no_cast','depth_only','no_bias','S7','GT'],['无投射阴影','单目深度','无坡度偏置','完整几何','实拍真值'],SUBJECTS,248,False,True)
    panel('04_identity','04   面部保护与生成式残差','同一灯位逐项比较。最后一列只作为参照；输出保持原始曝光。编号、方向详见行下说明。',
        ['input','no_ic','no_quotient','no_face','S7','GT'],['原图','无扩散残差','改用生成亮度','无面部保护','完整方案','实拍真值'],SUBJECTS,231)
    panel('05_delight','05   原始光照处理  /  均匀光人像','均匀光输入与强侧光照片的场景不同。分材质消融仅关掉去光环节的分区，联合消融同时撤去下游语义保护。',
        ['input','no_delight','global_fit','no_refine','no_parsing','S7','GT'],['均匀光','停用去旧光','单一材质','无残影精修','关闭全部分区','完整方案','实拍真值'],SUBJECTS,222)
    panel('06_strength','06   方向增强强度  /  同一输入与同一底图','主结果在评测前固定为 1.0；其余强度为敏感性分析。下方为左右脸亮度差，不代表误差。',
        ['input','S6','soft','S7','bold','GT'],['均匀光','关闭 · 0','柔和 · 0.5','默认 · 1.0','加强 · 1.35','实拍真值'],SUBJECTS,236)
    panel('07_guide','07   球谐引导与生成分支','仅替换扩散的初始引导图，并重新运行生成；物理重光照、几何投影和人脸保护保留。',
        ['input','ramp_guide','no_ic','S7','GT'],['均匀光','换成二维渐变','关闭生成残差','完整方案','实拍真值'],SUBJECTS,245)


if __name__=='__main__':main()
