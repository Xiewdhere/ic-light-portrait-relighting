"""B04: isolated diagnostic for a white T-shirt. This does not modify the experiment.
Replay only highlight restoration, using saved uint8 opacity and normal previews.
Opaque interiors equal the input in decontaminate_foreground. Quantization near the
boundary makes this a diagnostic reconstruction, not a bit-exact pipeline dump.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import sys
import argparse
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
SRC = Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from lighting_adapter import srgb_to_linear, linear_to_srgb
from normal_and_sh_prior import restore_clipped_skin_highlights


def check(out,font):
    d=out/'B04'
    def load(key):
        with Image.open(d/(key+'.png')) as im:
            return np.array(im)
    rgb=load('input')
    alpha=load('alpha').astype(np.float32)/255.
    norm=(load('normals').astype(np.float32)-(1-alpha[...,None])*242)/np.maximum(alpha[...,None],1/255)
    norm=np.clip(norm/127.5-1,-1,1)
    norm=norm/np.maximum(np.linalg.norm(norm,axis=-1,keepdims=True),1e-6)
    after=linear_to_srgb(restore_clipped_skin_highlights(srgb_to_linear(rgb),norm,alpha))
    # Upper-middle chest below neckline, away from the arms. Only clear neutral 8-bit whites.
    box=(175,380,330,480)
    x,y,X,Y=box
    roi=np.zeros_like(alpha,dtype=bool);roi[y:Y,x:X]=True
    roi &= (alpha>.99) & (rgb.min(2)>=220) & (np.ptp(rgb,axis=2)<=15)
    assert roi.sum()>100
    def stats(arr):
        f=arr.astype(np.float32)
        return {'median_RGB':np.median(f[roi],axis=0).tolist(), 'median_R_minus_B':float(np.median((f[:,:,0]-f[:,:,2])[roi]))}
    imgs=[rgb,after,load('L_nocast'),load('L_relit')]
    result=dict(chest_box_xyxy=box,n=int(roi.sum()),input=stats(imgs[0]),restored_replay=stats(imgs[1]),
                left_no_cast=stats(imgs[2]),left_final=stats(imgs[3]))
    print(result)
    (out/'B04_color_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    target=Image.new('RGB',(1440,455),'white');draw=ImageDraw.Draw(target)
    font1=ImageFont.truetype(font,29);font2=ImageFont.truetype(font,20)
    draw.text((22,19),'B04    白色短袖上的色斑从哪里来？',fill='#152e2a',font=font1)
    draw.text((22,69),'第二列用保存的透明度和法线预览重放高光修复；后两列来自同一张左上光结果，只有投影开关不同。',font=font2,fill='#536963')
    for i,(im,name) in enumerate(zip(imgs,['输入原图','重放高光修复后','合成底图 · 无投影','最终结果 · 有投影'])):
        crop=Image.fromarray(im).crop((51,304,461,630)).resize((340,270),Image.Resampling.LANCZOS)
        target.paste(crop,(16+i*356,122))
        draw.text((186+i*356,421),name,fill='#216657',font=font2,anchor='mm')
    target.save(out/'07_white_shirt_check.jpg',quality=96,subsampling=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=SRC.parent/'outputs'/'stage5_body_generalization')
    p.add_argument('--font',default='/usr/share/fonts/MSYH.TTC')
    args=p.parse_args();cv2.setNumThreads(2);check(args.out,args.font)
