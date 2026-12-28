"""Matched full-frame and neutral-background photographic comparisons."""
from pathlib import Path
import argparse,sys
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageOps
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/stage7_environment'
TAGS=('photo','hdr','sh')
HEADS=('普通背景图  ·  左侧窗光','HDR  ·  右侧窗光','球谐系数  ·  暖色室内光')
@lru_cache(None)
def font(size):return ImageFont.truetype('/usr/share/fonts/MSYH.TTC',size)


def txt(im,x,y,s,size=20,c='#1f4039',center=False):
    ImageDraw.Draw(im).text((x,y),s,font=font(size),fill=c,anchor='mm' if center else 'lm')


def sheet(name,sub,cols,rows,tw,th):
    width=48+(tw+12)*len(cols)-12; height=166+len(rows)*(th+57)
    im=Image.new('RGB',(width,height),'white')
    txt(im,24,33,name,30);txt(im,24,79,sub,18,'#536a64')
    ImageDraw.Draw(im).line((24,106,width-24,106),fill='#dce3df',width=2)
    for j,col in enumerate(cols):txt(im,24+j*(tw+12)+tw/2,137,col,21,'#206b58',True)
    for i,(title,paths) in enumerate(rows):
        top=163+i*(th+57)
        for j,path in enumerate(paths):
            with Image.open(path) as pic:
                p=ImageOps.contain(pic.convert('RGB'),(tw,th),method=Image.Resampling.LANCZOS)
                im.paste(p,(24+j*(tw+12)+(tw-p.width)//2,top+(th-p.height)//2))
        txt(im,24,top+th+25,title,20)
    return im


def run(dest,ids):
    def row(pid,variant):return [dest/pid/(t+'_'+variant+'.png') for t in TAGS]
    def save(name,panel):
        panel.save(dest/(name+'.jpg'),quality=96,subsampling=0,optimize=True)
        print(name,panel.size)
    for pid in ids:
        w=420;h=420 if pid.startswith('CFD') else 630
        panel=sheet(pid+'    /    相同输入下的环境光对照','每列使用同一份光照和同一张背景。两行间只调整人物受光；未对照片单独补光或调色。',HEADS,
                    [('上一版',row(pid,'old')),('新版',row(pid,'new'))],w,h)
        save(pid+'_compare',panel)
    for name,title,sub,variant in [('01_rooms','三种环境光  /  实际背景','每行使用同一张肖像和同一随机种子。背景与光照沿用上一版，统一使用相同的增强强度。','new'),
                                   ('02_fixed','三种环境光  /  固定灰底','将已渲染的人物放到相同灰底，方便观察脸颊、肩颈和袖口。灰底不参与光照计算。','fixed')]:
        chosen=ids[:3]
        save(name,sheet(title,sub,HEADS,[(pid,row(pid,variant)) for pid in chosen],345,505))
    chosen=[ids[0],ids[-1]] if len(ids)>1 else ids
    for pid in chosen:
        save(pid+'_fixed',sheet(pid+'    /    固定灰底的前后对照','上下两行使用相同灰底和同一人物。观察左右脸颊、下颌与衣领，排除换背景带来的视觉差异。',HEADS,
             [('上一版',row(pid,'fixed_old')),('新版',row(pid,'fixed'))],420,420 if pid.startswith('CFD') else 630))
    # Local close-ups, all panels at the same scale within a row, no stretching.
    areas={'B06':(131,142,343,354),'B04':(126,109,384,367),'B05':(114,60,404,350),'CFD_AF_216_NT':(110,106,658,654)}
    pane=Image.new('RGB',(1140,165+398*len(ids)),'white');txt(pane,24,34,'光向与色温  /  面部特写',30)
    txt(pane,24,79,'统一灰底，按同一位置裁剪。不同列使用不同场景的光照，不代表三种文件格式各自带有固定的颜色。',18,'#536a64')
    for j,col in enumerate(HEADS):txt(pane,200+j*368,134,col,20,'#206b58',True)
    for i,pid in enumerate(ids):
        for j,path in enumerate(row(pid,'fixed')):
            with Image.open(path) as pic:
                crop=pic.crop(areas[pid]).resize((352,352),Image.Resampling.LANCZOS)
                pane.paste(crop,(24+368*j,164+398*i))
        txt(pane,24,536+398*i,pid,18)
    save('03_faces',pane)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--cases',nargs='+',default=['B06','B04','B05','CFD_AF_216_NT'])
    args=p.parse_args();run(args.out,args.cases)
