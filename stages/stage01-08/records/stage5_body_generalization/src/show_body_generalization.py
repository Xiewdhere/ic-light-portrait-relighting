"""Make matched photographic contact sheets. No retouching or exposure adjustment.
Run on titan with -I; set --font to another CJK font for other machines.
"""
import argparse
import csv
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,default=ROOT/'data'/'body_generalization')
parser.add_argument('--out',type=Path,default=ROOT/'outputs'/'stage5_body_generalization')
parser.add_argument('--font',default='/usr/share/fonts/MSYH.TTC')
parser.add_argument('--stage',choices=['inputs','results','all'],default='all')
args=parser.parse_args()
OUT=args.out
with (args.data/'sources.csv').open(encoding='utf-8-sig') as f:
    rows={r['case']:r for r in csv.DictReader(f)}
INK='#152e2a'; TEAL='#216657'; MUTED='#536963'; LINE='#e0e9e5'; PAPER='#ffffff'

@lru_cache(None)
def font(size):
    return ImageFont.truetype(args.font,size)


def label(im,xy,s,sz=22,c=INK,center=False):
    ImageDraw.Draw(im).text(xy,s,fill=c,font=font(sz),anchor='mm' if center else 'lm')


def sheet(w,h,title,sub):
    im=Image.new('RGB',(w,h),PAPER)
    label(im,(26,34),title,31)
    label(im,(27,79),sub,19,MUTED)
    ImageDraw.Draw(im).line((26,107,w-26,107),fill=LINE,width=2)
    return im


def photo(pid,key):
    with Image.open(OUT/pid/(key+'.png')) as im:
        return im.convert('RGB')


def paste(im,src,x,y,w,h):
    pic=ImageOps.contain(src,(w,h),method=Image.Resampling.LANCZOS)
    im.paste(pic,(x+(w-pic.width)//2,y+(h-pic.height)//2))


def save(im,name):
    im.save(OUT/(name+'.jpg'),quality=95,subsampling=0,optimize=True)
    print(name, im.size)


def inputs():
    im=sheet(1360,994,'身体入镜的人像  /  10 张外部样本','按原比例完整展示  ·  B01–B05 为上身与手臂，B06–B08 为户外，B09–B10 为全身。照片来源：Pexels。')
    for i,pid in enumerate(rows):
        x,y=24+264*(i%5),128+(i//5)*426
        paste(im,photo(pid,'input'),x,y,248,366)
        label(im,(x+124,y+390),pid+'    /    '+rows[pid]['pexels_id'],19,TEAL,True)
    save(im,'00_inputs')
    for g in range(2):
        im=sheet(1092,2130,'前景与几何检查  /  '+str(g+1),'从左至右：输入照片、前景透明度、表面法线、融合高度场。高度图的颜色只在单张内部可比。')
        for r,pid in enumerate(list(rows)[5*g:5*g+5]):
            y=122+r*400
            label(im,(24,y+14),pid+'    '+rows[pid]['description'],20,TEAL)
            for j,key in enumerate(('input','alpha','normals','depth')):
                paste(im,photo(pid,key),24+j*264,y+36,250,352)
        save(im,f'geometry_{g+1}')


def compare(name,title,ids):
    im=sheet(1140,173+len(ids)*584,title,'M5 v2   /   两侧主光高度均为 26°，方位角相对正面为 ±42°。左右按看图者视角；各列未独立调色。')
    for j,lab in enumerate(('输入照片','左上光','右上光')):
        label(im,(206+j*364,139),lab,23,TEAL,True)
    for i,pid in enumerate(ids):
        y=168+584*i
        for j,key in enumerate(('input','L_relit','R_relit')):
            paste(im,photo(pid,key),34+j*364,y,344,516)
        label(im,(35,y+546),pid+'   /   '+rows[pid]['description'],22)
        label(im,(840,y+546),'Pexels   '+rows[pid]['pexels_id'],18,MUTED)
    save(im,name)


def patches(name,title,items):
    im=sheet(1160,180+len(items)*428,title,'每行固定同一张输入与同一光向，只开关投射阴影。未加阴影的底图同样包含法线明暗和生成式光照。')
    for j,lab in enumerate(('原图局部','关闭投影','开启投影')):
        label(im,(208+j*372,138),lab,22,TEAL,True)
    for i,(pid,side,area,note) in enumerate(items):
        y=170+428*i
        for j,key in enumerate(('input',side+'_nocast',side+'_relit')):
            pic=photo(pid,key)
            x0,y0,edge=area
            assert x0+edge<=pic.width and y0+edge<=pic.height
            paste(im,pic.crop((x0,y0,x0+edge,y0+edge)),30+j*372,y,356,356)
        label(im,(30,y+385),pid+'   /   '+('左上光' if side=='L' else '右上光')+'   ·   '+note,21)
    save(im,name)


def outputs():
    compare('01_upper','01    肩颈与上臂  /  不同背景和原有光线',['B01','B02','B03'])
    compare('02_arms','02    手臂与衣物  /  交叠、空隙与配饰',['B04','B05','B06'])
    compare('03_outdoor','03    户外强光  /  逆光与侧身抬手',['B07','B08'])
    compare('04_full','04    全身构图  /  站姿与坐姿',['B09','B10'])
    patches('05_cast','05    投射阴影  /  身体局部对照',[
        ('B01','L',(73,225,345),'下巴、脖颈与锁骨'),('B04','R',(44,313,415),'交叉的前臂与白色衣料'),
        ('B05','L',(95,111,330),'仰头时的下颌与肩颈'),('B08','R',(96,81,340),'抬起的手臂、额头与发丝')])
    patches('06_details','06    复杂构图  /  边缘与支撑关系',[
        ('B06','R',(63,365,257),'手指、眼镜与夹克'),('B07','L',(170,268,310),'宽袖与腰侧空隙'),
        ('B09','L',(134,493,256),'裤脚、足部与地面'),('B10','R',(110,271,390),'坐姿、膝盖与座椅')])


if __name__=='__main__':
    if args.stage in ('inputs','all'): inputs()
    if args.stage in ('results','all'): outputs()
