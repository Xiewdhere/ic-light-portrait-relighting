"""Matched photos from the original and semantic runs. No exposure compensation in these sheets."""
from pathlib import Path
from functools import lru_cache
import csv, json
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'outputs/stage5_body_generalization'
OUT=ROOT/'outputs/stage6_semantic'
INK='#1b3230';MUTED='#556860';TEAL='#126a56'


@lru_cache(None)
def font(s): return ImageFont.truetype('/usr/share/fonts/MSYH.TTC',s)


def txt(im,x,y,t,size=22,color=INK,center=False):
    ImageDraw.Draw(im).text((x,y),t,font=font(size),fill=color,anchor='mm' if center else 'lm')


def new(width,height,title,explain,heads):
    im=Image.new('RGB',(width,height),'white')
    txt(im,24,37,title,31);txt(im,25,81,explain,19,MUTED)
    ImageDraw.Draw(im).line((24,109,width-24,109),width=2,fill='#dce5df')
    for j,t in enumerate(heads):txt(im,20+(j+.5)*((width-40)/len(heads)),141,t,21,TEAL,True)
    return im


def put(im,pic,x,y,w,h):
    obj=ImageOps.contain(pic,(w,h),method=Image.Resampling.LANCZOS)
    im.paste(obj,(round(x+(w-obj.width)/2),round(y+(h-obj.height)/2)))


def read(d,key):
    with Image.open(d/(key+'.png')) as f: return f.convert('RGB')


def save(im,key):
    im.save(OUT/(key+'.jpg'),quality=95,subsampling=0,optimize=True)
    print(key,im.size)


def sheet(ids,key,title):
    heads=['原始输入','旧版 · 左上光','新版 · 左上光','旧版 · 右上光','新版 · 右上光']
    im=new(1440,177+len(ids)*470,title,'同样的姿态与前景、同样的两盏虚拟灯、同样的随机种子。每行按原比例展示，未逐张调整曝光。',heads)
    for i,pid in enumerate(ids):
        y=166+i*470
        cells=[read(OUT/pid,'input')]+[read(root/pid,tag+'_relit') for tag in ('L','R') for root in (BASE,OUT)]
        for j,pic in enumerate(cells): put(im,pic,24+280*j,y,272,408)
        txt(im,26,y+436,pid+'    '+sources[pid]['description'],21)
    save(im,key)


def crop_compare(ids,key,title,subtitle,heads):
    im=new(1240,176+len(ids)*448,title,subtitle,heads)
    for i,(pid,area,keys,note) in enumerate(ids):
        y=166+448*i
        for j,(root,k) in enumerate(keys):
            pic=read(root/pid,k).crop(area)
            if k in ('previous_restore','restored'):
                # Undefined RGB outside the matte must not be shown as a processed background.
                matte=read(root/pid,'alpha').convert('L').crop(area)
                pic=Image.composite(pic,read(root/pid,'input').crop(area),matte)
            put(im,pic,26+400*j,y,388,388)
        txt(im,26,y+416,pid+'    '+note,21)
    save(im,key)


def closeups():
    crop_compare([('B04',(50,253,465,668),[(OUT,'input'),(OUT,'previous_restore'),(OUT,'restored')],'预处理：只比较肤色高光修复这一步'),
                  ('B04',(50,253,465,668),[(OUT,'input'),(BASE,'L_relit'),(OUT,'L_relit')],'最终成图：白色短袖与交叉双臂，左上光'),
                  ('B09',(134,153,354,373),[(OUT,'input'),(BASE,'R_relit'),(OUT,'R_relit')],'最终成图：浅色衬衫与折袖，右上光')],
                 '01_white','01   白色衣物与肤色分离','第一行是高光修复前后；第二、三行是最终换光结果。白衣受光仍会改变亮度和色温。',['输入','旧版','新版'])
    def item(k,area,direction,note):
        return (k,area,[(OUT,'input'),(BASE,direction+'_relit'),(OUT,direction+'_relit')],note)
    crop_compare([item('B08',(78,34,410,366),'R','右上光 · 抬起的手臂，观察原有斜向硬影'),
                  item('B01',(73,140,423,490),'L','左上光 · 原片右侧强光，观察脸颊与颈部'),
                  item('B03',(95,138,499,542),'R','右上光 · 两条手臂之间的明暗变化')],
                 '02_old_light','02   反向打光与旧光残留','旧版和新版使用相同的目标灯光。注意手臂内部的旧影与需要保留的结构变化。',['原始输入','旧版换光','新版换光'])


def rooms():
    names=['photo','hdr','sh']
    im=new(1360,1442,'03   同一人像，三种光照输入','第一行显示背景与球谐测光球；下方两行分别使用同一张输入人像。普通图估光，HDR 全景积分，球谐文件配独立背景。',
           ['原始输入','PNG · 单图估光','EXR · 环境光','NPZ · 球谐系数'])
    txt(im,28,238,'使用的背景',23,TEAL);txt(im,28,278,'与光照方向参考',19,MUTED)
    for j,k in enumerate(names,1):
        x=26+330*j;d=OUT/'environment/B06'
        put(im,read(d,k+'_background'),x,168,151,210);put(im,read(d,k+'_sphere'),x+165,202,133,133)
    for i,pid in enumerate(('B02','B06')):
        y=397+i*519;d=OUT/'environment'/pid
        pics=[read(OUT/pid,'input')]+[read(d,k+'_relit') for k in names]
        for j,pic in enumerate(pics):put(im,pic,26+330*j,y,318,469)
        txt(im,27,y+493,pid+'   '+sources[pid]['description'],20)
    save(im,'03_environment')


def ev_arm(pic):
    x=np.array(pic,dtype=np.float32)/255.
    def y(patch):
        rgb=np.median(patch,axis=(0,1))
        return float(np.where(rgb>.04045,((rgb+.055)/1.055)**2.4,rgb/12.92)@np.array([.2126,.7152,.0722]))
    return round(float(np.log2(y(x[245:251,170:184])/y(x[229:235,170:184]))),4)


def compare_metrics():
    white=json.loads((OUT/'white_test.json').read_text())
    arm={'upper_xyxy':[170,229,184,235],'lower_xyxy':[170,245,184,251],'input_EV':ev_arm(read(OUT/'B08','input'))}
    for tag in ('L','R'):
        for version,root in [('old',BASE),('new',OUT)]:
            im=read(root/'B04',tag+'_relit');crop=np.array(im,dtype=float)[380:480,175:330]
            inp=np.array(read(root/'B04','input'))[380:480,175:330]
            good=(inp.min(2)>=220)&(np.ptp(inp,axis=2)<=15)
            patch=crop[good]
            white[version+'_'+tag]={'count':len(patch),'median_RGB':np.median(patch,axis=0).tolist(),
                'median_R_minus_B':float(np.median(patch[:,0]-patch[:,2])),
                'std_R_minus_B':round(float(np.std(patch[:,0]-patch[:,2])),2)}
            arm[version+'_'+tag+'_EV']=ev_arm(read(root/'B08',tag+'_relit'))
    print('WHITE',white);print('ARM',arm)
    summary=dict(arm=arm,white=white)
    for version,root in [('old',BASE),('new',OUT)]:
        summary[version]=json.loads((root/'body_summary.json').read_text())
    with (OUT/'relight_stress.csv').open() as f: stress=list(csv.DictReader(f))
    for profile in ('broad','hard'):
        rows=[r for r in stress if r['profile']==profile]
        summary[profile]={k:round(float(np.mean([float(r[k]) for r in rows])),5) for k in rows[0] if k.endswith('_EV')}
    (OUT/'comparison.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SUMMARY',summary['old'],summary['new'],summary['broad'],summary['hard'])


if __name__=='__main__':
    with (ROOT/'data/body_generalization/sources.csv').open(encoding='utf-8-sig') as f:
        sources={r['case']:r for r in csv.DictReader(f)}
    closeups();rooms()
    sheet(['B01','B02','B03'],'04_upper','04   肩颈和手臂')
    sheet(['B04','B05','B06'],'05_clothes','05   衣物与遮挡')
    sheet(['B07','B08'],'06_outdoor','06   户外强光')
    sheet(['B09','B10'],'07_full','07   全身站姿与坐姿')
    compare_metrics()
