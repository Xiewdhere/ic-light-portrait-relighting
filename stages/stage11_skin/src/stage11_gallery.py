"""Make unretouched matched photo sheets, not auto-exposed or contrast stretched."""
from pathlib import Path
import argparse,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage11 import OUT, ROOT, cases, LEVELS
from stage9_gallery import sheet,photo,crop
from PIL import ImageOps
import numpy as np


def gallery(out):
    dest=out/'photos';dest.mkdir(exist_ok=True)
    paths={(g,k):p for g,k,p in cases()}
    def sample(g,k,region=None,ref=False):
        imgs=[photo(out/g/k/(name+'.png')) for name in LEVELS]
        if ref:imgs.append(photo(ROOT/'outputs/stage8_polar/references'/(k+'.png')))
        if region is not None:imgs=[crop(im,region) for im in imgs]
        return imgs
    labels=['关闭新增高光','自然档','加强档']
    real=labels+['同机位实拍']
    polars=[k for g,k in paths if g=='polar']
    caption=lambda k:k[:3]+(' · 画面左光' if k.endswith('_L') else ' · 画面右光')
    sheet(dest/'01_detail.jpg','面部镜面反射  /  同一底图、同一灯位、原始曝光',real,
        [(caption(k),sample('polar',k,(.175,.205,.825,.845),True)) for k in ('030_L','031_R','033_L')],365,365)
    sheet(dest/'02_polar.jpg','实拍对照  /  三位人物，左右各一盏灯',real,
        [(caption(k),sample('polar',k,None,True)) for k in polars],280,280)
    sheet(dest/'03_light_swap.jpg','改变灯位  /  只看单灯下的高光位置',['关闭 · 左光','自然 · 左光','自然 · 右光','关闭 · 右光'],
          [(n,[sample('polar',n+'_'+s,(.175,.205,.825,.845))[i] for s,i in [('L',0),('L',1),('R',1),('R',0)]]) for n in ('030','031','033')],320,320)
    def face(g,k):
        with np.load(paths[g,k]/'reference/person.npz',allow_pickle=False) as b:
            ys,xs=np.where((b['face']>.65)&(b['a']>.98));h,w=b['a'].shape
        x0,x1=np.percentile(xs,[.2,99.8]);y0,y1=np.percentile(ys,[.2,99.8]);x=(x0+x1)*.5;y=(y0+y1)*.5
        r=min(.61*max(x1-x0,y1-y0),.5*h,.5*w); x=np.clip(x,r,w-r); y=np.clip(y,r,h-r)
        return sample(g,k,((x-r)/w,(y-r)/h,(x+r)/w,(y+r)/h))
    ids=[k[:3] for g,k in paths if g=='ppm' and k.endswith('blocky')]
    for name,title,people in [('04_everyday','日常人像  /  左侧球谐单灯',['035','072','087','093']),('05_stress','强旧光与逆光  /  保留原有残留，不补画皮肤细节',['029','068','069','100'])]:
        sheet(dest/(name+'.jpg'),title,labels,[('PPM  '+n,face('ppm',n+'_polar')) for n in people],306,306)
    sheet(dest/'06_body.jpg','半身人像  /  同一人物在不同光源下',labels,[(k,sample('body',k)) for k in ('B04_blocky','B04_polar','B06_poly','B06_polar')],269,404)
    for j in range(4):
        sheet(dest/f'{7+j:02}_ppm.jpg',f'固定回归集   /   右侧环境光与左侧单灯，{j+1} / 4',
             ['右 · 关','右 · 自然','右 · 加强','左 · 关','左 · 自然','左 · 加强'],
             [('PPM  '+n,face('ppm',n+'_blocky')+face('ppm',n+'_polar')) for n in ids[7*j:7*j+7]],208,208)
    options=[]
    for g,k in paths:
        label={'polar':'实拍','ppm':'PPM','body':'身体','cheek':'暗带'}[g]+'  '+k
        options.append([g+'/'+k,label])
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>皮肤高光 · S11</title><style>
    body{font:16px system-ui;color:#223831;background:#f8f9f6;margin:2em auto;width:min(96%,980px)}h1{font-size:1.4rem}p{color:#46564d;font-size:14px}select,button{border:1px solid #b6c1be;background:white;border-radius:.5em;font:inherit;color:inherit;padding:.4em;margin:.2em}#box{position:relative;margin:1em auto;width:fit-content;max-width:100%}img{display:block;max-width:100%;max-height:65vh}#a{position:absolute;inset:0}i{position:absolute;height:100%;width:2px;top:0;background:white;box-shadow:0 0 2px #222}input{width:100%;accent-color:#1c684e}a{color:#146848}</style>
    <h1>皮肤高光 · S11</h1><p>底图为 S10 柔和去旧光。关闭档保留 S9 原有微弱光泽，仅关闭新增项。三档用同一张原片、同一个灯位。</p>
    <button id="prev">上一组</button><select id="pick" aria-label="人像灯位"></select><button id="next">下一组</button><br>
    左<select id="lhs" aria-label="左图"></select>右<select id="rhs" aria-label="右图"></select><button id="swap">交换</button> <a id="open" target="_blank">看右图原尺寸</a>
    <div id="box"><img id="b" alt="右图"><img id="a" alt="左图"><i id="line"></i></div><input type="range" value="50" id="slider" aria-label="滑动比较"><p>拖动分界线查看同一位置，或点交换来回对比。只有实拍组有真实换光参照，见 <a href="photos/02_polar.jpg">六组实拍对照</a>。</p>
    <script>const rows=@@ROWS@@,e=k=>document.getElementById(k),pick=e('pick'),l=e('lhs'),r=e('rhs'),s=e('slider');for(const [k,n] of rows)pick.add(new Option(n,k));for(const x of [l,r])for(const [k,n] of Object.entries({off:'关闭',natural:'自然',strong:'加强'}))x.add(new Option(n,k));r.value='natural';function update(){e('a').src=pick.value+'/'+l.value+'.png';e('b').src=e('open').href=pick.value+'/'+r.value+'.png'}function step(d){pick.selectedIndex=(pick.selectedIndex+d+rows.length)%rows.length;update()}s.oninput=()=>{e('a').style.clipPath='inset(0 '+(100-s.value)+'% 0 0)';e('line').style.left=s.value+'%'};e('prev').onclick=()=>step(-1);e('next').onclick=()=>step(1);e('swap').onclick=()=>{let a=l.value;l.value=r.value;r.value=a;update()};pick.onchange=l.onchange=r.onchange=update;update();s.oninput()</script></html>'''
    (out/'compare.html').write_text(page.replace('@@ROWS@@',json.dumps(options,ensure_ascii=False)),encoding='utf-8')
    print('GALLERY',len(options),len(list(dest.glob('*.jpg'))))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=OUT);gallery(ap.parse_args().out)
