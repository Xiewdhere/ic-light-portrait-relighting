"""Export matched, unretouched image contact sheets and a fully offline swipe viewer."""
import argparse,sys,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage9 import OUT,ROOT,cases,METHODS


def font(size):
    for path in ['/usr/share/fonts/MSYH.TTC','/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if Path(path).is_file():return ImageFont.truetype(path,size)
    raise RuntimeError('Install a CJK font or edit font() to use one.')


def photo(path):
    with Image.open(path) as im:return im.convert('RGB')


def sheet(dst,title,labels,rows,w,h):
    gap=9; canvas=Image.new('RGB',(len(labels)*(w+gap)+gap,len(rows)*(h+43)+96),'#faf9f6')
    draw=ImageDraw.Draw(canvas)
    draw.text((14,8),title,fill='#202926',font=font(27))
    for i,label in enumerate(labels):
        draw.text((gap+i*(w+gap)+w//2,66),label,anchor='mm',font=font(21),fill='#185541' if label.startswith('S9') else '#34413c')
    for j,(caption,images) in enumerate(rows):
        y=89+j*(h+43)
        for i,img in enumerate(images):
            im=ImageOps.contain(img,(w,h),Image.Resampling.LANCZOS)
            canvas.paste(im,(gap+i*(w+gap)+(w-im.width)//2,y+(h-im.height)//2))
        draw.text((14,y+h+5),caption,fill='#3f4945',font=font(18))
    canvas.save(dst,quality=95,subsampling=0)


def crop(img,box):
    return img.crop(tuple(round(c*s) for c,s in zip(box,img.size*2)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);args=parser.parse_args()
    out=args.out; path=out/'photos'; path.mkdir(exist_ok=True)
    files={(g,k):p for g,k,p in cases()}
    def items(g,k,methods):
        def loc(m):
            if m=='input':return files[g,k]/'input.png'
            if m=='gt':return ROOT/'outputs/stage8_polar/references'/(k+'.png')
            return out/g/k/(m+'.png')
        return [photo(loc(m)) for m in methods]
    keys=[k for g,k in files if g=='polar']
    def label(k):return k[:3]+('  ·  左光' if k[-1]=='L' else '  ·  右光')
    sheet(path/'01_polar.jpg','暗室单灯   /   同机位实拍对照，未按答案调整亮度', ['S7 原版','仅调曝光','仅改投影','S9 两项合用','实拍参考'],
          [(label(k), items('polar',k,(*METHODS,'gt'))) for k in keys],294,294)
    sheet(path/'02_detail.jpg','面部细节   /   原始输出，左右各一例', ['S7 原版','S9 两项合用','实拍参考'],
          [(label(k),[crop(x,(.16,.21,.84,.91)) for x in items('polar',k,('S7','S9','gt'))]) for k in ('030_L','031_R')],396,410)
    rows=[]
    for k in ['B04_blocky','B06_blocky','B04_poly','B06_poly','B04_polar','B06_polar']:
        box=(.145,.43,.93,.87) if k.startswith('B04') else (.27,.20,.76,.50)
        rows.append((k.replace('_','  ·  '),[crop(x,box) for x in items('body',k,('no_cast','S7','shadow'))]))
    sheet(path/'03_body.jpg','交叉手臂与下颌   /   固定曝光，单独检查投射阴影', ['关投影','S7 原投影','新投影'],rows,360,286)
    rows=[]
    for side in 'RL':
        box=(.20,.28,.56,.80) if side=='R' else (.44,.28,.80,.80)
        rows.append(('右上光' if side=='R' else '左上光',[crop(x,box) for x in items('cheek','WM225_'+side,('no_cast','S7','shadow','S9'))]))
    sheet(path/'04_cheek.jpg','脸颊暗带复查   /   固定位置裁切', ['关投影','S7 原版','仅改投影','S9 两项合用'],rows,280,400)
    lamps=('blocky','polar'); tags=[k[:3] for g,k in files if g=='ppm' and k.endswith('blocky')]
    def ppmrow(n):
        im=items('ppm',n+'_blocky',('input','S7','S9'))+items('ppm',n+'_polar',('S7','S9'))
        return ('PPM  ·  '+str(int(n)),im)
    groups=[['028','070','100'],['029','068','069']]+[tags[i:i+7] for i in range(0,len(tags),7)]
    for j,ids in enumerate(groups):
        name=['逆光输入','强原始光与残影'][j] if j<2 else f'固定测试集   /   第 {j-1} 页，共 4 页'
        sheet(path/f'{j+5:02}_ppm.jpg',name,['输入','S7 右侧环境光','S9 右侧环境光','S7 左侧单灯','S9 左侧单灯'],
              [ppmrow(n) for n in ids],245 if j>=2 else 296,312 if j>=2 else 380)
    rows=[g+'/'+k for g,k in files]
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>人像重光照 · S9</title><style>
body{background:#f6f6f3;color:#202b27;font:16px system-ui;margin:2em auto;width:min(94%,1024px)}h1{font-size:24px} select,button{font:inherit;border:1px solid #a1b0a7;border-radius:.4em;background:white;padding:.45em;margin:3px;color:inherit}#stage{width:fit-content;max-width:100%;margin:1em auto;position:relative}img{max-height:64vh;display:block;max-width:100%}#top{position:absolute;inset:0}#line{position:absolute;width:2px;background:white;top:0;bottom:0;box-shadow:0 0 3px #222}input{width:100%;accent-color:#237655}p{font-size:14px;color:#44534a}</style>
<h1>单张肖像重光照 · S9 对照</h1><p>保留相同输入与扩散底图。拖动滑块看左右两版，方向键切换样本。PPM 只有输入照片，没有同光位实拍真值。</p>
<button id="prev">上一张</button><select aria-label="样本" id="sample"></select><button id="next">下一张</button><br>
左 <select id="lhs" aria-label="左侧版本"></select> 右 <select id="rhs" aria-label="右侧版本"></select>
<div id="stage"><img id="base" alt="右版"><img id="top" alt="左版"><div id="line"></div></div>
<input aria-label="对比位置" type="range" min="0" max="100" value="50" id="slider"><p>polar：三人六组暗室实拍试验　·　body：前臂与下颌　·　cheek：暗带复查　·　ppm：26 张人像两套目标光。</p>
<script>const cases=@@LIST@@,q=id=>document.getElementById(id), s=q('sample'),a=q('lhs'),b=q('rhs');cases.forEach(k=>s.add(new Option(k,k)));function draw(){q('top').src=s.value+'/'+a.value+'.png';q('base').src=s.value+'/'+b.value+'.png';}function options(){const m={S7:'S7 原版',exposure:'仅调曝光',shadow:'仅改投影',S9:'S9 两项合用'};if(!s.value.startsWith('ppm/'))Object.assign(m,{no_cast:'原曝光 · 关投影',S9_no_cast:'新曝光 · 关投影'});for(const field of [a,b]){const old=field.value;field.replaceChildren();Object.entries(m).forEach(([k,n])=>field.add(new Option(n,k)));field.value=m[old]?old:field===a?'S7':'S9'}draw()}
function step(n){s.selectedIndex=(s.selectedIndex+n+cases.length)%cases.length;options()}q('prev').onclick=()=>step(-1);q('next').onclick=()=>step(1);s.onchange=options;a.onchange=b.onchange=draw;document.onkeydown=e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)};const slide=q('slider');slide.oninput=()=>{q('top').style.clipPath='inset(0 '+(100-slide.value)+'% 0 0)';q('line').style.left=slide.value+'%'};options();slide.oninput();</script></html>'''
    (out/'compare.html').write_text(html.replace('@@LIST@@',json.dumps(rows)),encoding='utf-8')
    print('GALLERY',len(rows),len(list(path.glob('*.jpg'))))
if __name__=='__main__':main()
