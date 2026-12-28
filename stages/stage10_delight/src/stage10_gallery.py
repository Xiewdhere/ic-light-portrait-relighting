"""Photographic contact sheets and offline S9/S10 swipe viewer."""
from pathlib import Path
import argparse,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage10 import OUT,cases
from stage9_gallery import sheet,photo,crop


def main(out):
    dest=out/'photos';dest.mkdir(exist_ok=True)
    paths={(g,k):p for g,k,p in cases()}
    def row(n,area=None):
        key=f'{n:03d}_blocky'; p=paths['ppm',key]
        ims=[photo(p/'input.png')]+[photo(out/'ppm'/f'{n:03d}_{l}'/(m+'.png')) for l in ('blocky','polar') for m in ('S9','S10')]
        if area:ims=[im.crop(area) for im in ims]
        return f'PPM   {n}',ims
    names=['输入原图','S9 右侧环境光','S10 右侧环境光','S9 左侧单灯','S10 左侧单灯']
    sheet(dest/'01_cases.jpg','原始强光   /   两种目标光下的同图对照',names,[row(i) for i in [29,68,69]],292,390)
    sheet(dest/'02_face.jpg','脸部特写   /   相同位置、相同比例',names,[row(29,(77,238,382,543)),row(69,(157,112,500,455)),row(68,(189,41,437,289))],280,280)
    sheet(dest/'03_apron.jpg','局部强光   /   围裙、胸口和肩部',names,[row(68,(130,313,520,768)),row(69,(0,397,570,764))],292,330)
    inputs=[int(k[:3]) for g,k in paths if g=='ppm' and k.endswith('blocky')]
    for j in range(4):
        sheet(dest/f'{j+4:02}_all.jpg',f'固定测试集   /   第 {j+1} 页，共 4 页',names,[row(i) for i in inputs[j*7:j*7+7]],220,278)
    group=[]
    for n in (29,68,69):
        k=f'{n:03d}_blocky';p=paths['ppm',k];d=out/'ppm'/k
        group.append((str(n),[photo(p/'input.png'),photo(p/'reference/neutral_refined.png'),photo(d/'proxy.png'),photo(d/'recovered.png')]))
    sheet(dest/'08_neutral.jpg','原有光照残留   /   中性层诊断，未加目标灯',['输入','原中性层','模拟面部保护后','S10 残留校正后'],group,296,395)
    rows=[g+'/'+k for g,k in paths]
    page='''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>自适应去旧光</title>
<style>body{margin:1.5em auto;width:min(92%,940px);background:#f8f8f6;color:#202d27;font:16px system-ui}button,select{background:white;border:1px solid #a9b9ae;border-radius:6px;font:inherit;padding:7px}#wrap{position:relative;width:fit-content;max-width:100%;margin:14px auto}img{display:block;max-width:100%;max-height:68vh}#left{position:absolute;inset:0}#edge{width:1px;background:white;box-shadow:0 0 3px black;position:absolute;top:0;bottom:0}input{width:100%;accent-color:#286449}p{color:#59635f}</style>
<h2>自适应去旧光 · S9 与 S10</h2><button id="prev">上一张</button> <select id="sample" aria-label="选择样本"></select> <button id="next">下一张</button> <span id="msg"></span><p>左侧 S9，右侧 S10。拖动下方滑块；可点图在新标签页查看新版原图。</p><div id="wrap"><a id="full" target="_blank"><img id="right" alt="新版"><img id="left" alt="旧版"></a><div id="edge"></div></div><input type="range" value="50" id="slider" aria-label="对照位置"><p>blocky 为右侧环境光，ppm 中的 polar 为左侧球谐单灯。仅目录 polar 下的三人六组有同灯实拍参考。</p>
<script>const data=@@CASES@@,el=k=>document.getElementById(k),sel=el('sample'),sl=el('slider');data.forEach(([k,m])=>sel.add(new Option(k,k)));function load(){const k=sel.value;el('left').src=k+'/S9.png';el('right').src=el('full').href=k+'/S10.png';el('msg').textContent=data[sel.selectedIndex][1]?'已校正':'与旧版相同'}function step(n){sel.selectedIndex=(sel.selectedIndex+n+data.length)%data.length;load()}sel.onchange=load;el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);sl.oninput=()=>{el('left').style.clipPath='inset(0 '+(100-sl.value)+'% 0 0)';el('edge').style.left=sl.value+'%'};sel.value='ppm/069_blocky';load();sl.oninput()</script></html>'''
    data=[(r,json.loads((out/r/'settings.json').read_text())['changed']) for r in rows]
    (out/'compare.html').write_text(page.replace('@@CASES@@',json.dumps(data)),encoding='utf-8')
    print('GALLERY',len(rows),'cases')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);main(parser.parse_args().out)
