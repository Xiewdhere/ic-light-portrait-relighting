"""Read the frozen quantitative tables and generate a portable short summary."""
from pathlib import Path
import sys,csv,json
out=Path(sys.argv[1]); m=out/'metrics'
def rows(name):
    with (m/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary=rows('summary');cases=rows('cases');local=rows('local');stress=rows('stress_summary')
print('main cases',len(cases))
lines=['# 自适应去旧光 · 本次测量结果','2026-12-17（北京时间），固定第九阶段第二版的两套光照，原始名单不变。','',
       '### 左右响应与身份（PPM）','',
       '子集 | 方法 | 张数 | 检出 | 平均 ArcFace | 符号相符 | 符号相符且大于 0.1 EV','---|---|---:|---:|---:|---:|---:']
for r in summary:
    lines.append(' | '.join(r[k] for k in ('subset','method','n','detect','arc','hits','clear')))
lines+=['','### 原有强光的局部对照','', '灯位中的 blocky 指右侧环境光，polar 指左侧球谐单灯。29 号为有符号的左右脸亮度差，其他区域为旧亮斑与相邻区域的绝对亮度差。以下单位均为 EV。','','样本 | 区域 | 原照片 | S9 | S10','---|---|---:|---:|---:']
for row in cases:
    if row['case'].startswith('029_') and row['method']=='S9':
        k=row['case'];new=next(x for x in cases if x['case']==k and x['method']=='S10')
        orig=next(x for x in rows('inputs') if x['first_case'].startswith('029_'))
        lines.append(f"{k} | 左右脸 | {float(orig['raw_lr']):.3f} | {float(row['lr_ev']):.3f} | {float(new['lr_ev']):.3f}")
for r in local:
    if r['method']!='S9':continue
    q=next(x for x in local if x['case']==r['case'] and x['patch']==r['patch'] and x['method']=='S10')
    lines.append(f"{r['case']} | {r['patch']} | {abs(float(r['original_ev'])):.3f} | {float(r['abs_ev']):.3f} | {float(q['abs_ev']):.3f}")
lines+=['','### 中性层成对干扰试验','', '同一区域两次对数亮度差的标准差，越低越一致，不能当作换光真值精度。','','干扰 | 区域 | 原中性层加面部保护 | 残留校正后 | 改善数 | 变差数','---|---|---:|---:|---:|---:']
for r in stress:lines.append(f"{r['profile']} | {r['region']} | {float(r['s9proxy_ev']):.4f} | {float(r['s10proxy_ev']):.4f} | {r['improved']}/{r['n']} | {r['worse']}/{r['n']}")
mild=rows('mild')
lines+=['','### 追加的 0.60 档','',f"PPM 共 {len(mild)} 组。ArcFace 平均 {sum(float(r['arc']) for r in mild)/len(mild):.4f}，亮侧同号 {sum(int(r['hit']) for r in mild)}/52，且超过 0.1 EV 的有 {sum(int(r['clear']) for r in mild)}/52。此档位未用实拍真值调参。",'','### 保护性检查','']
for g in ('polar','body','cheek','ppm'):
    rs=[x for x in cases if x['group']==g and x['method']=='S10']
    lines.append(f"- {g}：{sum(int(x['identical']) for x in rs)}/{len(rs)} 组 S10 与 S9 逐像素一致。")
lines+=['','本轮按同色材质和输入光照证据做局部补偿，纯白过曝内部的原始纹理仍不可恢复；对强色偏、反光、复杂花纹、浓妆或明显侧脸，建议查看原尺寸对照。']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('RESULTS_OK')
