"""Generate a small, outcome-oriented, Chinese user report from the six frozen CSV tables."""
import csv, sys, statistics
from pathlib import Path
root=Path(sys.argv[1]);data=root/'metrics'
def rows(name):
    with (data/(name+'.csv')).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
main=rows('polar_summary');ppm=rows('ppm_summary');cases=rows('ppm_cases');cheeks=rows('cheek');body=rows('body')
names={'S7':'S7 原版','exposure':'仅曝光','shadow':'仅投影','S9':'S9 合用'}
assert len(main)==4 and len(cases)==208
md=['# 第九阶段实验结果','2026-12-17，北京时间 · 固定四组对照 · 指标均先逐图计算再取平均。','',
'## 暗室单灯 · 3 人 × 2 灯','',
'方案 | 未对齐前景 PSNR/dB ↑ | 预测与实拍脸部亮度比（接近 1）| 脸部绝对曝光误差/EV ↓ | 左右脸明暗差误差/EV ↓ | 对齐前景 PSNR/dB ↑ | 历史 LPIPS ↓ | 固定对齐 ArcFace ↑',
'---|---:|---:|---:|---:|---:|---:|---:']
for r in main:
    md.append(names[r['method']]+' | '+' | '.join(f'{float(r[k]):.4f}' for k in ['raw_fg_psnr','raw_face_luma_ratio','abs_face_exposure_ev','lr_error_ev','aligned_fg_psnr','hist_lpips','arc_fixed']))
row=next(r for r in main if r['method']=='S9')
md+=['',f"相对 S7，S9 在 {row['raw_fg_psnr_wins_vs_s7']}/6 组中提升未校正前景 PSNR；在 {row['abs_face_exposure_ev_wins_vs_s7']}/6 组中缩小绝对曝光误差；在 {row['lr_error_ev_wins_vs_s7']}/6 组中缩小左右脸误差；在 {row['arc_fixed_wins_vs_s7']}/6 组中提高固定对齐身份相似度。六组共享三个人，单灯颜色和强度是工程约定。",'',
'## PPM 固定回归集 · 26 张 × 2 灯','',
'方案 | 光照 | 重新检测成功 | 重新检测 ArcFace ↑ | 亮侧同号 | 亮侧同号且超过 0.1 EV | 前景通道触顶像素平均占比',
'---|---|---:|---:|---:|---:|---:']
for r in ppm:
    md.append(f"{names[r['method']]} | {r['light']} | {r['detected']}/{r['n']} | {float(r['arc']):.4f} | {r['hits']}/{r['n']} | {r['hits_above_01']}/{r['n']} | {float(r['mean_clip_pct']):.4f}%")
md+=['','本组不具备重光照真值。统计描述换光响应与身份，不表示真实准确率。样本沿用既有名单，对照中没有按效果增删。','',
'### 原先记录的逆光照片（脸部线性亮度中位数）','',
'编号 | S7 右侧环境光 | S9 右侧环境光 | S7 左侧单灯 | S9 左侧单灯','---|---:|---:|---:|---:']
for n in ('028','070','100'):
    vals=[float(next(r['face_median_y'] for r in cases if r['case']==n+'_'+l and r['method']==m)) for l in ('blocky','polar') for m in ('S7','S9')]
    md.append(n+' | '+' | '.join(f'{x:.4f}' for x in vals))
md+=['','## 几何专项','',
'无遮挡平面、凸面、分离遮挡物和左右 45° 台阶的检查结果见 `checks/synthetic.txt`。第一轮在 031 号右光下出现假暗带，因此改为根据沿光线出现的空隙决定何时释放坡度偏置。试验图见 `checks/031_R_trial1.png`；固定窗口抽查见 `checks/windows.csv`，这些窗口不代表独立量化真值。', '',
'旧黑线位置：原暗带与外侧暗面相距 18 像素，亮度比若远小于 1，提示可能出现暗线。此指标不能替代原图目检。','',
'案例 | S7 | 仅曝光 | 仅投影 | S9','---|---:|---:|---:|---:']
for side in ('WM225_R','WM225_L'):
    row=[float(next(r['ratio_18'] for r in cheeks if r['case']==side and r['method']==m)) for m in names]
    md.append(side+' | '+' | '.join(f'{x:.3f}' for x in row))
md+=['','对照图片见 `photos/`，各版本在 `compare.html` 中可滑动查看。`P1_previous_metrics` 保留上轮三份原指标，不与本阶段的 `metrics/` 混用。']
report=root/'RESULTS.md';report.write_text('\n'.join(md)+'\n',encoding='utf-8')
print('RESULTS_WRITTEN',report)
