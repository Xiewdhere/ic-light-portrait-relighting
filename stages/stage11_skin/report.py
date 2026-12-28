from pathlib import Path
import sys,csv,statistics
p=Path(sys.argv[1]);d=p/'metrics'
def get(name):
    with (d/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
pol=get('polar_summary');ppm=get('ppm_summary');moves=get('direction');data=get('diagnostics'); names={'off':'关闭','natural':'自然','strong':'加强'}
lines=['# 皮肤镜面反光 · 三档对照','2026-12-17（北京时间）。所有三档均固定 S10 柔和去旧光 0.60，切换的只有新增反光。','',
'## 同灯实拍验证 · 3 人 6 组','','亮区是各自脸部最亮 5% 的像素，包含漫反射，不等同于镜面分量标注。亮区误差在实拍最亮区域计算，不做曝光拟合。','',
'档位 | 亮区交并比 ↑ | 亮区绝对误差 ↓ | 原始前景 PSNR ↑ | 曝光对齐 LPIPS ↓ | 左右脸误差 EV ↓ | 脸部亮度比 | 固定对齐身份 ↑',
'---|---:|---:|---:|---:|---:|---:|---:']
for r in pol:lines.append(names[r['variant']]+' | '+' | '.join(f'{float(r[k]):.4f}' for k in ['bright_iou','gt_bright_mae','raw_fg_psnr','hist_lpips','lr_error_ev','raw_face_luma_ratio','arc_fixed']))
for tag in ['natural','strong']:
    rr=[r for r in moves if r['group']=='polar' and r['variant']==tag]
    lines+=['',f"{names[tag]}档：{sum(int(r['expected']) for r in rr)}/6 组的新增正亮度变化更多地落在主光一侧。"]
lines+=['','## 26 张人像 · 52 组双灯位回归','','档位 | ArcFace ↑ | 检出 | 最终亮侧符合预期 | 同号并超过 0.10 EV | 平均人脸亮度变化 | 高频相似度','---|---:|---:|---:|---:|---:|---:']
for r in ppm:
    lines.append(f"{names[r['variant']]} | {float(r['arc_ind']):.4f} | {r['detected']}/52 | {r['hits']}/52 | {r['clear']}/52 | {float(r['face_y_change_pct']):+.3f}% | {float(r['face_texture_cos']):.5f}")
lines+=['','此处没有换光实拍真值。相似度只检查身份与底图细节保留，并非真实程度。照片主光位于右侧但人脸朝向另一侧时，镜面位置不一定在画面同侧。', '',
'## 单图查看','','`photos/01_detail.jpg` 查看人脸局部，`02_polar.jpg` 是完整六组，`03_light_swap.jpg` 对照灯位互换。日常肖像与原始强光样本见 `04_everyday.jpg` 和 `05_stress.jpg`。完整包内双击 `compare.html` 进行原尺寸滑动对照。']
(p/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('SUMMARY OK')
