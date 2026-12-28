# Stage 11 · 独立皮肤镜面反光试验

2026-12-17（北京时间）。完整包解压后打开 `compare.html`，左右自由选择关闭、自然、加强，使用滑块或交换按钮。`photos/` 有实拍特写、换灯和全名单照片，`RESULTS.md` 汇总数据。默认未合入早期算法；最终是否采用另行决定。

## 保持可拆卸

- `off.png`：S10 额外去旧光强度 0.60 的原样输出，保留 S6 已经存在的微弱反光。PPM 52 组和旧 `mild.png` 逐像素核对。`natural.png`、`strong.png` 在同一底图上增加独立反光，倍率分别为 1.0、2.2。没有重训或更换模型，没有按样本调整倍率，推理不需要对应的实拍真值。
- 输入原图和 S9 输出配套即可运行，S10 的去旧光也可以独立关闭。只需在 titan 原有工程根目录追加 `src/stage11*`。需要 S6 至 S10 的现有依赖、虚拟环境、离线权重和 `env.sh`。用新目的目录，原图不动。`--strength` 仍是 S7 方向增强强度。新图命令依次执行 S9、自适应去旧光和高光对照。若要绕开 S10，将 `DELIGHT=0` 放在 `custom` 命令最前面。

```bash
bash src/stage11.sh custom outputs/demo_s11 --portrait 人像.jpg --hdr data/portrait-relighting-indoor-hdr/blocky_photo_studio_2k.exr --strength 1
# 可替换为 --photo 背景.jpg，或 --sh 参数.npz --sh-key irradiance_sh
# 三档成图保存在 outputs/demo_s11/highlight/ 。已有 S9 的完整单图目录可直接复用：
bash src/stage11.sh reuse outputs/demo_s11/baseline outputs/demo_s11/comparison outputs/demo_s11_nodelight --delight 0
```

## 方法说明

1. 从入射球谐的一阶矩估计主照明方向、光色和方向集中度，正对相机为正 Z。用 DSINE 表面法线与观察方向、主光方向的半程向量计算高光。双粗糙度 GGX 法线分布、Smith 遮蔽、Schlick 菲涅耳近似叠加出宽反射与窄亮峰。方向越分散，反光越宽、强度越小；背光、无有效前向主光时不额外加光。
2. 用原有脸部、皮肤、衣物、透明度与 S9 可见性限制作用范围。用原图五点检测排除眼部、口部，并以宽缓的区域权重减轻脸颊下缘与下颌的连续亮条。根据输入暗区和过曝程度降权。局部细节只调制反光，不平滑底图、不生成虚构毛孔。检测失败时原样返回。
3. 在线性 RGB 上限制新增反光的高光余量，三通道一起压缩。对允许反光的面部区域小幅降低漫反射，最多降低 8.5%，避免把整张脸提亮冒充高光。强光下可能达到上限，并不保证均值完全恒定。已有曝光过度、纹理缺失和旧光残留不会因此复原。
4. 二阶球谐无法表示真实灯具形状；真实皮肤的油脂、粗糙度、反射率等未实测。这是依据目标光重建合理反光的近似分支，不是实测材质恢复，也不处理眼镜、嘴唇或多光源的逐个反射。

## 实验复现与指标

历史回归需在原工程保留 S8 实拍、S9 基准、S10 柔和版与 P1 参考缓存。`prepare` 对缺少高精度可见性图的 PPM 52 组从同一深度模型重新计算，并核对历史三个阈值的覆盖比例。其余 14 组使用 S9 留下的可见性 PNG。单张 `reuse` 优先使用 S9 留下的可见性 PNG；历史 PPM 目录没有这个文件时，改读 `prepare` 产生并校验过的浮点缓存。不要用全白遮罩代替缺失的遮挡数据。

```bash
bash src/stage11.sh test
bash src/stage11.sh prepare
bash src/stage11.sh batch --out outputs/stage11_rerun
bash src/stage11.sh evaluate --out outputs/stage11_rerun
bash src/stage11.sh gallery --out outputs/stage11_rerun
```

- `metrics/polar_cases.csv`、`polar_summary.csv`：沿用 S8 评测与输入掩膜。三位受试者、每人两个方向，用于开发验证而非盲测。未对齐前景 PSNR 不借助实拍调亮度；`hist_*` 为既有曝光对齐后的历史口径。人脸亮度比理想值为 1。用相同的输入脸区分别取预测和实拍中最亮的 5% 像素，`bright_iou` 是二者的交并比；`gt_bright_mae` 为实拍最亮 5% 位置的线性亮度平均绝对误差。这些亮区也包含浅色皮肤、漫反射等，不能当成真实镜面分量标注。`range_ev` 是脸区第 99 百分位与中位数的对数亮度差，`range_error_ev` 是这一差值相对实拍的绝对误差。
- `metrics/diagnostics.csv`、`ppm_summary.csv`：`hits` 统计左右脸亮度差符号与目标主光一致的组数，`clear` 额外要求超过 0.10 EV；PPM 无实拍重光照真值。ArcFace 是相对输入身份相似度。`face_texture_cos` 是和关闭档的面部对数亮度高频余弦相似度，不能证明恢复了底图没有的纹理。`outside_change` 为定义的非作用区域发生变化的像素数；自动分割并不完全准确。
- `metrics/direction.csv`：中央脸区按输入掩膜分为画面左、右两半，只累计相对关闭档新增的正亮度变化。该指标是方向性诊断，侧脸不一定左右均匀。`protocol.json` 与 `hashes.json` 保留推理程序与主图的指纹。数据只在许可范围内使用，含 CFD 的实验结果请勿对外分发。
