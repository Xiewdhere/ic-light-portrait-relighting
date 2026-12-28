# 第十阶段 · 自适应去旧光

2026-12-17（北京时间）｜以第九阶段第二版为固定基线，独立入口，不改早期程序及旧结果。

**先看图**：离线打开 `compare.html`，左为 S9，右为 S10；可用下拉框切换样本并拖动滑块。`photos/01_cases.jpg` 是三个重点样例，`02_face.jpg` 与 `03_apron.jpg` 为同位置局部图，`04_all.jpg` 到 `07_all.jpg` 保留 26 张原名单，`08_neutral.jpg` 是解释算法的中性层诊断图。禁止将受限的人像数据转发至未经许可的仓库。

## 方法与边界

原有 S6 已做过一次材质分区去光。为了保住五官，面部保护从输入原图恢复高频细节；这也可能保留部分光照交界。S10 处理的是**经过这些步骤之后仍然存在的原始光照**，不重训网络，不替换人脸，不重新估算目标光。S9 成图与 S7 单张流程的 `reference/` 需配套。

1. 把原始中性层送入同一套人脸保护函数，得到一个诊断用的中性层近似。它用于判断哪些原有明暗在保护细节时仍会保留，不是从单张照片测得的真实反射率。
2. 根据输入原图的线性亮度分位差、左右差异、至少两个通道很亮的像素比例及跨尺度局部变化生成校正强度。脸部、身体区域分开判断。没有足够证据就保留旧结果。该判断不接收目标灯位、照片编号或实拍真值。
3. 在对数亮度域按皮肤与服装估计残留光照。皮肤使用多尺度、带权的保边滤波；过曝区域仅用邻域可靠肤色约束低频颜色，无法恢复传感器已经丢失的纹理。彩色衣料按环状色相的重叠范围分组，避免把亮处褪色的同块布料完全拆开；对大面积同色区域优先处理，尽量不动白色印花与小图案。
4. 利用原中性层和校正后中性层的比值补偿 S9 线性前景，叠加高光限制后再恢复背景。增益与色度场仅由原图及中性信息得到，同一个人不同灯位必须通过逐字段指纹核对。此方法对应近似的乘性照明分离，在已有渲染后补偿；不会重跑 IC-Light，不能把非线性相机响应、老光与新光精确分开。默认保护低透明区域和背景。

## 在 titan 原工程运行

源码增量在 `src/`，需要原工程及第六、七、九阶段依赖。新图用空闲显卡先计算 S9，S10 残留校正只用 CPU；已生成 S9 的照片可直接用 `reuse`。新输出目录必须事先不存在。

```bash
bash src/stage10.sh custom outputs/demo_s10 --portrait 人像.jpg --hdr data/portrait-relighting-indoor-hdr/blocky_photo_studio_2k.exr --strength 1
# 最终图 outputs/demo_s10/delight/S10.png；此处 --strength 沿用第七阶段方向增强定义。
bash src/stage10.sh reuse outputs/demo_s10/baseline outputs/demo_s10/comparison outputs/demo_s10_half --strength 0.5
# reuse 的 --strength 为额外去旧光强度，0 完全保留 S9，1 默认自适应。
```

重现实验需保留原工程 `outputs/stage9_adaptive_v2`、`outputs/p1_indep`、`outputs/p1_cast*`、`cache/stage6`、`cache/stage8`、`cache/stage9` 等历史中间量。在工程根目录用一个新路径运行：

```bash
bash src/stage10.sh batch --out outputs/stage10_repeat
bash src/stage10.sh evaluate --out outputs/stage10_repeat
bash src/stage10.sh test --out outputs/stage10_repeat/metrics
bash src/stage10.sh gallery --out outputs/stage10_repeat
```

## 柔和强度对照

`photos/09_strength.jpg` 比较 0、0.60、1.00 三个强度。PPM 的 52 组都额外运行相同的 0.60 档，每个目录的 `mild.png` 可单独查看，数据见 `metrics/mild.csv` 及 `metrics/mild_local.csv`。强度归零时逐像素保留基线。在线性前景上用对数增益插值，不是在两张输出照片之间做透明度混合。`compare.html` 用于查看 S9 与完整强度的对照。该档位在查看完整强度结果后追加，属于探索性实验。

## 评价口径

- `metrics/summary.csv` 与 `cases.csv`：保留原 PPM 名单及两种灯光。方向看人脸中央左右亮度均值之比的以 2 为底对数（均加 0.005，正数为画面左亮）。`hits` 为符号符合目标，`clear` 还要求亮度差超过 0.1 EV。`arc` 为重新检测的身份相似度。原版以及逐像素未变的结果沿用同一张图已核对过的身份分数。PPM 没有换光实拍，不能将这些数值写作恢复准确率。
- `metrics/inputs.csv`：输入与中性层诊断，统计输入证据、实际启用情况以及各层的左右差。`metrics/local.csv`：在输入照片上预先定义的同一对局部区域，记录两块亮度中位数的有符号差及绝对差。对照区域在 `stage10_local.py`，不参与任何校正过程。局部反差也可能含有新光或材质差，是残留诊断而非真值。`metrics/logo.csv` 单独检查围裙印花。
- `metrics/stress.csv` 和 `stress_summary.csv`：10 张开发照片，各在线性前景施加两种相反的渐变光、硬边光、条纹光。固定语义与法线，重算原中性层并模拟身份保护，再比较 S10 中性层。指标为同一区域两次对数亮度差的空间标准差，单位 EV，越低表示对原始光照越不敏感。它不是实际成图 PSNR，也不能单独说明细节保存程度。早期硬边模板可能没有切过脸部，需分区域阅读。
- `hashes.json` 保存全部对照成图指纹。`protocol.json` 保存推理代码与 S9 版本指纹。POLAR 三人六灯位组合是均匀输入的回归检查，不能作为独立泛化结论。29、68、69 用于开发观察，不宣称盲测。
