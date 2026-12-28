# Stage 9｜自适应曝光与遮挡修正

2026-12-17（北京时间） · 数字图像处理 / 肖像重光照

## 浏览

完整保留此目录结构，用浏览器打开 `compare.html`。选左右版本后拖动分界线；`photos/` 是可直接插入报告的对照照片。`polar/` 为 3 人各两个灯位；`body/` 为 B04 和 B06 各三种灯光；`cheek/` 是 CFD_WM_225_NT 的左右上光复查；`ppm/` 是按原名单保留的 26 张输入、每张两种目标光。CFD 及实拍数据仅用于许可范围内的本地核对，请勿公开分发。PPM 的 `polar` 指使用了左侧 36° 球谐光，不是拥有实拍参照的 POLAR 数据。

版本：`S7.png` 为未修改的第七阶段，`exposure.png` 只改曝光，`shadow.png` 只改几何投影，`S9.png` 两项合用。非 PPM 组另有无投影对照：`no_cast.png` 与原曝光配对，`S9_no_cast.png` 与新曝光配对。`old_vis.png`/`new_vis.png` 是方向可见性，越白代表遮挡越少，不等于图像亮度。`settings.json` 保存光源方向、集中度及曝光参数等。各分支共用同一张 S7 参考底图，不重新抽取扩散随机数。

## 方法

1. 在线性 RGB 中处理，使用透明度将人物与原有显示背景分开。根据二阶球谐中零阶平均能量 DC、一阶向量归一化长度 k 计算近似漫射余量 DC·(1−k)。只有在高集中、低补光条件下才启用低照度修正，基准为原 HDR 入口的 0.62；用平滑后的表面法线重分配亮暗面的补光，保留原面部细节。输入图中背景足够亮、脸部上中间调与背景同时形成明显反差且目标允许补光时，才启用保守的前景提亮（最高 1.25 EV）。只调人物，不用新显示背景推断第二份光源；高光按最大通道留余量。属于在第七阶段输出上做的曝光补偿，并非恢复真实相机光度或重新估计反射率。多个光源下 k 只代表方向集中度。
2. 使用原有深度与法线融合的 2.5D 高度场，沿主方向锥体采样。仅在采样面高于光线及其偏置时计入遮挡，采用有紧支撑的平滑过渡。沿光线仍贴着原表面时保持接收面坡度偏置，只有光线与表面之间出现明确空隙后才逐渐释放偏置，避免把长距离的自身凸面判成投影；光源越集中，采样锥角越小。使用经过面部保护的无投影底图，对可见直射份额施加一次阴影，再沿用 S7 的方向增强。该干预包含可见性计算和投影合成顺序，不能把全部效应归给某一参数。极端逆光和近均匀照明仍沿用关闭单方向投影的规则。没有改普通背景图的估光方向假设，也没有改变旧光去除、原始模型、身份保护或权重。

## 如何运行

`src/` 是追加到原工程的阶段代码，需有原项目的源码、权重、虚拟环境和 `env.sh`。在 titan 原工程根目录执行。单张新图不需要历史实验的成图，目的目录须不存在。请在空卡上运行，入口一次只选择一张空卡。批量复现实验还需要阶段八与 P1 的原始输出、参考底图及固定名单，不是独立安装包。

```bash
bash src/stage9.sh test
bash src/stage9.sh custom outputs/demo_s9 --portrait 人像.jpg --hdr data/portrait-relighting-indoor-hdr/blocky_photo_studio_2k.exr --strength 1
# 也可把 --hdr … 换成 --photo 背景图.jpg，或 --sh 光照.npz --sh-key irradiance_sh
# 已有第七阶段 custom 文件夹（含 reference/），不必重跑扩散：
bash src/stage9.sh reuse outputs/demo_s9/baseline outputs/demo_s9_repeat
```

新图结果是 `outputs/demo_s9/comparison/S9.png`。已经在原环境中生成黑线回归样本时无需重复 prepare；其他输出务必使用新目录：

```bash
bash src/stage9.sh prepare
bash src/stage9.sh batch --out outputs/stage9_rerun
bash src/stage9.sh evaluate --out outputs/stage9_rerun
bash src/stage9.sh gallery --out outputs/stage9_rerun
```

`protocol.json` 保存冻结名单和运行时脚本指纹，`hashes.json` 保存 264 张主分支成图指纹。入口使用项目自有解释器和隔离参数，模型离线运行。第七阶段保留不变，可直接运行原入口作对照。

## 评价口径

- `metrics/polar_summary.csv` 和 `polar_cases.csv`：沿用第八阶段相同掩膜、画面左右分区、原图关键点和独立重检测。`raw_fg_psnr` 不根据答案对齐曝光；`aligned_fg_psnr` 在相同前景内先对齐再评价。历史 `hist_*` 使用拟合曝光、软遮罩整画布。`raw_face_luma_ratio` 为预测/实拍的平均线性人脸亮度比，`abs_face_exposure_ev` 为逐图取对数后的绝对误差；`lr_error_ev` 衡量左右亮度差与实拍的偏差。推理不读取目标实拍，只有评价与拼图读取。三位受试者是开发样本，照明强度为工程设定，不能宣称绝对物理标定。
- `ppm_summary.csv` 和 `ppm_cases.csv`：26 张 × 2 灯，没有重光照真值。`hits` 指最终画面两侧脸亮度符号和主光方向相符；`hits_above_01` 额外要求差值超过 0.1 EV，仅作敏感性检查。`arc` 对输出重新检测，`arc_fixed` 用输入关键点。该批人像已用于观察问题，属于固定回归集，不是新盲测。
- `body.csv`：相对配对无影底图，固定躯干区域统计压暗量与覆盖率；`vis_lt_*` 是整个人物前景的可见性统计。该组没有几何阴影真值。`cheek.csv`：沿用历史明暗交界处的固定相对坐标，在两侧光照下复查亮度比。原阶段四用的是压缩后的大拼图，当前则比较 S7 与 S9，二者不直接混算。
