# 复现实验与引用数字

版本：DIP26-Q2-v1.0，2026-12-17（北京时间）。

- 交付工程将同一组算法按最终实际依赖顺序运行。原 S7 参照图、旧投影支路、额外高光强度和中间压缩包不是正式输出。新入口使用无投影底图后再施加 S9 遮挡，保留 S11 单图路径的 8 位可见性量化点。已有 PPM 批量实验用的是当时匹配的浮点缓存，重新引用数字时以原实验表为准。
- `examples/portrait.png` 是经 FFHQ 对齐的 00143（Desie Roberts，CC BY 2.0），原片出处见 `sources/FFHQ.txt`。三种目标光分别为 36° 画面左侧方向光、Poly Haven 的 blocky_photo_studio 2K EXR 与 pav_studio_03 普通照片。展示的是不同条件，不比较输入类型的优劣。房间光素材来自 [Poly Haven](https://polyhaven.com)，CC0。
- `results/official_metrics.csv` 的 `display` 列供引用。POLAR 三人各两盏灯；主要引用未校正前景 PSNR、左右脸明暗差绝对误差和固定对齐身份相似度。对齐 PSNR、历史整幅软掩膜 PSNR 不能与原始前景 PSNR 混写。[POLAR 数据许可](https://huggingface.co/datasets/Rex0191/POLAR)。
- PPM-100 26 张照片共 52 组为固定回归集，没有重光照真值。亮侧符号相符及超过 0.1 EV 需分开表述。透明度标注按每张原图计一次。旧光 0.60 是 `mild.csv`，不是 S10 完整 1.00。原始强光和丢失纹理保留为局限。
- 14 方案、84 组的 `polar_review.csv` 与 `polar_detail.csv` 以 S11 自然档为参照。`noIC` 为关闭亮度残差，并非独立的快速命令。`noExposure`、`noDirection`、`noFace`、`noCast`、`noGloss` 分别关闭曝光、方向增强、面部保护、可见性遮挡、额外高光。`oldCast` 是旧投影整条路径。各项收益不可相加。计时表是分项中位数，不是端到端耗时。
- 带光球或全景缩略图的结果只作汇报，不是算分输入。未收录受限 CFD 肖像。PPM 与 Pexels 仅用于授权范围内的课程展示。进一步对外分享前须复核许可。

本目录为推理和查阅版。大规模全量实验与历史缓存仍在开发工程；`delivery/01_final_v1` 收录锁定清单，`delivery/01b_light_insets` 保存逐图角标素材，`delivery/_internal` 是原实现快照。上述目录不需要放入新电脑的运行路径。
