# 小组答辩导读：从一张输入照片读懂整条流程

先打开 [左右换灯](../results/figures/02_direction.jpg)。固定背景后，鼻翼和两侧脸颊的明暗随灯位反转，胡须、眼睛和皱纹的位置没有随光源移动。答辩要解释的就是这两个问题：**怎样让光照变、怎样让人不变**。第三个问题是加分项：怎样让下巴和手臂真能挡住光？

## 1. 从入口追一张图

在 [run.py](../run.py) 找 `main()`，它负责参数、文件校验和空闲 GPU 选择，不训练模型。再读 [src/pipeline.py](../src/pipeline.py) 的 `render()`：

1. `subject()` 只读人物原片，得到 `b`，包括彩色图、透明度、不同材质的置信度、法线、相对高度和去旧光的两层底图。
2. `light()` 只读目标照明及可选显示背景，得到 `c`。目标光输入与原图的旧光估计分开。
3. `prior()` 计算新光下的物理底图，`relight_fc()` 给出生成式候选。`combine()` 从候选取平滑、受限的亮度修正，`face_aware()` 保护五官。扩散生成的彩色图不会直接作为最终人脸。
4. `finish()` 计算可见性与投影、调整方向和曝光、补偿残留旧光，最后增加自然皮肤反光。输出 `relit.png`。`examples/reference/` 仅供示例生成结束后比对，不作为推理输入。

## 2. 每一步解决什么问题

| 问题 | 代码定位（在文件中搜索函数名） | 输入 → 输出与解释 | 现场可指的图或证据 |
|---|---|---|---|
| 发丝和背景怎样分离？ | [foreground_matting.py](../src/foreground_matting.py) · `extract_alpha`、`decontaminate_foreground` | BiRefNet 得到软透明度；用邻域估计前后景，在线性光下做正则化颜色恢复。边缘透明度不确定时，避免把背景色直接除以很小的透明度。 | [26 张抠图表](../results/tables/matte.csv)，边缘误差高于全图。 |
| 白色衣服为什么会变橙？ | [stage6_segment.py](../src/stage6_segment.py) · `predict`；[stage6_fit.py](../src/stage6_fit.py) · `prob_parts`、`restore_skin` | 仅靠“亮且偏白”会误判过曝皮肤；分出面部、身体皮肤、头发与衣物，并限定供色和受色区域。 | [图 04](../results/figures/04_material.jpg)，看第一行预处理和领口。 |
| 怎样减弱原来的灯？ | [stage6_fit.py](../src/stage6_fit.py) · `robust_field`、`recover`；[stage6_refine.py](../src/stage6_refine.py) · `refine` | 在对数域拟合共享照明趋势，用不同材质的截距分离本色，再局部压缩旧阴影和低频偏色。没法从单张图唯一恢复真实反射率。 | [图 06](../results/figures/06_delight.jpg) 是**后续残留校正**，不要直接当作基础拟合的单项消融。 |
| 法线和深度为何同时使用？ | [normal_and_sh_prior.py](../src/normal_and_sh_prior.py) · `predict_normals`；[geometry_cast_shadow.py](../src/geometry_cast_shadow.py) · `build_fused_portrait_heightfield`、`_poisson_fft_neumann` | DSINE 法线给局部朝向，单目相对深度给整体高低。屏蔽泊松方程让梯度接近法线推导值，同时让高度不过度偏离深度先验。镜像扩展后用 FFT 求解。 | [图 05](../results/figures/05_geometry.jpg)，手臂与胸口是不同高度。没有恢复绝对距离。 |
| 三种目标光如何统一？ | [stage6_light.py](../src/stage6_light.py) · `light`、`read_sh`；[lighting_adapter.py](../src/lighting_adapter.py) · `from_hdr_environment`、`from_ldr_background` | HDR 按立体角积分；普通背景按可见亮区近似；SH 可直接读。每个 RGB 通道 9 个系数。漫反射卷积后将法线代入二阶基函数，得到对应的 RGB 照明。 | [图 03](../results/figures/03_inputs.jpg)，先指左下角，再指脸颊。三列是不同场景，不是三种输入的精度排名。 |
| 扩散模型做了多少？ | [iclight_relighter.py](../src/iclight_relighter.py) · `relight_fc`；[physical.py](../src/physical.py) · `prior`、`combine`；[quotient_fidelity_fusion.py](../src/quotient_fidelity_fusion.py) · `cross_guided_filter` | 物理底图作为扩散引导；用原前景引导平滑亮度比，再将生成结果与物理底图的对数亮度残差限幅、平滑、按材质加权。 | [图 09](../results/figures/09_ablation.jpg) 前两列，查看 [52 组有无扩散记录](../results/tables/ppm_comparison.csv)。 |
| 怎么保住人物身份？ | [stage6_face.py](../src/stage6_face.py) · `face_aware` | 从原图与候选之间的变化中保留低频照明，用原片恢复局部结构；光照变化和五官保真需要取舍。 | [消融表](../results/tables/polar_review.csv) 的 `full` 与 `noFace`，固定对齐 ArcFace 为 0.8655 与 0.7224。 |
| 暗面和投影有何不同？ | [stage9_shadow.py](../src/stage9_shadow.py) · `visibility`、`apply_shadow` | 暗面由法线背离主光形成；投射阴影由其他表面挡光形成。沿主光锥采样 20 条光线、每条 56 步，只有正的有效高度差才产生遮挡；出现空隙后释放局部坡度偏置，只衰减直接光贡献。 | [图 05](../results/figures/05_geometry.jpg) 看手臂下方、颈部；[平面和台阶测试](../results/tables/synthetic.txt)。早期 `raymarch_soft_cast_shadows` 并非终版投影入口。 |
| 方向增强和曝光补偿有何区别？ | [stage7_render.py](../src/stage7_render.py) · `enhance`；[stage9_exposure.py](../src/stage9_exposure.py) · `meter`、`apply_exposure` | 前者在近似保持前景均值时重新分配左右明暗；后者根据目标光能量、集中度和原片逆光证据改变曝光，优先保护高光。 | `noDirection` 亮差误差增至 1.158 EV；`noExposure` 原始前景 PSNR 降至 12.91 dB。 |
| 为什么后面再做一次去旧光？ | [stage10_field.py](../src/stage10_field.py) · `estimate`、`transfer` | 面部保真也可能带回旧亮斑。由原片和中性层估计残留场，柔和档按 0.60 应用。输入很均匀时可能不触发。 | [图 06](../results/figures/06_delight.jpg) 的 29、68、69 号。压暗过曝块不等于找回真实皮肤纹理。 |
| 反光为什么会跟灯移动？ | [stage11_skin.py](../src/stage11_skin.py) · `lobe`、`prepare`、`compose` | 法线越接近光线与视线的半程方向，越可能出现反光。采用双粗糙度 GGX，限制在可见皮肤，避开眼口和过曝区。自然档 1.0。 | [图 07](../results/figures/07_gloss.jpg) 与 [图 10](../results/figures/10_ffhq_gloss.jpg)。白球表示漫反射照明，不是实拍或人脸高光真值。 |

**源码里仍有历史辅助函数。** 判断某项是否属于正式路径，以 `pipeline.render → subject / finish` 的实际调用为准，不要根据文件名或旧注释推断。`arcface_and_metrics.py` 包含检测、身份和感知评价工具；正式生成时只调用五点定位，不靠身份相似度或真值调参数。

### 组内练习：怎样区分鼻影和脸颊黑线？

只在组内打开 [CFD 实验页](../results/cfd/README.md)。对外讲解可指上面的图 05 和平面测试，勿将 CFD 图片带到组外。

1. 先看[五个灯位](../results/cfd/geometry/five_lights.png)。鼻子挡光时，鼻影应随主光移向另一侧；脸颊朝向背光侧时，即使没有其他表面挡光也会变暗。
2. 再看[同位置局部对照](../results/cfd/geometry/cheek.png)。上排是右上光，左列是旧投影。脸颊多出一条比相邻暗面还黑的窄带。第四阶段保留环境补光并调整自遮挡判断后，窄带与外侧暗面的亮度比从 0.3875 变为 0.9840。它只说明这处异常减轻，不能证明整个阴影符合实拍。
3. 最后看[第九阶段复查](../results/cfd/geometry/s9_check.jpg)。在同一行对照「S7 原版」和「仅改投影」，先排除曝光调整的影响。终版要求真正出现遮挡才减光，光线离开接收面后才解除坡度保护。这样既能避免把凸面本身当挡板，又允许前方的鼻子挡光。

## 3. 答辩前分工自测

三人可以按下面的主题交叉练习。分区是阅读建议，不代替实际贡献记录。

- **输入与保真**：能否指着图 04 解释白衣为何误染？能否说清 SH 的 9 项来自 0、1、2 阶共 1+3+5 个基函数？
- **几何与真实感**：用图 05 区分法线造成的暗面与投影，再用图 07 说明漫反射和镜面反射的区别。能否解释为什么单视角高度场处理不了全部多层遮挡？
- **实验与取舍**：在 [正式数字表](../results/official_metrics.csv) 找到原始 PSNR，在 [最终消融](../results/tables/polar_review.csv) 找到 `noIC`、`oldCast` 和 `noGloss`，说明保留模块的理由及代价。

## 4. 被追问时如何回答

**直接调用 IC-Light 能不能做出来？** 终版关掉扩散残差后，生活照的 52 组亮侧判断仍保持同号，平均身份分数从 0.9196 降至 0.9165。实拍原始前景 PSNR 从 17.07 降到 16.70 dB。扩散提供小幅补偿；主要方向控制来自物理照明与后处理。这只是消融，不是已交付的快速模式。

**为什么不用得分更高的旧投影？** 旧路径的原始前景 PSNR 为 17.45 dB，高于终版的 17.07 dB。但无挡板平面在 81° 侧光时可见性约为 0.810，几何上应为 1；修正版通过了平面与凸面测试。旧路径同时改变了合成顺序，不能把分数差全部归到单一偏置参数。

**更强的高光是否更好？** 关闭、自然和加强的亮区 IoU 分别是 0.1258、0.1911、0.2201，但实拍固定对齐身份分数分别是 0.8880、0.8655、0.8424。取自然档是为了平衡反光与身份。最亮 5% 还含有漫反射，不能当作纯镜面反射标注。

**为什么不追求身份分数接近 1？** 直接输出原图也能拿到很高的相似度，却没完成换光。必须同时看身份、目标方向响应和配对实拍误差。

**哪些是小组贡献？** 应明确标注预训练模型和已有数学方法的出处。重点解释针对本任务的统一表示、分材质去光、保真融合、间隙遮挡规则、曝光校正与配对实验。不要将球谐、泊松方程、GGX 或预训练模型说成自行发明或训练。

[返回首页](../README.md) · [指标定义与逐图证据](protocol.md) · [离线演示与真实运行](setup.md)
