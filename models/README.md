# 模型依赖和授权

2026-12-17 · `required.json` 固定正式推理所需的文件相对路径及 SHA-256；`sources.json` 固定下载来源与修订号。权重不包含在交付包中。`python -IB tools/models.py list` 不联网；`fetch` 只供资源准备，须由有权使用模型的用户主动执行。离线运行前请核对所有文件，尤其是需加载的 BiRefNet 和 DSINE 本地代码。下载工具遇到已有文件不匹配时不覆盖。

| 名称 | 用途及来源 |
|---|---|
| [BiRefNet-portrait](https://huggingface.co/ZhengPeng7/BiRefNet-portrait) | 软抠图，模型卡标注 MIT |
| [DSINE](https://github.com/hugoycj/DSINE-hub/tree/a6b7d253d515f57404002da58f0c61e90d0387a3) | 法线；[权重](https://huggingface.co/camenduru/DSINE) 需遵守上游许可。固定的模型代码先关闭额外的编码器预训练下载，再载入完整权重。 |
| [Depth Anything V2 Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) | 相对深度，CC BY-NC 4.0 |
| [Realistic Vision V5.1](https://huggingface.co/stablediffusionapi/realistic-vision-v51) | 扩散底座，CreativeML OpenRAIL-M |
| [IC-Light FC](https://huggingface.co/lllyasviel/ic-light) | 只加载 FC 偏移权重，不需要 FBC |
| [MediaPipe](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite) | Selfie Multiclass 分区模型 |
| [buffalo_l](https://huggingface.co/WePrompt/buffalo_l) | 只用 SCRFD 五点定位限制高光。沿用已锁定的加载器，该加载器初始化两个 ONNX 文件，故须准备 det_10g 与 w600k_r50。遵守 [InsightFace 许可](https://github.com/deepinsight/insightface#license)，限非商业研究。 |

旧 RMBG、IC-Light FBC、AlexNet 评测权重不属于正式推理。旧评测模块会导入 lpips 包，但正式入口没有初始化 LPIPS 网络或计算人脸特征向量。使用素材与模型均须遵守各自许可。
