# 室内肖像重光照 HDR 全景

六张全景均为 Poly Haven 发布的 2048 × 1024、2:1 等距柱状投影 OpenEXR。逐张对照了官方 MD5，并用 Neural Gaffer 脚本采用的 OpenCV 解码方式读成浮点 RGB。六张图都保留了超过 1.0 的线性亮度值。

许可为 CC0。[Poly Haven 许可](https://polyhaven.com/license)

[六张全景预览](六张全景预览.jpg)采用逐图色调映射，方便辨认光源和场景。各张预览的显示亮度经过单独调整。

## 逐图出处

| 文件 | 摄影者 | 场景与测试用途 | 来源 |
| --- | --- | --- | --- |
| [pav_studio_03_2k.exr](pav_studio_03_2k.exr) | Grzegorz Wronkowski | 窗光、圆形和矩形柔光箱。适合先试低对比头肩肖像。 | [资产页](https://polyhaven.com/a/pav_studio_03) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/pav_studio_03_2k.exr) |
| [story_studio_04_2k.exr](story_studio_04_2k.exr) | Grzegorz Wronkowski | 主光为醒目的八角柔光箱，白墙和地面提供反射。适合同一场景旋转光向。 | [资产页](https://polyhaven.com/a/story_studio_04) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/story_studio_04_2k.exr) |
| [blocky_photo_studio_2k.exr](blocky_photo_studio_2k.exr) | Sergej Majboroda | 浅色室内、侧窗和较冷的室内灯。适合看大面积照明与墙面补光。 | [资产页](https://polyhaven.com/a/blocky_photo_studio) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/blocky_photo_studio_2k.exr) |
| [poly_haven_studio_2k.exr](poly_haven_studio_2k.exr) | Greg Zaal | 办公空间的多扇窗与顶灯。适合测试真实室内的多光源效果。 | [资产页](https://polyhaven.com/a/poly_haven_studio) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/poly_haven_studio_2k.exr) |
| [art_studio_2k.exr](art_studio_2k.exr) | Oliksiy Yakovlyev | 画室的窗光和顶灯。适合看混合光下的肤色变化。 | [资产页](https://polyhaven.com/a/art_studio) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/art_studio_2k.exr) |
| [studio_small_01_2k.exr](studio_small_01_2k.exr) | Greg Zaal | 黑帘、裸灯和浅色背景。适合检查硬阴影、皮肤高光和发丝轮廓。 | [资产页](https://polyhaven.com/a/studio_small_01) · [原始 EXR](https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/studio_small_01_2k.exr) |

## 接入 Neural Gaffer

将本目录传给环境图预处理脚本的 `--lighting_dir`。脚本从 EXR 生成 `LDR` 和 `HDR_normalized` 两路条件，再将生成目录传给推理的 `--val_lighting_dir`。[仓库预处理脚本](https://github.com/zxrrry/digitalgraphprocessing/blob/101e0095abd323e62f228c882dbab8e81ed8151c/scripts/generate_bg_and_rotate_envir_map.py)

如需测试四个光向，将预处理的 `--frame_num` 与推理的 `--total_view` 同设为 4。六张都参与时，推理使用 `--lighting_per_view 6`。[仓库推理说明](https://github.com/zxrrry/digitalgraphprocessing/blob/101e0095abd323e62f228c882dbab8e81ed8151c/README.md#31-relighting-in-the-wild-single-image-input)
