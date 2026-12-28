# 肖像重光照测试图与出处

共 25 张方图，包含 19 张模型输入和 6 张灯光参考。CFD、FFHQ 以及 `POLAR/inputs` 可作为输入。`POLAR/references` 中的参考图与同编号输入对应。

## CFD · 8 张 · 700 × 700 JPG

取自 CFD 官网公开的 Emotional Tears 补充包，选用无泪的中性表情原始肖像（文件名后缀 `NT`）。补充包已裁成方图，这里保留其 JPG。样本按头顶留白、左右亮度和肩部轮廓筛选。仅限非商业科研，CFD 条款禁止转交给第三方，包括云端 AI 图像处理服务。

数据出处见 [CFD 资源与条款](https://www.chicagofaces.org/resources/)、[Ma、Correll 与 Wittenbrink（2015）](https://doi.org/10.3758/s13428-014-0532-5) 和 [Zickfeld 等（2021）](https://doi.org/10.1016/j.jesp.2021.104137)。

| 本地文件 | 下载包内路径 | 数据源 |
| --- | --- | --- |
| [CFD_AF_216_NT.jpg](CFD/CFD_AF_216_NT.jpg) | `emotional tears/Image Files/A/AF_216_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_AM_252_NT.jpg](CFD/CFD_AM_252_NT.jpg) | `emotional tears/Image Files/A/AM_252_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_BF_005_NT.jpg](CFD/CFD_BF_005_NT.jpg) | `emotional tears/Image Files/B/BF_005_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_BM_022_NT.jpg](CFD/CFD_BM_022_NT.jpg) | `emotional tears/Image Files/B/BM_022_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_LF_244_NT.jpg](CFD/CFD_LF_244_NT.jpg) | `emotional tears/Image Files/L/LF_244_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_LM_232_NT.jpg](CFD/CFD_LM_232_NT.jpg) | `emotional tears/Image Files/L/LM_232_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_WF_037_NT.jpg](CFD/CFD_WF_037_NT.jpg) | `emotional tears/Image Files/W/WF_037_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |
| [CFD_WM_225_NT.jpg](CFD/CFD_WM_225_NT.jpg) | `emotional tears/Image Files/W/WM_225_NT.jpg` | [CFD 官网 ZIP](https://www.chicagofaces.org/cfd_current/resources/emotional_tears_07-10-24.zip) |

## FFHQ · 8 张 · 1024 × 1024 PNG

使用 NVIDIA 发布时对齐并裁切的 1024 × 1024 构图。部分照片为较紧的近景，肩线保留较少。文件取自 FFHQ 的无损 WebP 副本，导出为 PNG 后逐张核对了 RGB 像素校验值。摄影者与单图许可来自 FFHQ 元数据的 Flickr 采集记录，数据集整体采用 CC BY-NC-SA 4.0。

资料见 [NVIDIA FFHQ](https://github.com/NVlabs/ffhq-dataset)、[Karras 等（2019）](https://arxiv.org/abs/1812.04948)、[取图分片](https://huggingface.co/datasets/gaunernst/ffhq-1024-wds/blob/main/00000.tar) 和 [元数据副本](https://huggingface.co/datasets/student/FFHQ/blob/main/ffhq-dataset-v1.json)。

| 本地文件 | 原摄影者或账号 | 原图与数据集存档 | 单图许可 |
| --- | --- | --- | --- |
| [FFHQ_00002.png](FFHQ/FFHQ_00002.png) | Presidencia El Salvador | [Flickr 原图](https://www.flickr.com/photos/fotospresidencia_sv/39217060254/) · [FFHQ 原档](https://drive.google.com/uc?id=1ulIQHKJXFyiM6rPpy_cFOHsL1etDjITt) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| [FFHQ_00143.png](FFHQ/FFHQ_00143.png) | Desie Roberts | [Flickr 原图](https://www.flickr.com/photos/95471191@N03/38167497581/) · [FFHQ 原档](https://drive.google.com/uc?id=1Q2pT0MrAOYgJpwsnSqMr87FcNWum-bIT) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [FFHQ_00395.png](FFHQ/FFHQ_00395.png) | Maryland GovPics | [Flickr 原图](https://www.flickr.com/photos/mdgovpics/41490964630/) · [FFHQ 原档](https://drive.google.com/uc?id=1VVtQhZJSS4vEmoYIw9rmd7HsCiR8DzzW) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [FFHQ_00432.png](FFHQ/FFHQ_00432.png) | VcStyle | [Flickr 原图](https://www.flickr.com/photos/12567328@N00/32701170786/) · [FFHQ 原档](https://drive.google.com/uc?id=1eWKW5d2tFWMEZyh9tJZChfXaz-7dbU6x) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [FFHQ_00581.png](FFHQ/FFHQ_00581.png) | UGA CAES/Extension | [Flickr 原图](https://www.flickr.com/photos/ugacommunications/6005292813/) · [FFHQ 原档](https://drive.google.com/uc?id=1DXp39W_FBtEmg3KNfSGVg8ZtgXcuCelo) | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) |
| [FFHQ_00759.png](FFHQ/FFHQ_00759.png) | charlene mcbride | [Flickr 原图](https://www.flickr.com/photos/ursonate/35953476055/) · [FFHQ 原档](https://drive.google.com/uc?id=1vLvW8ZkVQ0o8VSvenyKtb7DxPwV2XEJz) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [FFHQ_00768.png](FFHQ/FFHQ_00768.png) | osseous | [Flickr 原图](https://www.flickr.com/photos/osseous/39893287132/) · [FFHQ 原档](https://drive.google.com/uc?id=1xygOl-TUvv4zOzN0iUYMkY1LELdlluEQ) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| [FFHQ_00871.png](FFHQ/FFHQ_00871.png) | Alan Turkus | [Flickr 原图](https://www.flickr.com/photos/aturkus/2379370135/) · [FFHQ 原档](https://drive.google.com/uc?id=1MI3NDahbnn0QpRVY_l8BQ3qGs2iYkEWV) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

## POLAR · 3 组 · 750 × 750 PNG

每组包含同一人物、同一表情编号 `01`、同一机位 `C13` 的 1 张输入和 2 张单灯实拍参考。先将公开预览中的横置 JPG 顺时针旋转 90°，再对同组的三张图使用同一裁框。坐标是旋转后的 `(x, y, 宽, 高)`，原点在左上角。保留了实拍曝光和背景中可见的少量灯具亮点。

数据出处见 [Chen 等（2026）项目页](https://rex0191.github.io/POLAR/)、[作者发布的预览数据与许可](https://huggingface.co/datasets/Rex0191/POLAR) 和 [官方灯光编号表](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/light/light_157.txt)。

| 本地文件 | 用途与光照 | 下载包内路径 | 裁框 | 数据源 |
| --- | --- | --- | --- | --- |
| [POLAR_030_C13_even-light.png](POLAR/inputs/POLAR_030_C13_even-light.png) | 输入 · 较均匀照明 | `01/C13/000001.jpg` | `(0, 68, 750, 750)` | [030.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/030.zip) |
| [POLAR_030_C13_light-000083.png](POLAR/references/POLAR_030_C13_light-000083.png) | 画面左侧单灯参考 · 仰角 0°、方位角 −36° | `01/C13/000083.jpg` | `(0, 68, 750, 750)` | [030.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/030.zip) |
| [POLAR_030_C13_light-000088.png](POLAR/references/POLAR_030_C13_light-000088.png) | 画面右侧单灯参考 · 仰角 0°、方位角 +36° | `01/C13/000088.jpg` | `(0, 68, 750, 750)` | [030.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/030.zip) |
| [POLAR_031_C13_even-light.png](POLAR/inputs/POLAR_031_C13_even-light.png) | 输入 · 较均匀照明 | `01/C13/000001.jpg` | `(0, 102, 750, 750)` | [031.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/031.zip) |
| [POLAR_031_C13_light-000083.png](POLAR/references/POLAR_031_C13_light-000083.png) | 画面左侧单灯参考 · 仰角 0°、方位角 −36° | `01/C13/000083.jpg` | `(0, 102, 750, 750)` | [031.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/031.zip) |
| [POLAR_031_C13_light-000088.png](POLAR/references/POLAR_031_C13_light-000088.png) | 画面右侧单灯参考 · 仰角 0°、方位角 +36° | `01/C13/000088.jpg` | `(0, 102, 750, 750)` | [031.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/031.zip) |
| [POLAR_033_C13_even-light.png](POLAR/inputs/POLAR_033_C13_even-light.png) | 输入 · 较均匀照明 | `01/C13/000001.jpg` | `(0, 134, 750, 750)` | [033.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/033.zip) |
| [POLAR_033_C13_light-000083.png](POLAR/references/POLAR_033_C13_light-000083.png) | 画面左侧单灯参考 · 仰角 0°、方位角 −36° | `01/C13/000083.jpg` | `(0, 134, 750, 750)` | [033.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/033.zip) |
| [POLAR_033_C13_light-000088.png](POLAR/references/POLAR_033_C13_light-000088.png) | 画面右侧单灯参考 · 仰角 0°、方位角 +36° | `01/C13/000088.jpg` | `(0, 134, 750, 750)` | [033.zip](https://huggingface.co/datasets/Rex0191/POLAR/blob/main/033.zip) |
