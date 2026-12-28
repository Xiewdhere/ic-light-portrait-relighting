# IC-Light 单张肖像重光照

数字图像处理课程项目 · DIP26-Q2-v1.0

输入一张肖像和目标光照，改变脸部、头发和衣物的照明。目标光照可以来自普通照片、HDR 环境图或者二阶球谐系数。项目在 IC-Light FC 上结合物理光照底图、多尺度保真融合、几何投射阴影和皮肤高光。

## 运行

使用 Linux、Python 3.10 和 NVIDIA CUDA。准备依赖和授权模型的步骤见 [安装与运行](docs/setup.md)。

```bash
python -B run.py verify
bash run.sh render --portrait /path/to/portrait.png --hdr /path/to/environment.exr --out outputs/portrait_hdr
```

## 版本和实验

| 位置 | 内容 |
| --- | --- |
| [src](src/) | 冻结的 IC-Light 运行代码 |
| [Stage 1–8](stages/stage01-08/) | 光照预览、抠图与法线、基础消融、投影阴影、半身泛化、分区和 POLAR 评估 |
| [Stage 9](stages/stage9_adaptive_v2/) | 自适应曝光和阴影 |
| [Stage 10](stages/stage10_delight/) | 旧光照校正 |
| [Stage 11](stages/stage11_skin/) | 皮肤镜面反射 |
| [交付版本](stages/) | 小组交付和评审版本的源码与技术资料 |
| [汇总指标](results/official_metrics.csv) | POLAR 和 PPM 的汇总数据 |
| [评测口径](docs/protocol.md) | 实验条件和指标定义 |

公开版提供源码、配置、文档和汇总指标。复现时请自备有权使用的肖像、光照素材和模型。历史记录中的图像路径用于描述原实验输出。

上游实现见 [IC-Light](https://github.com/lllyasviel/IC-Light)。早期试验使用的 [Chicago Face Database](https://www.chicagofaces.org/) 由 Ma、Correll 和 Wittenbrink（2015）发布。受限人像、含人像的结果及材料包保存在本地。
