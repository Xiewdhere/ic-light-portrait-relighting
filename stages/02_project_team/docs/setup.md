# 运行与演示指南

## 只看成果，任何普通电脑都可以

在仓库页面选择 **Code → Download ZIP**，完整解压后打开 `index.html`。也可以用 Git 克隆。保留同层的 `examples/` 和 `results/`，不要只复制 HTML 文件。无需安装显卡驱动或模型。网页打不开时可直接查看 [演示主图](../results/figures/01_opening.jpg) 和 [原始数字](../results/official_metrics.csv)。

## 自己做推理

使用自备 Linux x86-64、Python 3.10 和 NVIDIA CUDA 环境。命令均在仓库根目录执行。不要在可共享的代码或文档里写个人绝对路径。没有 GPU 也可用 `python -IB run.py verify` 做纯文件核验。

### 1. 安装依赖

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
bash run.sh verify
```

上例对应 CUDA 12.1 版 PyTorch。请先确认驱动兼容。脚本依次优先使用显式指定的 `RELIGHT_PYTHON`、项目内 `.venv`、`venv`，最后才用 `python3`。不要依赖用户级 Python 包。若缺少 `timm.layers`，先确认虚拟环境内安装了 `requirements.txt` 指定的 timm 1.x。

### 2. 取得模型

先看 [模型、许可及版本](../models/README.md)。下面只有 `fetch` 主动下载，可能需要上游账号、授权及数 GB 空间；已有合规的本地权重可跳过下载。不要交换个人账号或令牌。

```bash
python -IB tools/models.py list
python -IB tools/models.py fetch
python -IB tools/models.py check
bash run.sh check --full
```

默认资源根目录是仓库根目录。另存时先设置环境变量，例如 `export RELIGHT_ASSETS="$HOME/relighting-assets"`，让下载、检查和推理共用同一目录。下面需要同时有 `weights/` 和 `cache/torch/`。所有必需路径与校验值都在 [required.json](../models/required.json)。推理本身不下载模型。正式高光使用人脸关键点检测，加载器会初始化两个 ONNX 文件，不要只准备其中一个。

### 3. 用内置样例验收

```bash
bash run.sh demo --mode sh
bash run.sh demo --mode photo
bash run.sh demo --mode hdr
```

默认新建 `outputs/` 下的时间目录。每次从头推理，完成后比较预期结果与真实输出的最大通道差。相同参考环境中目标为 0；换用不同 GPU、驱动或工具库时，位级差异须记录并检查，不能替换原参考图。若差值非零，命令有意返回非零值，生成图仍保留。`verify` 通过仅说明交付内容与清单一致，不代表模型可运行。

### 4. 使用本人有权处理的肖像

```bash
bash run.sh render --portrait portrait.jpg --photo examples/room.png --out outputs/room
bash run.sh render --portrait portrait.jpg --hdr examples/environment.exr --yaw 0 --out outputs/hdr
bash run.sh render --portrait portrait.jpg --sh examples/direction.npz --sh-key right36_irradiance_sh --out outputs/right
```

- 光照源三选一。`--photo` 从普通图片近似估光；`--hdr` 读取等距柱状全景，可加 `--yaw`（度）；`--sh` 读系数，默认灰底。`--background` 只指定显示背景，不新增第二盏灯。普通背景替换与人物换光是不同操作。
- 头像支持 JPG、PNG、WebP，最多 4000 万像素，长边按比例缩放到 768；缩放后短边至少 200。文件路径中有空格时加引号。外部路径由运行者自己指定。
- SH 采用线性 RGB，3×9 或 9×3。NPY 需传 `--sh-key radiance_sh` 或 `--sh-key irradiance_sh`；NPZ 可指定带前缀的字段。后者已经卷积，不要重复卷积。
- 默认寻找一张满足空闲条件的可见 GPU，也可指定 `--gpu 0` 等物理编号；如果指定卡不空闲，程序会停止。`--out` 必须不存在，已有目录不会被覆盖。
- 输出只保留 `relit.png`、`light.png` 和 `run.json`。示例参考值详见 [demos.json](../examples/demos.json)。评分用无标记 PNG；`light.png` 只是照明示意。

## 常见问题

| 提示或现象 | 排查步骤 |
|---|---|
| `verify` 失败 | 核对仓库版本、文件是否缺失或换行被改变；在干净副本重试。不要忽略校验直接宣布复现。 |
| `check --full` 缺少文件 | 先核对 `RELIGHT_ASSETS` 和文件层级，再核对模型版本与许可。不要把权重文件放进 Git。 |
| `No idle GPU` 或中文空卡提示 | 检查 `nvidia-smi` 和 `CUDA_VISIBLE_DEVICES`。没有空卡时等候或使用离线页面。 |
| 普通背景图下亮侧异常 | 背景无法显示镜头后方的灯，估计的前后方向可能错误。用已知 HDR 或明确的 SH 参数复核。 |
| 其他电脑想复现全部 84 条消融 | 交付包提供单图推理和历史实验数据表，不含整套人像库、所有历史分支和缓存。能检查汇总，不等于能从零重跑全部研究实验。 |

查看 [答辩导读](defense.md) · [实验口径](protocol.md) · [项目首页](../README.md)
