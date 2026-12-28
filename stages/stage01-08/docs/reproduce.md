# 复现说明

所有命令都在仓库根目录运行。推理需要一张 16 GB 以上显存的 NVIDIA 显卡，建议在 Linux GPU 服务器上做；只看结果不需要这些，直接打开 `results/*/compare.html` 即可。

## 1. 环境

```bash
python3.10 -m venv venv
source venv/bin/activate
# 先按自己的 CUDA 版本安装 torch / torchvision，见 https://pytorch.org
pip install -r requirements.txt
```

`env.sh` 设置离线运行所需的环境变量（缓存目录指向仓库内的 `cache/`），各阶段的启动脚本会自动 `source` 它。

## 2. 模型

```bash
python -I tools/models.py list                     # 只列清单，不下载
python -I tools/models.py fetch --group inference  # 最终方案所需
python -I tools/models.py check --group inference
# 跑早期基线和全部指标时：
python -I tools/models.py fetch --group all
python -I tools/models.py check --group all
```

权重放在 `weights/`，第三方代码缓存放在 `cache/`，两者都已写进 `.gitignore`，不要提交。RMBG-1.4、buffalo_l 等需要先在 Hugging Face 上接受许可。DSINE 的那一处兼容修改（`pretrained=False`）由下载脚本自动完成。来源与许可见 [../models/README.md](../models/README.md)。

## 3. 数据

数据不在仓库里，请向组长索取后放到 `data/` 下：

```
data/portrait-relighting-test/CFD/      CFD 正面肖像
data/portrait-relighting-test/FFHQ/     FFHQ 人像
data/portrait-relighting-indoor-hdr/    室内 HDR（也可直接用 examples/ 里的 6 张）
data/body_generalization/inputs/        半身照 B01–B10
data/portrait-relighting-test/POLAR/    POLAR 均匀光原片（inputs/）与单灯实拍（references/）
```

## 4. 单张照片重光照（最终方案，第七阶段）

主光来源 `--photo`（普通背景图估光）、`--hdr`（HDR 全景积分）、`--sh`（球谐参数文件）三选一；`--background` 可另给显示背景；`--strength` 取 0–1.5，推荐 1.0；`--dest` 必须是尚不存在的新目录。

```bash
bash src/stage7.sh custom --portrait 你的照片.jpg --photo 背景.png --strength 1 --dest outputs/demo_photo
bash src/stage7.sh custom --portrait 你的照片.jpg --hdr examples/blocky_photo_studio_2k.exr --strength 1 --dest outputs/demo_hdr
bash src/stage7.sh custom --portrait 你的照片.jpg --sh 光照.npz --background 背景.png --strength 1 --dest outputs/demo_sh
```

输出里 `custom_old.png` 是未增强版，`custom_new.png` 是最终结果。

**球谐约定**：二阶实球谐，每个 RGB 通道 9 项（形状 3×9 或 9×3），线性 RGB；项顺序为 1、y、z、x、xy、yz、3z²−1、xz、x²−y²，归一化常数见 `src/lighting_adapter.py` 的 `eval_sh_basis`；右、上、朝镜头为正 x、y、z。NPZ 里用 `radiance_sh`（入射光）或 `irradiance_sh`（已做朗伯卷积）命名，两者都有时优先入射光。

## 5. 各阶段批量复现

| 阶段 | 命令 |
|---|---|
| 1 | `python -I src/run_stage1_lighting.py` |
| 2 | `python -I src/run_stage2_pipeline.py` |
| 3 | `python -I src/run_stage3_experiments.py --mode generate`，再 `--mode evaluate`（多卡可加 `--shard i --num-shards n`） |
| 4 | `python -I src/run_bonus_geometry_relighting.py` |
| 5 | `python -I src/run_body_generalization.py --data data/body_generalization`，再 `python -I src/evaluate_body_generalization.py` |
| 6 | `bash src/stage6_run.sh` 依次加 `prepare`、`segment`、`fit`、`tests`、`generate`、`evaluate`、`report` |
| 7 | `bash src/stage7.sh` 依次加 `base`、`render`、`levels`、`check`、`report` |
| 8 | `bash src/stage8.sh` 依次加 `prepare`、`generate`、`compose`、`extra`、`evaluate`、`audit`、`report` |

后面的阶段依赖前面阶段在 `outputs/` 里的缓存（例如第六阶段要用第一、五阶段的输出），请按顺序运行。需要 GPU 的步骤只在检测到空闲显卡时启动，没有空卡会直接退出。改了代码、权重或参数后，请换新的输出目录，不要和旧缓存混用。

## 6. 评测口径

- 第八阶段的指标定义（`hist_psnr`、`raw_fg_psnr`、`lr_error_ev`、`arc_fixed` 等）见 `results/stage8_polar/protocol.json` 和 `src/stage8_evaluate.py`。POLAR 的 030、031、033 曾用于早期开发，不是盲测；六组共享三个人，不能据此推断总体显著性。
- 第七阶段的 `samples.csv`、`pairs.csv` 只衡量光影可区分程度，不等同于实拍准确度。
- ArcFace 相似度只衡量身份保持，不衡量重光照准确度。
