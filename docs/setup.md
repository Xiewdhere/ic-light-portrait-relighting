# 安装与运行

在 Linux x86-64、Python 3.10 和支持 CUDA 的 NVIDIA 显卡上运行。从仓库根目录执行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -B run.py verify
```

按 [模型依赖和授权](../models/README.md) 准备模型。已取得模型可以放在项目根目录，或将 <code>RELIGHT_ASSETS</code> 指向自备资源目录。只有明确执行 <code>fetch</code> 才会下载资源。

```bash
python -B tools/models.py list
bash run.sh check --full
bash run.sh render --portrait /path/to/portrait.png --photo /path/to/background.png --out outputs/portrait_photo
```

<code>--photo</code>、<code>--hdr</code> 和 <code>--sh</code> 三选一。请使用你有权处理的肖像和光照文件，并指定尚不存在的输出目录。公开版实验表列的是汇总值。历史文档提到的内置图片和逐图结果属于原始实验环境。
