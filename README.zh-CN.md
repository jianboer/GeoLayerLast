<div align="center">
<h1>GeoLayerLast</h1>

**Geometry-Guided Monocular Layer-Last Depth Estimation**

**Jianbo Li** · **Guoqing Si**<sup>†</sup> · **Yishuai Yang**<sup>†</sup> · **Hongping Gan** · **Yilei Shi**<sup>&#42;</sup>
<br>
西北工业大学软件学院，中国西安
<br>
<a href="mailto:lijianbooo@mail.nwpu.edu.cn">lijianbooo@mail.nwpu.edu.cn</a>&emsp;&emsp;<a href="mailto:yilei_shi@nwpu.edu.cn">yilei_shi@nwpu.edu.cn</a>
<br>
<sup>†</sup>同等贡献&emsp;&emsp;<sup>&#42;</sup>通讯作者

<a href="https://arxiv.org/abs/2612.40445"><img src="https://img.shields.io/badge/arXiv-2612.40445-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a> <a href="https://github.com/jianboer/GeoLayerLast"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub"></a> <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20Models-Coming%20soon-0078D4" alt="Hugging Face Models (coming soon)"> <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20Dataset-Coming%20soon-FFB000" alt="Hugging Face Dataset (coming soon)">

[English](README.md) · 简体中文

</div>

本仓库提供 **GeoLayerLast** 的官方实现。给定单张 RGB 图像和 SAM 3 预测的掩码，GeoLayerLast 先恢复透过透明物体所见表面的特征，再解码得到以米为单位的深度图。

<p align="center">
  <img src="assets/framework.svg" alt="GeoLayerLast 网络架构" width="100%">
</p>

## 项目动态

- **2026-12-24**：📄 **GeoLayerLast** 论文已在 [arXiv](https://arxiv.org/abs/2612.40445) 上线。
- **2026-12-23**：🚀 新增 **GeoLayerLast** [推理](infer.py)、[联合训练](train.py)和[评测](evaluate.py)脚本。
- **2026-12-23**：🔥 新增 [SAM 3 掩码生成](generation/masks.py)和 [LayeredDepth-Syn 数据预处理](generation/syn.py)脚本。

## 待办清单

- [ ] 添加 42K 和 Syn 模型权重的 Hugging Face 下载链接。
- [ ] 添加 GeoLayerLast-42K 的 Hugging Face 数据集链接及训练集、验证集和测试集清单。

## 预训练模型

请将以下权重放入 `checkpoints/`。加载 GeoLayerLast 时，程序会校验 Depth Anything V2 基础权重的 SHA-256 是否与训练时一致。

| 模型 | 用途 | 权重文件 |
| :--- | :--- | :--- |
| [SAM 3](https://github.com/facebookresearch/sam3) | 预测恢复掩码 | `sam3.pt` |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Metric Hypersim ViT-L/14 基础模型 | `dav2.pth` |
| GeoLayerLast | GeoMapper 与解码器 LoRA 的 EMA 权重 | `geolayerlast.pth` |

## 使用方法

### 环境准备

在独立的 CUDA 环境中安装 [SAM 3](https://github.com/facebookresearch/sam3#installation)，用于生成掩码。在深度估计环境中，从仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
```

### 单图推理

首先在 SAM 3 环境中生成掩码。根据 `input.png` 中的目标调整提示词，输出文件 `mask.png` 中的白色像素表示待恢复区域。

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --image input.png --output mask.png
```

切换到深度估计环境，运行推理。

```bash
python infer.py --image input.png --mask mask.png \
  --base checkpoints/dav2.pth --checkpoint checkpoints/geolayerlast.pth \
  --output results/depth.npy
```

输出文件 `results/depth.npy` 是与原图分辨率一致的 H × W `float32` 数组，每个元素表示对应像素的预测深度，单位为米。

### 在 Python 中调用模型

```python
from PIL import Image
from geolayerlast import load_checkpoint, predict_depth

model, _ = load_checkpoint(
    "checkpoints/geolayerlast.pth",
    "checkpoints/dav2.pth",
    device="cuda",
    use_ema=True,
)

with Image.open("input.png") as image, Image.open("mask.png") as mask:
    depth = predict_depth(model, image, mask)  # H × W
```

## 在 GeoLayerLast-42K 上训练

将三份清单放入 `data/splits/`，同一场景的所有视角应划入同一集合。

| 划分 | 清单 | 图像对数 |
| :--- | :--- | ---: |
| 训练集 | `train.jsonl` | 37,800 |
| 验证集 | `val.jsonl` | 2,100 |
| 测试集 | `test.jsonl` | 2,100 |

<details>
<summary>清单格式与 Blender 配对渲染</summary>

每行记录一对样本，路径相对于清单所在目录。`without_depth` 为线性编码的 uint16 深度 PNG。`mask` 划定评测区域，后续由 SAM 3 生成的 `sam3_mask` 用作模型输入。

```json
{"sample_id":"room01-001","source":"synthetic","scene_group":"room01","with_rgb":"rgb/001.png","without_rgb":"clean/001.png","without_depth":"depth/001.png","mask":"masks/001.png","depth_far_meters":20.0}
```

自行渲染时，将 `room.blend` 和 `Glass` 替换为场景文件和目标网格名称。最后一条命令汇总训练目录下所有已处理的样本。

```bash
blender -b room.blend --python generation/pair.py -- --target Glass --output-dir data/renders/train/room01/view01
export OPENCV_IO_ENABLE_OPENEXR=1
python -m generation.finalize data/renders/train/room01/view01 --max-depth-m 20 --kernel 21 --iterations 1
python -m generation.finalize data/renders/train --manifest data/splits/train.jsonl
```

</details>

### 批量生成掩码

在 SAM 3 环境中处理三个划分。脚本将掩码和更新后的清单写入新目录 `data/ready/`。

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --threshold 0.5 --radius 0 \
  --manifests data/splits/train.jsonl data/splits/val.jsonl data/splits/test.jsonl \
  --output data/ready
```

### 联合训练

从第一步开始联合训练 GeoMapper 和 rank-16 解码器 LoRA，冻结编码器与 DPT 原始权重。以下命令使用 644 × 644 输入，单卡有效批大小为 32，训练 40 轮。

```bash
python train.py --base-checkpoint checkpoints/dav2.pth \
  --split-dir data/ready --save-dir runs/42k --epochs 40
```

## 在 LayeredDepth-Syn 上微调

将官方 Parquet 分片及索引 `train_remote_files.json` 和 `validation_remote_files.json` 放入 `data/raw_syn/`。转换脚本逐像素提取最后一层有效深度。

```bash
python -m pip install -r generation/requirements.txt
python -m generation.syn data/raw_syn data/layereddepth
```

在 SAM 3 环境中生成训练集和验证集掩码。

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --manifests data/layereddepth/train.jsonl \
  data/layereddepth/validation.jsonl --output data/syn_ready
```

切回深度估计环境。若使用自行训练的 42K 检查点，将 `GEOLAYER_CHECKPOINT` 设为 `runs/42k/best.pth`，并通过 `--parent-sha256` 传入该文件的 SHA-256。

```bash
export DAV2_CHECKPOINT=checkpoints/dav2.pth
export GEOLAYER_CHECKPOINT=checkpoints/geolayerlast.pth
export GEOLAYER_SYN_DATA=data/syn_ready
python adapt.py --out runs/syn
```

## 在 GeoLayerLast-42K 上评测

```bash
python evaluate.py --manifest data/ready/test.jsonl \
  --base-checkpoint checkpoints/dav2.pth --checkpoint runs/42k/best.pth \
  --output-dir runs/eval
```

评测结果保存在 `runs/eval/` 下，`metrics.json` 汇总各项指标，`per_sample_metrics.jsonl` 记录逐图结果。脚本在原图分辨率下直接评测预测深度，不使用真值拟合尺度或偏移。论文表格采用对齐后的指标，两者不能直接比较。

## 致谢

感谢 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)、[DINOv2](https://github.com/facebookresearch/dinov2) 和 [SAM 3](https://github.com/facebookresearch/sam3) 的作者公开代码与模型。

## 许可证

GeoLayerLast 源代码采用 [Apache 2.0 许可证](LICENSE)。

Depth Anything V2、DINOv2 和 SAM 3 的许可信息见[第三方说明](THIRD_PARTY_NOTICES)。模型权重、数据集和渲染资产分别遵循各自的许可条款。

## 引用

如果你在研究中使用了 GeoLayerLast，请引用我们的[论文](https://arxiv.org/abs/2612.40445)。

```bibtex
@misc{li2026geolayerlast,
  title         = {{GeoLayerLast}: Geometry-Guided Monocular Layer-Last Depth Estimation},
  author        = {Li, Jianbo and Si, Guoqing and Yang, Yishuai and Gan, Hongping and Shi, Yilei},
  year          = {2026},
  eprint        = {2612.40445},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.40445}
}
```

## Star 增长趋势

<a href="https://www.star-history.com/?type=date&repos=jianboer%2FGeoLayerLast">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&legend=top-left" />
 </picture>
</a>
