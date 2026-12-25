<div align="center">
<h1>GeoLayerLast</h1>

**Geometry-Guided Monocular Layer-Last Depth Estimation**

**Jianbo Li** · **Guoqing Si**<sup>†</sup> · **Yishuai Yang**<sup>†</sup> · **Hongping Gan** · **Yilei Shi**<sup>&#42;</sup>
<br>
School of Software, Northwestern Polytechnical University, Xi’an, China
<br>
<a href="mailto:lijianbooo@mail.nwpu.edu.cn">lijianbooo@mail.nwpu.edu.cn</a>&emsp;&emsp;<a href="mailto:yilei_shi@nwpu.edu.cn">yilei_shi@nwpu.edu.cn</a>
<br>
<sup>†</sup>Equal contribution&emsp;&emsp;<sup>&#42;</sup>Corresponding author

<a href="https://arxiv.org/abs/2612.40445"><img src="https://img.shields.io/badge/arXiv-2612.40445-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a> <a href="https://github.com/jianboer/GeoLayerLast"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub"></a> <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20Models-Coming%20soon-0078D4" alt="Hugging Face Models (coming soon)"> <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face%20Dataset-Coming%20soon-FFB000" alt="Hugging Face Dataset (coming soon)">

English · [简体中文](README.zh-CN.md)

</div>

This repository contains the official implementation of **GeoLayerLast**. Given a single RGB image and a SAM 3 mask, GeoLayerLast recovers features of the surface seen through a transparent object and decodes them into a metric depth map.

<p align="center">
  <img src="assets/framework.svg" alt="GeoLayerLast architecture" width="100%">
</p>

## News

- **2026-12-24**: 📄 Our **GeoLayerLast** paper is now available on [arXiv](https://arxiv.org/abs/2612.40445).
- **2026-12-23**: 🚀 Added [inference](infer.py), [joint training](train.py) and [evaluation](evaluate.py) scripts for **GeoLayerLast**.
- **2026-12-23**: 🔥 Added [SAM 3 mask generation](generation/masks.py) and [LayeredDepth-Syn preprocessing](generation/syn.py).

## TODO List

- [ ] Add Hugging Face download links for the 42K and Syn checkpoints.
- [ ] Add the Hugging Face dataset link and split manifests for GeoLayerLast-42K.

## Pre-trained Models

Place the following checkpoints in `checkpoints/`. The GeoLayerLast loader verifies the SHA-256 of the Depth Anything V2 base used during training.

| Model | Role | Checkpoint |
| :--- | :--- | :--- |
| [SAM 3](https://github.com/facebookresearch/sam3) | Recovery mask prediction | `sam3.pt` |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Metric Hypersim ViT-L/14 backbone | `dav2.pth` |
| GeoLayerLast | EMA weights for GeoMapper and decoder LoRA | `geolayerlast.pth` |

## Usage

### Preparation

Install [SAM 3](https://github.com/facebookresearch/sam3#installation) in a separate CUDA environment for mask generation. Run the following command in the depth estimation environment from the repository root.

```bash
python -m pip install -r requirements.txt
```

### Running inference on an image

First, generate a mask in the SAM 3 environment. Adjust the prompt to match the object in `input.png`. White pixels in `mask.png` mark the recovery region.

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --image input.png --output mask.png
```

Switch to the depth estimation environment and run

```bash
python infer.py --image input.png --mask mask.png \
  --base checkpoints/dav2.pth --checkpoint checkpoints/geolayerlast.pth \
  --output results/depth.npy
```

The output `results/depth.npy` is an H × W `float32` array at the original image resolution. Each value gives the predicted depth in meters.

### Using the model in Python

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

## Training on GeoLayerLast-42K

Place the three manifests in `data/splits/`. Keep all views of each scene in the same split.

| Split | Manifest | Image pairs |
| :--- | :--- | ---: |
| Training | `train.jsonl` | 37,800 |
| Validation | `val.jsonl` | 2,100 |
| Test | `test.jsonl` | 2,100 |

<details>
<summary>Manifest format and Blender rendering</summary>

Each line contains one pair. Paths are relative to the manifest. `without_depth` is a linear uint16 PNG. The `mask` field defines the evaluation region. SAM 3 adds a separate `sam3_mask` field for model input.

```json
{"sample_id":"room01-001","source":"synthetic","scene_group":"room01","with_rgb":"rgb/001.png","without_rgb":"clean/001.png","without_depth":"depth/001.png","mask":"masks/001.png","depth_far_meters":20.0}
```

To render your own pair, replace `room.blend` and `Glass` with your scene file and target mesh name. The final command indexes all processed pairs in the training directory.

```bash
blender -b room.blend --python generation/pair.py -- --target Glass --output-dir data/renders/train/room01/view01
export OPENCV_IO_ENABLE_OPENEXR=1
python -m generation.finalize data/renders/train/room01/view01 --max-depth-m 20 --kernel 21 --iterations 1
python -m generation.finalize data/renders/train --manifest data/splits/train.jsonl
```

</details>

### Generate masks

Run SAM 3 on all three splits. The command writes masks and updated manifests to a new directory, `data/ready/`.

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --threshold 0.5 --radius 0 \
  --manifests data/splits/train.jsonl data/splits/val.jsonl data/splits/test.jsonl \
  --output data/ready
```

### Joint training

Train GeoMapper and rank-16 decoder LoRA jointly from the first update. The encoder and original DPT weights stay frozen. The command below uses 644 × 644 inputs, an effective batch size of 32 on one GPU and 40 epochs.

```bash
python train.py --base-checkpoint checkpoints/dav2.pth \
  --split-dir data/ready --save-dir runs/42k --epochs 40
```

## Fine-tuning on LayeredDepth-Syn

Place the official Parquet shards and their indexes, `train_remote_files.json` and `validation_remote_files.json`, in `data/raw_syn/`. The converter extracts the last valid depth layer at each pixel.

```bash
python -m pip install -r generation/requirements.txt
python -m generation.syn data/raw_syn data/layereddepth
```

Generate masks for training and validation in the SAM 3 environment.

```bash
python -m generation.masks --checkpoint checkpoints/sam3.pt \
  --prompt "transparent object" --manifests data/layereddepth/train.jsonl \
  data/layereddepth/validation.jsonl --output data/syn_ready
```

Switch back to the depth environment. To use your own 42K checkpoint, set `GEOLAYER_CHECKPOINT` to `runs/42k/best.pth` and pass its SHA-256 via `--parent-sha256`.

```bash
export DAV2_CHECKPOINT=checkpoints/dav2.pth
export GEOLAYER_CHECKPOINT=checkpoints/geolayerlast.pth
export GEOLAYER_SYN_DATA=data/syn_ready
python adapt.py --out runs/syn
```

## Evaluation on GeoLayerLast-42K

```bash
python evaluate.py --manifest data/ready/test.jsonl \
  --base-checkpoint checkpoints/dav2.pth --checkpoint runs/42k/best.pth \
  --output-dir runs/eval
```

The evaluator writes aggregate metrics to `metrics.json` and per-image metrics to `per_sample_metrics.jsonl` under `runs/eval/`. It scores native-resolution predictions without fitting scale or shift to ground truth. The paper reports aligned metrics, so the scores are not directly comparable.

## Acknowledgements

We thank the authors of [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [DINOv2](https://github.com/facebookresearch/dinov2) and [SAM 3](https://github.com/facebookresearch/sam3) for sharing their code and models.

## License

GeoLayerLast source code is licensed under the [Apache License 2.0](LICENSE).

See [Third-party notices](THIRD_PARTY_NOTICES) for Depth Anything V2, DINOv2 and SAM 3. Model weights, datasets and rendering assets are subject to their respective licenses.

## Citation

If you use GeoLayerLast in your research, please cite our [paper](https://arxiv.org/abs/2612.40445).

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

## Star History

<a href="https://www.star-history.com/?type=date&repos=jianboer%2FGeoLayerLast">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=jianboer/GeoLayerLast&type=date&legend=top-left" />
 </picture>
</a>
