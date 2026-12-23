"""Predict native-resolution layer-last depth from an RGB image and a mask."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from geolayerlast import load_checkpoint, predict_depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--mask",
        type=Path,
        required=True,
        help="RGB-only SAM3 prediction from python -m generation.masks",
    )
    parser.add_argument(
        "--base", type=Path, required=True, help="DAv2 metric Hypersim ViT-L checkpoint"
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="GeoLayerLast checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="output .npy depth map in meters"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    model = load_checkpoint(
        args.checkpoint, args.base, device=args.device, use_ema=True
    )[0]
    with Image.open(args.image) as image, Image.open(args.mask) as mask:
        depth = predict_depth(model, image, mask)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, depth)


if __name__ == "__main__":
    main()
