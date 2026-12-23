"""Generate recovery masks offline using only the source RGB and a text prompt."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter


def processor(checkpoint, threshold):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda"
    )
    return Sam3Processor(model, device="cuda", confidence_threshold=threshold)


@torch.inference_mode()
def predict_mask(proc, rgb, prompt, radius):
    state = proc.set_image(rgb)
    masks = proc.set_text_prompt(state=state, prompt=prompt)["masks"]
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or tuple(masks.shape[-2:]) != (rgb.height, rgb.width):
        raise ValueError("Expected SAM3 instance masks at RGB resolution")
    union = (masks > 0.5).any(dim=0).cpu().numpy()
    result = Image.fromarray(union.astype(np.uint8) * 255)
    return result.filter(ImageFilter.MaxFilter(2 * radius + 1)) if radius else result


def annotate(source, out, proc, settings):
    source = source.resolve()
    dest = out / source.name
    folder = out / source.stem
    folder.mkdir(parents=True, exist_ok=False)
    empty = 0
    with (
        source.open(encoding="utf8") as rows,
        dest.with_suffix(".tmp").open("x", encoding="utf8") as stream,
    ):
        for index, line in enumerate(rows):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in (
                "with_rgb",
                "without_rgb",
                "without_depth",
                "mask",
                "original_mask",
                "rgb",
                "background_mm",
                "mask_raw",
                "mask_dilated",
                "depth_valid",
            ):
                if row.get(key):
                    row[key] = str((source.parent / row[key]).resolve())
            with Image.open(row.get("with_rgb") or row["rgb"]) as image:
                mask = predict_mask(
                    proc, image.convert("RGB"), settings["prompt"], settings["radius"]
                )
            target = folder / f"{index:06d}.png"
            mask.save(target)
            empty += int(mask.getbbox() is None)
            row.update(sam3_mask=str(target.resolve()), sam3=settings)
            stream.write(json.dumps(row) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(f"{source.name}: {empty} empty predictions retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--radius", type=int, default=0, help="Square dilation radius in native pixels"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--manifests", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.radius < 0 or not 0 <= args.threshold <= 1 or not args.prompt.strip():
        parser.error("Invalid radius, threshold or prompt")
    proc = processor(args.checkpoint, args.threshold)
    if args.image:
        with Image.open(args.image) as image:
            mask = predict_mask(proc, image.convert("RGB"), args.prompt, args.radius)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.output)
        return
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    settings = dict(
        prompt=args.prompt,
        threshold=args.threshold,
        radius=args.radius,
        checkpoint_sha256=digest.hexdigest(),
    )
    for path in args.manifests:
        annotate(path, args.output, proc, settings)


if __name__ == "__main__":
    main()
