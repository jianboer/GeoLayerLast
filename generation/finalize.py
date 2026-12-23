"""Convert Blender radial Z to metric optical-axis depth and index paired renders."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def finalize(folder, kernel=21, iterations=1, max_depth_m=20.0):
    folder = Path(folder)
    if (
        kernel < 1
        or kernel % 2 == 0
        or iterations < 0
        or not np.isfinite(max_depth_m)
        or max_depth_m <= 0
    ):
        raise ValueError(
            "Expected an odd positive kernel, nonnegative iterations and positive far plane"
        )
    meta = json.loads((folder / "render_metadata.json").read_text(encoding="utf8"))
    camera = meta["camera"]
    scale = float(
        meta.get("scene_units", {}).get(
            "meters_per_world_unit", meta.get("meters_per_world_unit", 1)
        )
    )
    fx, fy, cx, cy = [float(camera[k]) for k in ("fx", "fy", "cx", "cy")]
    if not np.isfinite([scale, fx, fy, cx, cy]).all() or min(scale, fx, fy) <= 0:
        raise ValueError("Invalid camera calibration")

    radial = cv2.imread(str(folder / "without_depth.exr"), cv2.IMREAD_UNCHANGED)
    if radial is None:
        raise ValueError("Expected a readable without_depth.exr")
    if radial.ndim == 3:
        radial = radial[..., 0]
    h, w = radial.shape
    for name in ("with_rgb.png", "without_rgb.png", "transparent_mask.png"):
        with Image.open(folder / name) as im:
            if im.size != (w, h):
                raise ValueError(f"Resolution mismatch in {name}")
            if name == "transparent_mask.png":
                raw = np.asarray(im.convert("L")) > 127
    y, x = np.ogrid[:h, :w]
    z = (
        radial.astype(np.float64)
        * scale
        / np.sqrt(1 + ((x + 0.5 - cx) / fx) ** 2 + ((y + 0.5 - cy) / fy) ** 2)
    )
    valid = np.isfinite(z) & (z >= 0.001) & (z < max_depth_m)
    encoded = np.zeros((h, w), dtype=np.uint16)
    encoded[valid] = np.clip(np.rint(z[valid] * 65535 / max_depth_m), 1, 65534)
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    mask = cv2.dilate(raw.astype(np.uint8) * 255, element, iterations=iterations)
    Image.fromarray(encoded).save(folder / "axial_depth.png")
    Image.fromarray(mask).save(folder / "edit_mask.png")
    group = meta.get("scene_group") or Path(meta.get("source_blend", "")).stem
    if "scene_id" in meta:
        group = f"scene_{int(meta['scene_id']):02d}"
    if not group:
        raise ValueError("Missing scene identity")
    record = dict(
        source="blender",
        scene_group=group,
        depth_far_meters=max_depth_m,
        depth_definition="optical_axis",
        with_rgb="with_rgb.png",
        without_rgb="without_rgb.png",
        without_depth="axial_depth.png",
        mask="edit_mask.png",
        original_mask="transparent_mask.png",
    )
    (folder / "pair.json").write_text(json.dumps(record, indent=2), encoding="utf8")


def build_manifest(root, output):
    rows = []
    for p in sorted(root.rglob("pair.json")):
        row = json.loads(p.read_text(encoding="utf8"))
        row["sample_id"] = p.parent.relative_to(root).as_posix()
        for key in (
            "with_rgb",
            "without_rgb",
            "without_depth",
            "mask",
            "original_mask",
        ):
            path = (p.parent / row[key]).resolve(strict=True)
            row[key] = Path(os.path.relpath(path, output.parent)).as_posix()
        rows.append(json.dumps(row))
    if not rows:
        raise ValueError("No finalized pairs found")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--manifest", type=Path, help="Index already finalized pairs recursively"
    )
    parser.add_argument("--kernel", type=int, default=21)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--max-depth-m", type=float, default=20.0)
    args = parser.parse_args()
    if args.manifest:
        build_manifest(args.root, args.manifest)
    else:
        finalize(args.root, args.kernel, args.iterations, args.max_depth_m)


if __name__ == "__main__":
    main()
