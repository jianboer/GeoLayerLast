"""Manifest-based paired counterfactual RGB/depth data with native GT evaluation.

Depth is decoded from its declared uint16 linear range.  A missing original
object mask is never silently labelled as an original annotation.  The default
letterbox transform preserves aspect ratio; predictions must be cropped using
``input_content_box`` before resizing to native GT resolution at evaluation.
"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .transforms import IMAGENET_MEAN, IMAGENET_STD

REQUIRED = (
    "sample_id",
    "source",
    "scene_group",
    "with_rgb",
    "without_rgb",
    "without_depth",
    "mask",
    "sam3_mask",
    "depth_far_meters",
)
PATH_KEYS = (
    "with_rgb",
    "without_rgb",
    "without_depth",
    "mask",
    "original_mask",
    "sam3_mask",
)


def read_manifest(manifest):
    """Read a frozen JSONL manifest; relative paths resolve against its folder."""
    path = Path(manifest).resolve()
    rows = []
    seen = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = [key for key in REQUIRED if key not in row]
        if missing:
            raise ValueError(f"{path}:{line_number}: missing fields {missing}")
        if row["sample_id"] in seen:
            raise ValueError(f"Duplicate sample_id in manifest: {row['sample_id']}")
        seen.add(row["sample_id"])
        for key in ("sample_id", "source", "scene_group"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Manifest {key} must be a nonempty string")
        far = float(row["depth_far_meters"])
        if not np.isfinite(far) or far <= 0:
            raise ValueError(f"Invalid depth_far_meters for {row['sample_id']}")
        row["depth_far_meters"] = far
        schema_version = int(row.get("manifest_schema_version", 1))
        if schema_version >= 2:
            expected = {
                "canonical_depth_unit": "meter",
                "canonical_depth_definition": "optical_axis",
                "canonical_depth_dtype": "float32",
                "canonical_decode": "float32(raw_uint16) * depth_far_meters / 65535",
            }
            for key, value in expected.items():
                if row.get(key) != value:
                    raise ValueError(
                        f"Manifest {key} must be {value!r} for schema v2: {row['sample_id']}"
                    )
            if row.get("canonical_invalid_raw_values") != [0, 65535]:
                raise ValueError(
                    f"Manifest canonical invalid values must be [0, 65535]: {row['sample_id']}"
                )
            if row.get("depth_definition") != "optical_axis":
                raise ValueError(
                    "Schema v2 depth_definition must expose the canonical optical-axis tensor"
                )
        for key in PATH_KEYS:
            if key in row and row[key] is not None:
                value = Path(row[key])
                row[key] = str(value if value.is_absolute() else path.parent / value)
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(row[key])
        if not row.get("sam3_mask") or row["sam3_mask"] in (
            row["mask"],
            row.get("original_mask"),
        ):
            raise ValueError("Provide an independent SAM3 mask generated from RGB")
        has_original = bool(row.get("original_mask"))
        kind = row.get(
            "annotation_kind", "original" if has_original else "dilated_edit_mask"
        )
        if kind == "original" and not has_original:
            raise ValueError("annotation_kind=original requires original_mask")
        if kind not in ("original", "dilated_edit_mask", "edit_mask"):
            raise ValueError(f"Unsupported annotation_kind: {kind}")
        row["annotation_kind"] = kind
        # The released TransNormal metadata does not specify axial vs radial.
        row.setdefault(
            "depth_definition",
            "optical_axis"
            if row["source"].startswith("layeredflow")
            else "unspecified_by_source",
        )
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


PAPER_COUNTS = {"train": 37800, "val": 2100, "test": 2100}


def check_paper_split(split, count):
    if count != PAPER_COUNTS[split]:
        raise ValueError(
            f"{split}: expected {PAPER_COUNTS[split]} distinct samples, found {count}"
        )


def audit_split_manifests(manifests, *, paper=True):
    """Fail on duplicate observations or shared scene identity across splits.

    The declared group is checked together with an independently derived group
    for the two known dataset families, preventing formal/diversity source names
    from bypassing the shared LayeredFlow scene restriction.
    """
    owners = {
        key: {}
        for key in (
            "sample_id",
            "scene_group",
            "physical_scene",
            "input_path",
            "input_sha256",
        )
    }
    summary = {}
    for split, path in manifests.items():
        rows = read_manifest(path)
        if paper:
            check_paper_split(split, len(rows))
            if any("category" in row for row in rows):
                from collections import Counter

                counts = Counter(row.get("category") for row in rows)
                if (
                    None in counts
                    or len(counts) != 7
                    or set(counts.values()) != {PAPER_COUNTS[split] // 7}
                ):
                    raise ValueError(
                        f"{split}: expected seven equally sized categories, found {counts}"
                    )
        for row in rows:
            parts = row["sample_id"].split("/")
            physical_scene = row["scene_group"]
            if row["source"].startswith("layeredflow"):
                candidates = [part for part in parts if part.startswith("scene_")]
                if not candidates and row.get("canonical_scene_id") is not None:
                    # New releases use opaque sample hashes; the canonical room
                    # ID remains explicit and independent of the display group.
                    scene_id = row["canonical_scene_id"]
                    if (
                        isinstance(scene_id, bool)
                        or not isinstance(scene_id, int)
                        or scene_id < 0
                    ):
                        raise ValueError(f"Invalid canonical scene: {row['sample_id']}")
                    physical_scene = f"layeredflow/scene_{scene_id:02d}"
                elif len(candidates) == 1:
                    physical_scene = "layeredflow/" + candidates[0]
                else:
                    raise ValueError(
                        f"Cannot establish LayeredFlow scene: {row['sample_id']}"
                    )
            elif row["source"] == "transnormal":
                candidates = [part for part in parts if part.startswith("tranlab_")]
                if len(candidates) != 1:
                    raise ValueError(
                        f"Cannot establish TransNormal scene: {row['sample_id']}"
                    )
                physical_scene = "transnormal/" + candidates[0]
            identities = dict(
                sample_id=row["sample_id"],
                scene_group=row["scene_group"],
                physical_scene=physical_scene,
                input_path=str(Path(row["with_rgb"]).resolve()),
            )
            sha = row.get("audit", {}).get("with_rgb_sha256")
            if sha:
                identities["input_sha256"] = sha
            for key, identity in identities.items():
                previous = owners[key].setdefault(identity, split)
                if previous != split:
                    raise ValueError(
                        f"Split leakage: {key}={identity!r} appears in {previous} and {split}"
                    )
        raw = Path(path).read_bytes()
        summary[split] = dict(
            samples=len(rows),
            scenes=len({r["scene_group"] for r in rows}),
            manifest_sha256=hashlib.sha256(raw).hexdigest(),
        )
    return summary


class GeoLayerLast42K(Dataset):
    def __init__(
        self,
        manifest,
        image_size=518,
        random_flip=False,
        return_native=False,
        resize_mode="letterbox",
        return_clean_rgb=True,
    ):
        self.manifest = Path(manifest).resolve()
        self.samples = read_manifest(self.manifest)
        self.image_size = int(image_size)
        if self.image_size <= 0 or self.image_size % 14:
            raise ValueError("image_size must be positive and divisible by 14")
        if resize_mode not in ("letterbox", "square"):
            raise ValueError("resize_mode must be letterbox or square")
        self.resize_mode = resize_mode
        self.random_flip = bool(random_flip)
        self.return_native = bool(return_native)
        self.return_clean_rgb = bool(return_clean_rgb)
        if self.return_native and self.random_flip:
            raise ValueError("Native evaluation requires random_flip=False")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _mask(path):
        with Image.open(path) as im:
            return torch.from_numpy(np.array(im.convert("L"), copy=True) >= 128)

    def __getitem__(self, index):
        row = self.samples[index]
        with Image.open(row["without_depth"]) as im:
            if im.mode not in ("I", "I;16", "I;16L", "I;16B"):
                raise TypeError(
                    f"Expected uint16 numeric depth PNG: {row['without_depth']}"
                )
            raw = np.array(im, copy=True)
        if (
            raw.ndim != 2
            or not np.issubdtype(raw.dtype, np.integer)
            or raw.min() < 0
            or raw.max() > 65535
        ):
            raise ValueError(f"Invalid depth PNG: {row['without_depth']}")
        native_valid = torch.from_numpy((raw > 0) & (raw < 65535))
        native_depth = torch.from_numpy(
            raw.astype(np.float32) * (row["depth_far_meters"] / 65535.0)
        )
        native_depth = native_depth.masked_fill(~native_valid, 0)
        recovery = self._mask(row["sam3_mask"])
        if recovery.shape != native_depth.shape:
            raise ValueError("SAM3 mask/depth shape mismatch")
        native_edit = self._mask(row["mask"])
        native_annotation = (
            self._mask(row["original_mask"])
            if row.get("original_mask")
            else native_edit.clone()
        )
        h, w = native_depth.shape
        if native_edit.shape != (h, w) or native_annotation.shape != (h, w):
            raise ValueError(f"Native mask/depth shape mismatch: {row['sample_id']}")
        if torch.any(native_annotation & ~native_edit):
            raise ValueError(
                f"Edit mask must contain annotation mask: {row['sample_id']}"
            )
        if self.resize_mode == "letterbox":
            ratio = self.image_size / max(h, w)
            th, tw = max(1, round(h * ratio)), max(1, round(w * ratio))
        else:
            th = tw = self.image_size
        top, left = (self.image_size - th) // 2, (self.image_size - tw) // 2
        padding = (left, self.image_size - tw - left, top, self.image_size - th - top)

        def rgb(key):
            with Image.open(row[key]) as im:
                if im.size != (w, h):
                    raise ValueError(
                        f"Native RGB/depth shape mismatch: {row['sample_id']}"
                    )
                array = np.array(
                    im.convert("RGB").resize((tw, th), Image.Resampling.BICUBIC),
                    copy=True,
                )
            tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255
            return F.pad((tensor - IMAGENET_MEAN) / IMAGENET_STD, padding)

        def resize_mask(value):
            value = F.interpolate(
                value[None, None].float(), size=(th, tw), mode="nearest"
            )[0]
            return F.pad(value, padding)

        weight = F.interpolate(
            native_valid[None, None].float(),
            size=(th, tw),
            mode="bilinear",
            align_corners=False,
        )
        depth = F.interpolate(
            native_depth[None, None],
            size=(th, tw),
            mode="bilinear",
            align_corners=False,
        )
        depth = depth / weight.clamp_min(1e-6)
        valid = F.interpolate(
            native_valid[None, None].float(), size=(th, tw), mode="nearest"
        ).bool()
        valid &= weight > 1e-6
        output = dict(
            transparent_image=rgb("with_rgb"),
            transparent_mask=resize_mask(recovery),
            original_transparent_mask=resize_mask(native_annotation),
            clean_depth=F.pad(depth[0, 0].masked_fill(~valid[0, 0], 0), padding),
            valid_mask=F.pad(valid[0, 0], padding),
            sample_id=row["sample_id"],
            source=row["source"],
            scene_group=row["scene_group"],
            annotation_kind=row["annotation_kind"],
            depth_definition=row["depth_definition"],
            source_depth_definition=row.get(
                "source_depth_definition", row["depth_definition"]
            ),
            image_valid_mask=F.pad(torch.ones((1, th, tw), dtype=torch.bool), padding),
            input_content_box=torch.tensor([top, left, th, tw], dtype=torch.int64),
            native_size=torch.tensor([h, w], dtype=torch.int64),
        )
        if self.return_clean_rgb:
            output["clean_image"] = rgb("without_rgb")
        if self.random_flip and random.random() < 0.5:
            for key in (
                "transparent_image",
                "clean_image",
                "transparent_mask",
                "original_transparent_mask",
                "clean_depth",
                "valid_mask",
                "image_valid_mask",
            ):
                if key in output:
                    output[key] = output[key].flip(-1)
            output["input_content_box"][1] = self.image_size - tw - left
        if self.return_native:
            output.update(
                native_depth=native_depth,
                native_valid_mask=native_valid,
                native_edit_mask=native_edit.unsqueeze(0),
                native_annotation_mask=native_annotation.unsqueeze(0),
            )
        return output
