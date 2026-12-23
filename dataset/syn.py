"""SAM3 conditions the model. Depth-derived masks define scoring regions."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .transforms import IMAGENET_MEAN, IMAGENET_STD


class SynBackground(Dataset):
    def __init__(self, manifest, image_size=644, random_flip=False):
        self.manifest = Path(manifest).resolve()
        self.samples = [
            json.loads(line)
            for line in self.manifest.read_text().splitlines()
            if line.strip()
        ]
        if not self.samples:
            raise ValueError("Empty Syn training manifest")
        if image_size <= 0 or image_size % 14:
            raise ValueError("image_size must be a multiple of14")
        seen = set()
        for row in self.samples:
            sid = int(row["sample_id"])
            if row["split"] != "train" or not 0 <= sid < 14800:
                raise ValueError(
                    "Only official Syn train IDs0..14799 may enter training"
                )
            if sid in seen:
                raise ValueError("Duplicate Syn training ID")
            seen.add(sid)
            for key in ["rgb", "background_mm", "mask_raw", "sam3_mask"]:
                path = Path(row[key])
                row[key] = str(
                    path if path.is_absolute() else self.manifest.parent / path
                )
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(row[key])
            if row["depth_unit"] != "millimeter":
                raise ValueError("Expected millimeter depth PNG")
        self.image_size = image_size

        self.random_flip = random_flip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        with Image.open(row["background_mm"]) as im:
            depth = np.asarray(im).astype(np.float32) / 1000.0
        with Image.open(row["mask_raw"]) as im:
            raw = np.asarray(im) > 0
        # Exclude far surfaces before interpolation. Do not clip them to20m,
        # which would fabricate in-range metric supervision at far-plane edges.
        valid = np.isfinite(depth) & (depth > 0.001) & (depth < 20.0)
        depth = torch.from_numpy(np.where(valid, depth, 0).astype(np.float32))
        valid = torch.from_numpy(valid)
        with Image.open(row["sam3_mask"]) as im:
            edit = np.asarray(im.convert("L")) >= 128
        if edit.shape != depth.shape:
            raise ValueError("SAM3 mask/depth shape mismatch")
        h, w = depth.shape
        ratio = self.image_size / max(h, w)
        th, tw = max(1, round(h * ratio)), max(1, round(w * ratio))
        top, left = (self.image_size - th) // 2, (self.image_size - tw) // 2
        padding = (left, self.image_size - tw - left, top, self.image_size - th - top)
        with Image.open(row["rgb"]) as im:
            if im.size != (w, h):
                raise ValueError("RGB/depth shape mismatch")
            rgb = np.array(
                im.convert("RGB").resize((tw, th), Image.Resampling.BICUBIC), copy=True
            )
        image = (
            torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - IMAGENET_MEAN
        ) / IMAGENET_STD

        def mask(value):
            return F.pad(
                F.interpolate(
                    torch.from_numpy(value.copy())[None, None].float(),
                    (th, tw),
                    mode="nearest",
                )[0],
                padding,
            )

        weight = F.interpolate(
            valid[None, None].float(), (th, tw), mode="bilinear", align_corners=False
        )
        resized = F.interpolate(
            depth[None, None], (th, tw), mode="bilinear", align_corners=False
        ) / weight.clamp_min(1e-6)
        active = F.interpolate(
            valid[None, None].float(), (th, tw), mode="nearest"
        ).bool() & (weight > 1e-6)
        output = dict(
            transparent_image=F.pad(image, padding),
            transparent_mask=mask(edit),
            original_transparent_mask=mask(raw),
            clean_depth=F.pad(resized[0, 0].masked_fill(~active[0, 0], 0), padding),
            valid_mask=F.pad(active[0, 0], padding),
            image_valid_mask=F.pad(torch.ones(1, th, tw, dtype=torch.bool), padding),
            sample_id="layereddepth_syn/train/" + str(row["sample_id"]),
            source="layereddepth_syn",
            input_content_box=torch.tensor([top, left, th, tw]),
            native_size=torch.tensor([h, w]),
        )
        if self.random_flip and random.random() < 0.5:
            for key in [
                "transparent_image",
                "transparent_mask",
                "original_transparent_mask",
                "clean_depth",
                "valid_mask",
                "image_valid_mask",
            ]:
                output[key] = output[key].flip(-1)
            output["input_content_box"][1] = self.image_size - tw - left
        return output


class SynAdaptation(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        self.rows = [
            json.loads(x)
            for x in (Path(root) / (split + ".jsonl")).read_text().splitlines()
        ]
        self.split = split
        self.augment = augment
        expected = set(range(14800)) if split == "train" else set(range(14800, 15300))
        assert {int(r["sample_id"]) for r in self.rows} == expected and len(
            self.rows
        ) == len(expected)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(r["rgb"]) as im:
            rgb = im.convert("RGB")
            w, h = im.size
        with Image.open(r["background_mm"]) as im:
            g = np.array(im, dtype=np.float32) / 1000
        with Image.open(r["depth_valid"]) as im:
            v = np.array(im) > 0
        with Image.open(self.root / r["sam3_mask"]) as im:
            recovery = np.asarray(im.convert("L")) >= 128
        if recovery.shape != (h, w):
            raise ValueError("SAM3 mask/RGB shape mismatch")
        with Image.open(r["mask_dilated"]) as im:
            m = np.array(im) > 0
        with Image.open(r["mask_raw"]) as im:
            raw = np.array(im) > 0
        assert g.shape == v.shape == m.shape == raw.shape == (h, w)
        v &= np.isfinite(g) & (g > 0.001) & (g < 20)
        ratio = 644 / max(w, h)
        tw, th = round(w * ratio), round(h * ratio)
        left, top = (644 - tw) // 2, (644 - th) // 2
        pad = (left, 644 - tw - left, top, 644 - th - top)
        x = (
            torch.from_numpy(
                np.array(rgb.resize((tw, th), Image.Resampling.BICUBIC), copy=True)
            )
            .permute(2, 0, 1)
            .float()
            / 255
        )
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        gt = torch.from_numpy(np.where(v, g, 0))
        valid = torch.from_numpy(v)
        weight = F.interpolate(
            valid[None, None].float(), (th, tw), mode="bilinear", align_corners=False
        )
        target = F.interpolate(
            gt[None, None], (th, tw), mode="bilinear", align_corners=False
        ) / weight.clamp_min(1e-6)
        active = F.interpolate(
            valid[None, None].float(), (th, tw), mode="nearest"
        ).bool() & (weight > 1e-6)
        mask = F.interpolate(
            torch.from_numpy(recovery)[None, None].float(), (th, tw), mode="nearest"
        )[0]
        b = {
            "image": F.pad(x, pad),
            "mask": F.pad(mask, pad),
            "gt": F.pad(target[0, 0].masked_fill(~active[0, 0], 0), pad),
            "valid": F.pad(active[0, 0], pad),
            "image_valid": F.pad(torch.ones(1, th, tw, dtype=torch.bool), pad),
            "box": torch.tensor([top, left, th, tw]),
            "index": i,
        }
        if self.split != "train":
            b.update(
                native_gt=torch.from_numpy(g),
                native_valid=valid,
                native_mask=torch.from_numpy(m),
                native_raw=torch.from_numpy(raw),
            )
        if self.augment and random.random() < 0.5:
            for k in ["image", "mask", "gt", "valid", "image_valid"]:
                b[k] = b[k].flip(-1)
        return b
