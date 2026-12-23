import argparse

"""Reproducible full official split conversion, matching accepted six-case previews."""
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def process(split, entry, ROOT, OUT):
    import pyarrow.parquet as pq

    name = split + "-" + Path(entry["path"]).stem
    marker = OUT / "shards" / (name + ".jsonl")

    p = ROOT / entry["path"]
    assert p.stat().st_size == entry["size"], f"Incomplete shard {p}"
    rows = []
    for batch in pq.ParquetFile(p).iter_batches(
        batch_size=8,
        columns=[
            "__key__",
            "image.png",
            "depth_1.png",
            "depth_3.png",
            "depth_5.png",
            "depth_7.png",
        ],
    ):
        for row in batch.to_pylist():
            sid = int(row["__key__"])
            assert (0 <= sid < 14800) if split == "train" else (14800 <= sid < 15300)
            dest = OUT / split / f"{sid:05d}"
            dest.mkdir(parents=True, exist_ok=True)
            data = row["image.png"]["bytes"]
            im = Image.open(io.BytesIO(data))
            w, h = im.size
            digest = hashlib.sha256(data).hexdigest()
            target = dest / "rgb.png"
            if not target.exists():
                cached = (
                    ROOT
                    / ("prepared_train" if split == "train" else "prepared_validation")
                    / str(sid)
                    / "rgb.png"
                )
                if (
                    cached.is_file()
                    and hashlib.sha256(cached.read_bytes()).hexdigest() == digest
                ):
                    os.link(cached, target)
                else:
                    target.write_bytes(data)
            levels = []
            for k in [1, 3, 5, 7]:
                d = np.array(
                    Image.open(io.BytesIO(row[f"depth_{k}.png"]["bytes"])), copy=True
                )
                if d.ndim == 3:
                    d = d[..., 0]
                assert d.shape == (h, w)
                levels.append(np.where((d > 0) & (d <= 80000), d, 0).astype(np.uint16))
            levels = np.stack(levels)
            count = (levels > 0).sum(0)
            old_union = np.any(levels[1:] > 0, axis=0)
            for i in range(1, 4):
                for j in range(i):
                    fill = (levels[i] > 0) & (levels[j] == 0)
                    levels[j][fill] = levels[i][fill]
                    levels[i][fill] = 0
            bad = np.zeros((h, w), bool)
            bg = np.zeros((h, w), np.uint16)
            for i, d in enumerate(levels):
                if i:
                    bad |= (
                        (d > 0)
                        & (levels[i - 1] > 0)
                        & (d.astype(np.int32) + 1 < levels[i - 1].astype(np.int32))
                    )
                bg[d > 0] = d[d > 0]
            raw = (count >= 2).astype(np.uint8) * 255
            radius = max(1, round(10 * w / 640))
            size = 2 * radius + 1
            mask = cv2.dilate(
                raw,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
                iterations=1,
            )
            valid = (bg > 1) & (bg < 20000) & ~bad
            for filename, array in [
                ("background_mm.png", bg),
                ("mask_raw.png", raw),
                ("mask.png", mask),
                ("valid_depth.png", valid.astype(np.uint8) * 255),
            ]:
                tmp = dest / (filename + ".tmp.png")
                Image.fromarray(array).save(tmp, compress_level=1)
                tmp.replace(dest / filename)
            record = {
                "sample_id": str(sid),
                "split": split,
                "revision": "78fd900929879332e60d7190d9bd423b8432669b",
                "rgb": str(target),
                "background_mm": str(dest / "background_mm.png"),
                "mask_raw": str(dest / "mask_raw.png"),
                "mask_dilated": str(dest / "mask.png"),
                "depth_valid": str(dest / "valid_depth.png"),
                "depth_unit": "millimeter",
                "target": "last_valid_depth_1_3_5_7_after_official_compaction",
                "dilation": {
                    "reference_width": 640,
                    "reference_kernel": 21,
                    "shape": "ellipse",
                    "iterations": 1,
                    "native_kernel": size,
                },
                "native_size": [w, h],
                "rgb_sha256": digest,
                "order_anomaly_pixels": int(bad.sum()),
                "old_union_mask_difference_pixels": int(
                    np.count_nonzero(old_union != (raw > 0))
                ),
                "mask_raw_fraction": float(np.mean(raw > 0)),
                "mask_dilated_fraction": float(np.mean(mask > 0)),
                "valid_depth_fraction": float(valid.mean()),
            }
            rows.append(record)
    tmp = marker.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(marker)
    return name, len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare official LayeredDepth-Syn Parquet shards"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "shards").mkdir()
    cv2.setNumThreads(1)
    entries = []
    for split, name in [
        ("train", "train_remote_files.json"),
        ("validation", "validation_remote_files.json"),
    ]:
        entries.extend(
            (split, e) for e in json.loads((ROOT / name).read_text())["files"]
        )
    start = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(process, *item, ROOT, OUT) for item in entries]
        for future in as_completed(futures):
            name, n = future.result()
            completed += 1
            status = {
                "status": "PROCESSING",
                "shards_complete": completed,
                "shards_total": len(entries),
                "last_shard": name,
                "last_shard_samples": n,
                "elapsed_seconds": time.time() - start,
            }
            atomic_json(OUT / "status.json", status)
            print(json.dumps(status), flush=True)
    summary = {}
    for split, expected in [
        ("train", set(range(14800))),
        ("validation", set(range(14800, 15300))),
    ]:
        rows = []
        for p in (OUT / "shards").glob(split + "-*.jsonl"):
            rows.extend(json.loads(x) for x in p.read_text().splitlines())
        assert (
            len(rows) == len(expected)
            and {int(r["sample_id"]) for r in rows} == expected
        )
        rows.sort(key=lambda r: int(r["sample_id"]))
        for r in rows:
            for key in [
                "rgb",
                "background_mm",
                "mask_raw",
                "mask_dilated",
                "depth_valid",
            ]:
                assert Path(r[key]).is_file()
        manifest = OUT / (split + ".jsonl")
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(manifest)
        summary[split] = {
            "samples": len(rows),
            "order_anomaly_pixels": sum(r["order_anomaly_pixels"] for r in rows),
            "old_mask_difference_pixels": sum(
                r["old_union_mask_difference_pixels"] for r in rows
            ),
            "mean_mask_fraction": float(
                np.mean([r["mask_dilated_fraction"] for r in rows])
            ),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
    atomic_json(OUT / "summary.json", summary)
    atomic_json(
        OUT / "status.json",
        {
            "status": "COMPLETE",
            "samples": 15300,
            "elapsed_seconds": time.time() - start,
            "splits": summary,
        },
    )
    print("COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
