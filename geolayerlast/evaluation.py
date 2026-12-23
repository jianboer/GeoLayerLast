"""Native-resolution, GT-independent evaluation of counterfactual metric depth."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from geolayerlast.metrics import (
    DepthMetricAccumulator,
    depth_evaluation_regions,
    strict_depth_metrics,
)

PROTOCOL_VERSION = "counterfactual_native_v1"
REGION_NAMES = (
    "full",
    "annotation",
    "edit",
    "outside_annotation",
    "outside_edit",
    "boundary",
    "ring",
)


def restore_native_prediction(prediction, content_box, native_shape):
    """Undo the dataset's letterbox before resizing only the prediction."""
    if prediction.ndim != 2:
        raise ValueError("prediction must be a single H x W image")
    top, left, height, width = [int(value) for value in content_box]
    if min(top, left) < 0 or min(height, width) < 1:
        raise ValueError("invalid input_content_box")
    if top + height > prediction.shape[0] or left + width > prediction.shape[1]:
        raise ValueError("input_content_box extends beyond model prediction")
    content = prediction[top : top + height, left : left + width]
    return F.interpolate(
        content[None, None].float(),
        size=tuple(native_shape),
        mode="bilinear",
        align_corners=True,
    )[0, 0]


def protocol_metadata(
    min_depth, max_depth, boundary_radius, min_valid_pixels, prediction_clamp
):
    return {
        "version": PROTOCOL_VERSION,
        "target": "without-object background metric depth",
        "depth_unit": "meters",
        "aggregation": "arithmetic mean of per-image metrics within each region",
        "primary_region": "annotation, reported separately by source and annotation_kind",
        "gt_resolution": "native, never resized for metrics",
        "prediction_resize": "remove letterbox; bilinear to native GT; align_corners=True",
        "gt_validity": "dataset native validity AND finite GT AND min_depth <= GT <= max_depth",
        "min_depth": min_depth,
        "max_depth": max_depth,
        "min_valid_pixels": min_valid_pixels,
        "prediction_clamp": prediction_clamp,
        "invalid_prediction": "raise on NaN/Inf on valid GT; also nonpositive if unclipped",
        "gt_alignment": "none: no median scaling, least-squares alignment, or shift fitting",
        "crop": "none",
        "test_time_augmentation": "none",
        "boundary_radius_native_pixels": boundary_radius,
        "boundary_definition": "square-kernel dilation(annotation) minus erosion(annotation)",
        "empty_region": "null and excluded from that region's image mean; counts reported",
        "delta_units": "fraction in [0,1]; multiply by 100 only when displaying percentages",
        "delta_thresholds": {
            "d1": 1.25,
            "d2": 1.25**2,
            "d3": 1.25**3,
            "d105": 1.05,
            "d110": 1.10,
        },
        "delta_comparison": "strictly less than threshold",
        "dav2_silog": "sqrt(mean(log_error^2) - 0.5 * mean(log_error)^2)",
        "silog_eigen100": "100 * sqrt(mean(log_error^2) - mean(log_error)^2)",
        "metric_accumulation_dtype": "float64",
        "legacy_entry_point": "evaluate_transparent.py (resized-GT legacy protocol)",
    }


def evaluate_model(
    model,
    dataset,
    device,
    *,
    min_depth=1e-3,
    max_depth=20.0,
    workers=0,
    amp_dtype="fp32",
    boundary_radius=3,
    min_valid_pixels=10,
    prediction_clamp="none",
    output_dir=None,
    save_predictions=False,
    progress=True,
    stop_timestamp=None,
):
    """Shared validation/test evaluation; dataset must have return_native=True.

    Returns a JSON-safe summary and optionally writes per-image records and
    native predictions. Metrics are stratified by source AND annotation_kind.
    Only with-object RGB and its RGB-derived SAM3 mask enter model inference.
    """
    device = torch.device(device)
    if amp_dtype not in ("fp32", "bf16"):
        raise ValueError("amp_dtype must be fp32 or bf16")
    if getattr(dataset, "random_flip", False):
        raise ValueError("evaluation dataset must disable random_flip")
    if save_predictions and output_dir is None:
        raise ValueError("save_predictions requires output_dir")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    directory = Path(output_dir) if output_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    stream_context = (
        (directory / "per_sample_metrics.jsonl").open("w", encoding="utf-8")
        if directory is not None
        else nullcontext(None)
    )
    accumulators = {name: DepthMetricAccumulator() for name in REGION_NAMES}
    groups = {}
    annotation_counts = {}
    depth_definition_counts = {}
    group_metadata = {}
    sample_count = 0
    inference_kwargs = {}
    was_training = model.training
    model.eval()
    try:
        with stream_context as stream, torch.inference_mode():
            for batch in tqdm(
                loader, desc="native-depth evaluation", disable=not progress
            ):
                if stop_timestamp is not None and time.time() >= stop_timestamp:
                    break
                required = (
                    "native_depth",
                    "native_valid_mask",
                    "native_edit_mask",
                    "native_annotation_mask",
                    "input_content_box",
                    "annotation_kind",
                )
                if any(key not in batch for key in required):
                    raise ValueError(
                        "evaluation requires GeoLayerLast42K(return_native=True)"
                    )
                image = batch["transparent_image"].to(device, non_blocking=True)
                edit_mask = batch["transparent_mask"].to(device, non_blocking=True)
                amp = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if device.type == "cuda" and amp_dtype == "bf16"
                    else nullcontext()
                )
                batch_kwargs = dict(inference_kwargs)
                input_valid = batch.get(
                    "input_valid_mask", batch.get("image_valid_mask")
                )
                if input_valid is not None:
                    batch_kwargs["image_valid_mask"] = input_valid.to(
                        device, non_blocking=True
                    )
                with amp:
                    prediction = model(image, edit_mask, **batch_kwargs)
                if prediction.ndim != 3 or prediction.shape[0] != 1:
                    raise ValueError("model must return B x H x W depth")
                target = batch["native_depth"][0].cpu()
                prediction = restore_native_prediction(
                    prediction[0].float().cpu(),
                    batch["input_content_box"][0],
                    target.shape,
                )
                valid = batch["native_valid_mask"][0].bool().cpu()
                valid &= (
                    torch.isfinite(target)
                    & (target >= min_depth)
                    & (target <= max_depth)
                )
                annotation = batch["native_annotation_mask"][0, 0].bool().cpu()
                edit = batch["native_edit_mask"][0, 0].bool().cpu()
                regions = depth_evaluation_regions(annotation, edit, boundary_radius)
                sample_id = batch["sample_id"][0]
                source = batch.get("source", ["unknown"])[0]
                annotation_kind = batch["annotation_kind"][0]
                depth_definition = batch.get("depth_definition", ["unspecified"])[0]
                group_key = "{}/{}/{}".format(source, annotation_kind, depth_definition)
                if group_key not in groups:
                    group_metadata[group_key] = {
                        "source": source,
                        "annotation_kind": annotation_kind,
                        "depth_definition": depth_definition,
                    }
                    groups[group_key] = {
                        name: DepthMetricAccumulator() for name in REGION_NAMES
                    }
                annotation_counts[annotation_kind] = (
                    annotation_counts.get(annotation_kind, 0) + 1
                )
                depth_definition_counts[depth_definition] = (
                    depth_definition_counts.get(depth_definition, 0) + 1
                )
                record = {
                    "sample_id": sample_id,
                    "source": source,
                    "scene_group": batch.get("scene_group", ["unknown"])[0],
                    "annotation_kind": annotation_kind,
                    "depth_definition": depth_definition,
                    "native_shape": list(target.shape),
                    "valid_pixels": {},
                    "metrics": {},
                }
                for name, region in regions.items():
                    selected = valid & region
                    try:
                        values = strict_depth_metrics(
                            prediction,
                            target,
                            selected,
                            min_depth=min_depth,
                            max_depth=max_depth,
                            min_valid_pixels=min_valid_pixels,
                            prediction_clamp=prediction_clamp,
                        )
                    except ValueError as error:
                        raise ValueError(
                            "{} [{}]: {}".format(sample_id, name, error)
                        ) from error
                    record["valid_pixels"][name] = int(selected.sum().item())
                    record["metrics"][name] = values
                    accumulators[name].update(values)
                    groups[group_key][name].update(values)
                sample_count += 1
                if stream is not None:
                    stream.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    stream.flush()
                if save_predictions:
                    # Hashing sample ids avoids path traversal and filename collisions.
                    suffix = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:20]
                    save_dir = directory / "depth_maps"
                    save_dir.mkdir(exist_ok=True)
                    export = (
                        prediction.clamp(min_depth, max_depth)
                        if prediction_clamp == "range"
                        else prediction
                    )
                    np.save(
                        save_dir / (suffix + ".npy"), export.numpy().astype(np.float32)
                    )
    finally:
        model.train(was_training)
    summary = {
        "partial": sample_count != len(dataset),
        "protocol": protocol_metadata(
            min_depth, max_depth, boundary_radius, min_valid_pixels, prediction_clamp
        ),
        "samples": sample_count,
        "annotation_kind_counts": annotation_counts,
        "depth_definition_counts": depth_definition_counts,
        "group_metadata": group_metadata,
        "overall_descriptive_only": len(groups) > 1,
        "regions": {
            name: accumulator.result() for name, accumulator in accumulators.items()
        },
        "groups": {
            group: {name: accumulator.result() for name, accumulator in regions.items()}
            for group, regions in groups.items()
        },
    }
    if directory is not None:
        (directory / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--min-depth", type=float, default=1e-3)
    parser.add_argument("--max-depth", type=float, default=None)
    parser.add_argument("--prediction-clamp", choices=("none", "range"), default="none")
    parser.add_argument("--boundary-radius", type=int, default=3)
    parser.add_argument("--min-valid-pixels", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--amp-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    from dataset.gl42k import GeoLayerLast42K
    from geolayerlast import load_checkpoint

    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; pass --device cpu")
    model, payload = load_checkpoint(
        args.checkpoint, args.base_checkpoint, args.device, use_ema=True
    )
    base_digest = file_sha256(args.base_checkpoint)
    if payload.get("base_checkpoint_sha256") not in (None, base_digest):
        raise ValueError(
            "base checkpoint differs from the frozen weights used during training"
        )
    training_config = payload.get(
        "args", payload.get("training_config", payload.get("train_config", {}))
    )
    image_size = args.input_size or int(
        training_config.get("image_size", training_config.get("input_size", 644))
    )
    max_depth = (
        args.max_depth
        if args.max_depth is not None
        else float(payload["model_config"]["max_depth"])
    )
    resize_mode = training_config.get("resize_mode", "letterbox")
    dataset = GeoLayerLast42K(
        args.manifest,
        image_size=image_size,
        random_flip=False,
        return_native=True,
        resize_mode=resize_mode,
    )
    summary = evaluate_model(
        model,
        dataset,
        args.device,
        min_depth=args.min_depth,
        max_depth=max_depth,
        workers=args.workers,
        amp_dtype=args.amp_dtype,
        boundary_radius=args.boundary_radius,
        min_valid_pixels=args.min_valid_pixels,
        prediction_clamp=args.prediction_clamp,
        output_dir=args.output_dir,
        save_predictions=args.save_predictions,
    )
    summary.update(
        {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "base_checkpoint_sha256": base_digest,
            "manifest": str(Path(args.manifest).resolve()),
            "manifest_sha256": hashlib.sha256(
                Path(args.manifest).read_bytes()
            ).hexdigest(),
            "input_size": image_size,
            "resize_mode": resize_mode,
            "amp_dtype": args.amp_dtype,
        }
    )
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (Path(args.output_dir) / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
