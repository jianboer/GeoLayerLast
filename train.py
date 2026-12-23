"""DDP training of single-step GeoLayerLast on a frozen fine-tuned DAv2 base."""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from dataset.gl42k import GeoLayerLast42K, audit_split_manifests
from dataset.sampling import MixedSourceBatchSampler
from dataset.syn import SynBackground
from geolayerlast import build_model
from geolayerlast.evaluation import (
    evaluate_model,
    file_sha256,
    restore_native_prediction,
)
from geolayerlast.joint import check_joint_gradients, joint_groups
from geolayerlast.lora import load_lora_state_dict, lora_parameters
from geolayerlast.losses import recovery_losses
from geolayerlast.metrics import DepthMetricAccumulator
from geolayerlast.schedule import ValidationEarlyStopping, stop_timestamp


class TrainingTask(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, stage2_weight):
        output = self.model.forward_train(
            batch["transparent_image"],
            batch.get("clean_image"),
            batch["transparent_mask"],
            batch["image_valid_mask"],
            False,
        )
        total, losses = recovery_losses(output, batch, stage2_weight, False)
        diagnostics = {
            k: output[k].detach().mean()
            for k in [
                "scale_log",
                "geometry_log_variance",
                "transport_mass",
                "transport_entropy",
            ]
        }
        diagnostics["depth_only"] = output["depth"].new_tensor(
            float("clean_image" not in batch)
        )
        return total, losses, diagnostics


def state(model):
    return dict(
        feature_mapper=model.feature_mapper.state_dict(),
        decoder_lora={
            name: p
            for name, p in model.decoder.named_parameters()
            if name.endswith(("lora_A", "lora_B"))
        },
    )


@contextmanager
def ema_weights(model, ema):
    original = {
        key: {k: v.detach().clone() for k, v in values.items()}
        for key, values in state(model).items()
    }
    try:
        model.feature_mapper.load_state_dict(ema["feature_mapper"])
        load_lora_state_dict(model.decoder, ema["decoder_lora"])
        yield
    finally:
        model.feature_mapper.load_state_dict(original["feature_mapper"])
        load_lora_state_dict(model.decoder, original["decoder_lora"])


def to_device(batch, device):
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--warm-start",
        type=Path,
        help="Load GeoLayerLast EMA with fresh optimizer; exclusive with resume",
    )
    p.add_argument(
        "--syn-train-manifest",
        type=Path,
        help="Prepared official train split; never Syn validation",
    )
    p.add_argument("--syn-fraction", type=float, default=1 / 3)
    p.add_argument("--image-size", type=int, default=644)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accumulation", type=int, default=2)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--landmark-side", type=int, default=12)
    p.add_argument("--checkpoint-blocks", type=int, default=0)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--stage2-start", type=int, default=5)
    p.add_argument("--sinkhorn-weight", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-lr", type=float, default=1e-5)
    p.add_argument("--warmup-updates", type=int, default=200)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--quick-val-every", type=int, default=200)
    p.add_argument("--quick-val-samples", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-updates", type=int, default=0)
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Full validation epochs without material improvement;0 disables",
    )
    p.add_argument("--early-stop-min-delta", type=float, default=0.0005)
    p.add_argument(
        "--baseline-val-full",
        action="store_true",
        help="Evaluate and preserve the pre-adaptation full-validation baseline",
    )
    p.add_argument(
        "--stop-at", help="Timezone-aware ISO deadline; reserve15s to save and exit"
    )
    p.add_argument(
        "--lr-schedule-updates",
        type=int,
        default=0,
        help="Cosine horizon independent of safety epoch limit",
    )
    p.add_argument("--probe", action="store_true")
    p.add_argument("--probe-steps", type=int, default=2)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def config_for(opts):
    return dict(
        encoder="vitl",
        max_depth=20.0,
        hidden_size=opts.hidden_size,
        depth=opts.depth,
        heads=opts.heads,
        flow_steps=1,
        solver="direct",
        lora_rank=opts.lora_rank,
        landmark_side=opts.landmark_side,
        gradient_checkpointing=opts.checkpoint_blocks > 0,
        architecture="geometry_recovery_uot_single_step_v3",
        full_frame_flow=True,
    )


def initialize(opts, device):
    model = build_model(config_for(opts), opts.base_checkpoint).to(device)
    if opts.warm_start:
        if opts.resume:
            raise ValueError("warm-start and resume are mutually exclusive")
        saved = torch.load(opts.warm_start, map_location="cpu", weights_only=True)
        if saved["format"] != "geometry_dit_v3":
            raise ValueError("Warm-start requires GeoLayerLast")
        if saved["base_checkpoint_sha256"] != file_sha256(opts.base_checkpoint):
            raise ValueError("Warm-start base mismatch")
        for key, value in config_for(opts).items():
            if (
                key != "gradient_checkpointing"
                and saved["model_config"].get(key) != value
            ):
                raise ValueError("Warm-start configuration mismatch: " + key)
        model.feature_mapper.load_state_dict(
            saved["ema"]["feature_mapper"], strict=True
        )
        load_lora_state_dict(model.decoder, saved["ema"]["decoder_lora"])
        del saved
    model.feature_mapper.checkpoint_block_count = opts.checkpoint_blocks
    groups = joint_groups(model, opts.lr, opts.lora_lr)
    parameters = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    ema = {
        key: {k: v.detach().clone() for k, v in values.items()}
        for key, values in state(model).items()
    }
    return model, parameters, optimizer, ema


def probe(opts):
    device = torch.device(opts.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.manual_seed(opts.seed)
    dataset = (
        SynBackground(opts.syn_train_manifest, opts.image_size)
        if opts.syn_train_manifest
        else GeoLayerLast42K(opts.split_dir / "train.jsonl", image_size=opts.image_size)
    )
    # Include a variety of glass areas; profile actual paired feature/depth
    # training with LoRA and SinkLoss enabled, optimizer state and EMA present.
    positions = np.linspace(0, len(dataset) - 1, opts.batch_size, dtype=int)
    from torch.utils.data._utils.collate import default_collate

    batch = to_device(default_collate([dataset[int(i)] for i in positions]), device)
    batches = [batch]
    if opts.syn_train_manifest:
        paired = GeoLayerLast42K(
            opts.split_dir / "train.jsonl", image_size=opts.image_size
        )
        positions = np.linspace(0, len(paired) - 1, opts.batch_size, dtype=int)
        batches.append(
            to_device(default_collate([paired[int(i)] for i in positions]), device)
        )
    model, parameters, optimizer, ema = initialize(opts, device)
    model.train()
    model.set_adapters_enabled(True)
    task = TrainingTask(model)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    records = []
    for step in range(opts.probe_steps):
        batch = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, losses, diagnostics = task(batch, opts.sinkhorn_weight)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite probe loss")
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        group_gradients = {
            key: float(
                sum(
                    (
                        p.grad.detach().float().square().sum()
                        for p in values
                        if p.grad is not None
                    ),
                    torch.zeros((), device=device),
                ).sqrt()
            )
            for key, values in [
                ("mapper", model.feature_mapper.parameters()),
                ("decoder_lora", lora_parameters(model.decoder)),
            ]
        }
        if any(
            value <= 0 or not math.isfinite(value) for value in group_gradients.values()
        ):
            raise FloatingPointError(
                "Joint training requires finite nonzero mapper and LoRA gradients"
            )
        optimizer.step()
        with torch.no_grad():
            for key, values in state(model).items():
                for name, value in values.items():
                    ema[key][name].mul_(0.99).add_(value, alpha=0.01)
        record = {
            key: float(v.detach())
            for key, v in dict(total=total, **losses, **diagnostics).items()
        }
        record["gradient_norms"] = group_gradients
        record["sample_ids"] = batch["sample_id"]
        records.append(record)
    torch.cuda.synchronize(device)
    free, total_mem = torch.cuda.mem_get_info(device)
    result = dict(
        status="passed",
        batch_size=opts.batch_size,
        steps=opts.probe_steps,
        image_size=opts.image_size,
        seconds=time.perf_counter() - started,
        images_per_second=opts.batch_size
        * opts.probe_steps
        / (time.perf_counter() - started),
        allocated_peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
        reserved_peak_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        free_gib=free / 2**30,
        device_total_gib=total_mem / 2**30,
        mapper_parameters=sum(p.numel() for p in model.feature_mapper.parameters()),
        losses=records,
        grad_norm=float(grad),
        syn_samples=len(dataset) if opts.syn_train_manifest else 0,
        warm_start_sha256=file_sha256(opts.warm_start) if opts.warm_start else None,
        probe_only="Temporary optimizer updates; no trained weights saved and no formal training launched",
    )
    opts.save_dir.mkdir(parents=True, exist_ok=True)
    (opts.save_dir / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def val_subset(dataset, limit):
    if limit <= 0 or limit >= len(dataset):
        return dataset
    result = copy.copy(dataset)
    buckets = defaultdict(list)
    for index, row in enumerate(dataset.samples):
        buckets[
            (row["scene_group"], row.get("cohort", row.get("category", row["source"])))
        ].append(index)
    selected = []
    for turn in range(limit):
        available = [values for _, values in sorted(buckets.items()) if values]
        if not available:
            break
        values = available[turn % len(available)]
        selected.append(values.pop(len(values) // 2))
    result.samples = [dataset.samples[i] for i in sorted(selected)]
    return result


def distributed_evaluate(
    model, dataset, device, root, rank, world, stop_timestamp=None
):
    shard = copy.copy(dataset)
    shard.samples = dataset.samples[rank::world]
    result = evaluate_model(
        model,
        shard,
        device,
        workers=2,
        amp_dtype="bf16",
        output_dir=root / f"rank_{rank:02d}",
        progress=False,
        stop_timestamp=stop_timestamp,
    )
    if world > 1:
        dist.barrier()
    summary = None
    if rank == 0:
        # Merge per-image measurements to retain correct per-region sample
        # counts instead of averaging rank-level averages with missing regions.
        accumulators = {key: DepthMetricAccumulator() for key in result["regions"]}
        samples = 0
        seen = set()
        with (root / "per_sample_metrics.jsonl").open("w") as out:
            for r in range(world):
                for line in (root / f"rank_{r:02d}/per_sample_metrics.jsonl").open():
                    row = json.loads(line)
                    assert row["sample_id"] not in seen
                    seen.add(row["sample_id"])
                    out.write(line)
                    samples += 1
                    for key, values in row["metrics"].items():
                        accumulators[key].update(values)
        if stop_timestamp is None:
            assert samples == len(dataset)
        summary = dict(
            samples=samples,
            expected_samples=len(dataset),
            partial=samples != len(dataset),
            protocol=result["protocol"],
            regions={key: value.result() for key, value in accumulators.items()},
        )
        (root / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    if world > 1:
        values = [summary]
        dist.broadcast_object_list(values, src=0)
        summary = values[0]
    return summary


def visualizations(model, dataset, device, run, writer, update):
    import matplotlib
    from PIL import Image, ImageDraw

    matplotlib.use("Agg")
    from matplotlib import colormaps
    from matplotlib.colors import LogNorm

    selected = []
    seen = set()
    for row in dataset.samples:
        key = (
            row["scene_group"],
            row.get("cohort", row.get("category", row["source"])),
        )
        if key not in seen:
            selected.append(row["sample_id"])
            seen.add(key)
        if len(selected) >= 6:
            break
    indexes = {row["sample_id"]: i for i, row in enumerate(dataset.samples)}
    dest = run / "visualizations/latest"
    dest.mkdir(parents=True, exist_ok=True)
    norm = LogNorm(0.3, 8, clip=True)
    cmap = colormaps["turbo"]
    records = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for sid in selected:
            batch = dataset[indexes[sid]]
            row = dataset.samples[indexes[sid]]
            image = batch["transparent_image"][None].to(device)
            mask = batch["transparent_mask"][None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(
                    image, mask, batch["image_valid_mask"][None].to(device)
                )[0]
            gt = batch["native_depth"]
            pred = restore_native_prediction(
                prediction.float().cpu(), batch["input_content_box"], gt.shape
            )
            rgb = Image.open(row["with_rgb"]).convert("RGB")
            w, h = rgb.size
            canvas = Image.new("RGB", (4 * w, h + 28), "#222222")
            canvas.paste(rgb, (0, 28))
            for col, (label, value) in enumerate(
                [("GT log depth .3-8m", gt), ("GeoLayerLast .3-8m", pred)], 1
            ):
                colors = (
                    cmap(norm(value.clamp_min(0.001).numpy()))[..., :3] * 255
                ).astype(np.uint8)
                colors[~batch["native_valid_mask"].numpy()] = 0
                canvas.paste(Image.fromarray(colors), (col * w, 28))
            error = ((pred - gt).abs() / gt.clamp_min(0.001)).clamp(0, 1).numpy()
            colors = (colormaps["magma"](error)[..., :3] * 255).astype(np.uint8)
            colors[~batch["native_valid_mask"].numpy()] = 0
            canvas.paste(Image.fromarray(colors), (3 * w, 28))
            draw = ImageDraw.Draw(canvas)
            for col, label in enumerate(
                ["Input RGB", "GT .3-8m log", "Prediction .3-8m log", "AbsRel 0-1"]
            ):
                draw.text((col * w + 5, 7), label, fill="white")
            name = hashlib.sha256(sid.encode()).hexdigest()[:16]
            canvas.save(dest / (name + ".jpg"), quality=90)
            writer.add_image(
                "validation/" + name, np.asarray(canvas).transpose(2, 0, 1), update
            )
            records.append(dict(sample_id=sid, file=name + ".jpg", update=update))
    model.train(was_training)
    (dest / "selection.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    opts = options()
    cutoff = stop_timestamp(opts.stop_at)
    if cutoff is not None and cutoff <= time.time():
        raise ValueError("Stop deadline is already past")
    if opts.image_size % 14 or opts.image_size < 14:
        raise ValueError("Input size must be a positive multiple of14")
    if opts.probe:
        return probe(opts)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local}" if world > 1 else opts.device)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.set_num_threads(4)
    random.seed(opts.seed + rank)
    np.random.seed(opts.seed + rank)
    torch.manual_seed(opts.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    opts.split_dir = opts.split_dir.resolve()
    opts.save_dir = opts.save_dir.resolve()
    opts.save_dir.mkdir(parents=True, exist_ok=True)
    if (opts.save_dir / "latest.pth").exists() and not opts.resume:
        raise FileExistsError("Choose a fresh run or --resume")
    manifests = {s: opts.split_dir / (s + ".jsonl") for s in ["train", "val", "test"]}
    audit = (
        audit_split_manifests(manifests, paper=not opts.smoke_updates)
        if rank == 0
        else None
    )
    if world > 1:
        dist.barrier()
    trainset = GeoLayerLast42K(
        manifests["train"], opts.image_size, random_flip=not bool(opts.smoke_updates)
    )
    valset = GeoLayerLast42K(manifests["val"], opts.image_size, return_native=True)
    quick = val_subset(valset, opts.quick_val_samples)
    model, parameters, optimizer, ema = initialize(opts, device)
    task = TrainingTask(model)
    training = (
        DDP(
            task,
            device_ids=[local],
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        if world > 1
        else task
    )
    sampler = DistributedSampler(
        trainset,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=opts.seed,
        drop_last=False,
    )
    synset = None
    if opts.syn_train_manifest:
        synset = SynBackground(
            opts.syn_train_manifest,
            opts.image_size,
            random_flip=not bool(opts.smoke_updates),
        )
        sampler = MixedSourceBatchSampler(
            len(trainset),
            len(synset),
            opts.batch_size,
            opts.syn_fraction,
            rank,
            world,
            opts.seed,
        )
        loader = DataLoader(
            ConcatDataset([trainset, synset]),
            batch_sampler=sampler,
            num_workers=opts.workers,
            pin_memory=True,
            persistent_workers=opts.workers > 0,
        )
    else:
        loader = DataLoader(
            trainset,
            batch_size=opts.batch_size,
            sampler=sampler,
            num_workers=opts.workers,
            pin_memory=True,
            persistent_workers=opts.workers > 0,
            drop_last=False,
        )
    epoch_samples = (
        len(loader) * opts.batch_size if synset is not None else len(sampler)
    )
    updates_epoch = math.ceil(len(loader) / opts.accumulation)
    total_updates = opts.lr_schedule_updates or updates_epoch * opts.epochs

    def factor(step):
        if step < opts.warmup_updates:
            return (step + 1) / max(1, opts.warmup_updates)
        progress = (step - opts.warmup_updates) / max(
            1, total_updates - opts.warmup_updates
        )
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    config = config_for(opts)
    serial = {k: str(v) if isinstance(v, Path) else v for k, v in vars(opts).items()}
    source_paths = sorted(
        str(p.relative_to(Path(__file__).parent))
        for p in Path(__file__).parent.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    metadata = dict(
        args=serial,
        model_config=config,
        base_checkpoint_sha256=file_sha256(opts.base_checkpoint),
        manifest_sha256={s: file_sha256(p) for s, p in manifests.items()},
        split_audit=audit,
        code_sha256={p: file_sha256(Path(__file__).parent / p) for p in source_paths},
        precision="FP32 parameters/optimizer; BF16 autocast; FP32 geometry/UOT/loss reductions; no weight quantization",
        mapper_parameters=sum(p.numel() for p in model.feature_mapper.parameters()),
        effective_batch=opts.batch_size * world * opts.accumulation,
        world_size=world,
        selection=f"EMA full{len(valset)} validation edit AbsRel; test never evaluated during training",
        initialization="Strict DAv2 base checkpoint; new identity-initialized recovery mapper",
        training_mode="joint GeoMapper and decoder LoRA from update 1",
        recovery_mask="SAM3 from source RGB",
        loss_schedule="Single step, clean-teacher spatial alignment, staged local Sinkhorn detail",
    )
    metadata["syn_training"] = (
        dict(
            samples=len(synset),
            manifest_sha256=file_sha256(opts.syn_train_manifest),
            requested_fraction=opts.syn_fraction,
            batches_per_source=sampler.counts,
            target="Last valid depth among1/3/5/7, metric mm/1000; depth-only, no clean feature teacher",
            split="official train only; validation500 excluded",
            revisions=sorted({r["revision"] for r in synset.samples}),
        )
        if synset is not None
        else None
    )
    metadata["warm_start_sha256"] = (
        file_sha256(opts.warm_start) if opts.warm_start else None
    )
    if opts.warm_start:
        metadata["initialization"] = (
            "Existing GeoLayerLast best EMA mapper/decoder LoRA; fresh optimizer and scheduler"
        )
    if opts.warm_start:
        warm_metadata = torch.load(
            opts.warm_start, map_location="cpu", weights_only=True, mmap=True
        )
        metadata["rebase_provenance"] = warm_metadata.get("rebase_provenance")
        del warm_metadata
    if (opts.save_dir / "initialization_split_audit.json").exists():
        metadata["initialization_split_audit"] = json.loads(
            (opts.save_dir / "initialization_split_audit.json").read_text()
        )
    start_epoch = 0
    update = 0
    best = float("inf")
    early_stopper = ValidationEarlyStopping(
        opts.early_stop_patience, opts.early_stop_min_delta
    )
    if opts.resume:
        saved = torch.load(opts.resume, map_location="cpu", weights_only=True)
        for key in [
            "model_config",
            "base_checkpoint_sha256",
            "manifest_sha256",
            "code_sha256",
            "syn_training",
        ]:
            if saved[key] != metadata[key]:
                raise ValueError("Resume mismatch: " + key)
        model.feature_mapper.load_state_dict(saved["feature_mapper"])
        load_lora_state_dict(model.decoder, saved["decoder_lora"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        ema = {
            key: {k: v.to(device) for k, v in values.items()}
            for key, values in saved["ema"].items()
        }
        update = saved["global_update"]
        best = saved["best_abs_rel"]
        start_epoch = saved["epoch"] + int(saved["epoch_complete"])
        if saved.get("early_stopping"):
            early_stopper.load_state_dict(saved["early_stopping"])
        torch.set_rng_state(saved["rng_torch"])
        torch.cuda.set_rng_state(saved["rng_cuda"], device)
    writer = None
    if rank == 0:
        (opts.save_dir / "config.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        for p in source_paths:
            dest = opts.save_dir / "source" / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(__file__).parent / p, dest)
        writer = SummaryWriter(str(opts.save_dir / "tensorboard"))
        writer.add_text("configuration", json.dumps(metadata, indent=2))
        print(
            json.dumps(
                dict(
                    status="model_ready",
                    mapper_parameters=metadata["mapper_parameters"],
                    effective_batch=metadata["effective_batch"],
                    world_size=world,
                    split_counts={s: v["samples"] for s, v in audit.items()},
                )
            ),
            flush=True,
        )

    def save(epoch, complete, name="latest.pth"):
        if rank:
            return
        payload = dict(
            metadata,
            format="geometry_dit_v3",
            **state(model),
            ema=ema,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            global_update=update,
            best_abs_rel=best,
            epoch=epoch,
            epoch_complete=complete,
            inference_image_size=opts.image_size,
            rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state(device),
            early_stopping=early_stopper.state_dict(),
        )
        temporary = opts.save_dir / (name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(opts.save_dir / name)

    def deadline_reached():
        if cutoff is None:
            return False
        flag = torch.tensor(int(time.time() >= cutoff), device=device)
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def save_at_deadline(epoch, complete):
        save(epoch, complete)
        if rank == 0:
            event = dict(
                reason="User requested wall-clock deadline",
                stop_at=opts.stop_at,
                epoch=epoch + 1,
                global_update=update,
                saved_at_unix=time.time(),
                save_reserve_seconds=15,
                best_absrel=best,
            )
            (opts.save_dir / "deadline_stop.json").write_text(
                json.dumps(event, indent=2) + "\n"
            )
            print(json.dumps(dict(status="deadline_stopped", **event)), flush=True)

    if update == 0 and not opts.smoke_updates:
        model.eval()
        model.set_adapters_enabled(True)
        baseline = distributed_evaluate(
            model,
            valset if opts.baseline_val_full else quick,
            device,
            opts.save_dir / "baseline_validation",
            rank,
            world,
            cutoff,
        )
        if opts.baseline_val_full and not baseline["partial"]:
            best = baseline["regions"]["edit"]["metrics"]["abs_rel"]
            if best is None or not math.isfinite(best):
                raise ValueError("No finite full baseline AbsRel")
            early_stopper.observe(best)
            save(-1, True, "initial.pth")
            save(-1, True, "best.pth")
        if rank == 0:
            for key, value in baseline["regions"]["edit"]["metrics"].items():
                if value is not None:
                    writer.add_scalar("quick_val/" + key, value, 0)
            if not baseline["partial"]:
                visualizations(model, quick, device, opts.save_dir, writer, 0)
            writer.flush()
            print(
                json.dumps(
                    dict(
                        status="baseline_validation_ready",
                        samples=baseline["samples"],
                        edit=baseline["regions"]["edit"],
                    )
                ),
                flush=True,
            )
        if world > 1:
            dist.barrier()
    for epoch in range(start_epoch, opts.epochs):
        if deadline_reached():
            save_at_deadline(epoch, False)
            break
        sampler.set_epoch(epoch)
        model.train()
        model.set_adapters_enabled(True)
        stage2 = opts.sinkhorn_weight * min(
            1.0, max(0.0, epoch - opts.stage2_start + 1) / 2
        )
        optimizer.zero_grad(set_to_none=True)
        started = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        status="epoch_started",
                        epoch=epoch + 1,
                        lora_active=True,
                        sinkhorn_weight=stage2,
                    )
                ),
                flush=True,
            )
        group_losses = defaultdict(float)
        group_samples = 0
        group_time = time.perf_counter()
        deadline_stopped = False
        for index, batch in enumerate(loader):
            batch = to_device(batch, device)
            size = batch["transparent_image"].shape[0]
            group_start = index - index % opts.accumulation
            group_expected_samples = min(
                opts.batch_size * opts.accumulation,
                epoch_samples - group_start * opts.batch_size,
            )
            synchronize = (index + 1) % opts.accumulation == 0 or index + 1 == len(
                loader
            )
            sync_context = (
                nullcontext() if synchronize or world == 1 else training.no_sync()
            )
            with sync_context:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    total, losses, diagnostics = training(batch, stage2)
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite total loss")
                (total * (size / group_expected_samples)).backward()
            for key, value in dict(total=total, **losses, **diagnostics).items():
                group_losses[key] += float(value.detach()) * size
            group_samples += size
            if not synchronize:
                continue
            grad = torch.nn.utils.clip_grad_norm_(
                parameters, 1.0, error_if_nonfinite=True
            )
            if update == 0:
                check_joint_gradients(optimizer)
            optimizer.step()
            scheduler.step()
            update += 1
            decay = min(opts.ema_decay, (1 + update) / (10 + update))
            with torch.no_grad():
                for key, values in state(model).items():
                    for name, value in values.items():
                        ema[key][name].mul_(decay).add_(value, alpha=1 - decay)
            keys = sorted(group_losses)
            numbers = torch.tensor(
                [group_losses[k] for k in keys] + [group_samples],
                device=device,
                dtype=torch.float64,
            )
            if world > 1:
                dist.all_reduce(numbers)
            measured = {
                key: float(numbers[i] / numbers[-1]) for i, key in enumerate(keys)
            }
            free, total_memory = torch.cuda.mem_get_info(device)
            record = dict(
                epoch=epoch + 1,
                step=index + 1,
                update=update,
                losses=measured,
                grad_norm=float(grad),
                images_per_second=float(numbers[-1])
                / (time.perf_counter() - group_time),
                batch_size_per_gpu=opts.batch_size,
                effective_batch=metadata["effective_batch"],
                image_size=opts.image_size,
                lr=optimizer.param_groups[0]["lr"],
                lora_active=True,
                sinkhorn_weight=stage2,
                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                free_memory_gib=free / 2**30,
            )
            if rank == 0:
                with (opts.save_dir / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                for key, value in measured.items():
                    writer.add_scalar("train/" + key, value, update)
                for key in [
                    "lr",
                    "grad_norm",
                    "images_per_second",
                    "peak_allocated_gib",
                    "peak_reserved_gib",
                    "free_memory_gib",
                ]:
                    writer.add_scalar("runtime/" + key, record[key], update)
                writer.flush()
                print(json.dumps(record, allow_nan=False), flush=True)
            optimizer.zero_grad(set_to_none=True)
            if deadline_reached():
                save_at_deadline(epoch, False)
                deadline_stopped = True
                break
            if update % opts.save_every == 0 or update == 1:
                save(epoch, False)
            if update == 10 or update % opts.quick_val_every == 0:
                model.eval()
                with ema_weights(model, ema):
                    summary = distributed_evaluate(
                        model,
                        quick,
                        device,
                        opts.save_dir / "quick_validation_latest",
                        rank,
                        world,
                        cutoff,
                    )
                    if rank == 0:
                        for key, value in summary["regions"]["edit"]["metrics"].items():
                            if value is not None:
                                writer.add_scalar("quick_val/" + key, value, update)
                        if not summary["partial"]:
                            visualizations(
                                model, quick, device, opts.save_dir, writer, update
                            )
                        writer.flush()
                    if world > 1:
                        dist.barrier()
                model.train()
                if deadline_reached():
                    save_at_deadline(epoch, False)
                    deadline_stopped = True
                    break
            group_losses = defaultdict(float)
            group_samples = 0
            group_time = time.perf_counter()
            if opts.smoke_updates and update >= opts.smoke_updates:
                break
        if deadline_stopped:
            break
        model.eval()
        evaluation = (
            val_subset(valset, min(8, len(valset))) if opts.smoke_updates else valset
        )
        with ema_weights(model, ema):
            summary = distributed_evaluate(
                model,
                evaluation,
                device,
                opts.save_dir / "validation_latest",
                rank,
                world,
                cutoff,
            )
            if rank == 0 and not summary["partial"]:
                visualizations(model, evaluation, device, opts.save_dir, writer, update)
            if world > 1:
                dist.barrier()
        if deadline_reached():
            save_at_deadline(epoch, True)
            break
        score = summary["regions"]["edit"]["metrics"]["abs_rel"]
        if score is None or not math.isfinite(score):
            raise ValueError("No finite validation edit AbsRel")
        improved = score < best
        best = min(best, score)
        stop_early = early_stopper.observe(score)
        if rank == 0:
            record = dict(
                epoch=epoch + 1,
                global_update=update,
                ema=True,
                seconds=time.time() - started,
                validation=summary,
            )
            with (opts.save_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            for key, value in summary["regions"]["edit"]["metrics"].items():
                if value is not None:
                    writer.add_scalar("validation/" + key, value, update)
            writer.flush()
            print(
                json.dumps(
                    dict(
                        epoch=epoch + 1,
                        update=update,
                        val_edit_absrel_ema=score,
                        best=best,
                    )
                ),
                flush=True,
            )
        save(epoch, True)
        if improved:
            save(epoch, True, "best.pth")
        if stop_early:
            if rank == 0:
                stopped = dict(
                    reason="Full validation AbsRel did not improve by min_delta within patience",
                    epoch=epoch + 1,
                    global_update=update,
                    best_absrel=best,
                    **early_stopper.state_dict(),
                )
                (opts.save_dir / "early_stop.json").write_text(
                    json.dumps(stopped, indent=2) + "\n"
                )
                print(json.dumps(dict(status="early_stopped", **stopped)), flush=True)
            break
        if opts.smoke_updates and update >= opts.smoke_updates:
            break
    if writer:
        writer.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
