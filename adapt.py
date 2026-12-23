"""Joint GeoMapper and decoder LoRA adaptation on LayeredDepth-Syn."""

import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path, PosixPath

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset.syn import SynAdaptation
from geolayerlast import load_checkpoint
from geolayerlast.depth_losses import metric_depth_objectives
from geolayerlast.joint import check_joint_gradients, joint_groups, split_weights
from geolayerlast.lora import load_lora_state_dict
from geolayerlast.losses import local_sinkhorn_log_loss, log_gradient_loss
from geolayerlast.metrics import strict_depth_metrics

ROOT = Path(os.environ.get("GEOLAYER_ROOT", "."))
DATA = Path(os.environ.get("GEOLAYER_SYN_DATA", ROOT / "data" / "layereddepth"))
CHECKPOINT = Path(
    os.environ.get("GEOLAYER_CHECKPOINT", ROOT / "checkpoints" / "geolayerlast.pth")
)
BASE = Path(
    os.environ.get("DAV2_CHECKPOINT", ROOT / "checkpoints" / "depth_anything_v2.pth")
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def sdpa_encoder(model):
    import types

    from depth_anything_v2.dinov2_layers.attention import Attention

    def forward(self, x, attn_bias=None):
        if attn_bias is not None:
            raise ValueError("Unexpected nested attention bias")
        b, n, c = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        z = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0
        )
        return self.proj_drop(self.proj(z.transpose(1, 2).reshape(b, n, c)))

    for module in model.encoder.modules():
        if isinstance(module, Attention):
            module.forward = types.MethodType(forward, module)


def objective(p, b):
    d = metric_depth_objectives(p, b["gt"], b["mask"], b["valid"])["depth"]
    g = log_gradient_loss(p, b["gt"], b["mask"], b["valid"])
    s = local_sinkhorn_log_loss(p, b["gt"], b["valid"], b["mask"])
    return 1.5 * d + 0.3 * g + 0.15 * s, torch.stack(
        [d.detach(), g.detach(), s.detach()]
    )


@torch.no_grad()
def evaluate(model, ds, device, rank, world, out, label, limit=0):
    model.eval()
    ids = list(range(min(len(ds), limit) if limit else len(ds)))[rank::world]
    loader = DataLoader(Subset(ds, ids), batch_size=1, num_workers=0)
    names = ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "mae"]
    regions = ["annotation", "edit", "outside", "full"]
    sums = torch.zeros(4, 8, dtype=torch.float64, device=device)
    records = []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(
                b["image"].to(device), b["mask"].to(device), b["image_valid"].to(device)
            )
        top, left, th, tw = map(int, b["box"][0])
        gt = b["native_gt"][0]
        p = F.interpolate(
            p[:, None].float()[..., top : top + th, left : left + tw],
            gt.shape,
            mode="bilinear",
            align_corners=True,
        )[0, 0].cpu()
        valid = b["native_valid"][0]
        row = {"sample_id": ds.rows[int(b["index"][0])]["sample_id"], "metrics": {}}
        for j, m in enumerate(
            [
                b["native_raw"][0],
                b["native_mask"][0],
                ~b["native_mask"][0],
                torch.ones_like(valid),
            ]
        ):
            result = strict_depth_metrics(p, gt, valid & m)
            if result:
                sums[j, 0] += 1
                sums[j, 1:] += torch.tensor([result[k] for k in names], device=device)
            row["metrics"][regions[j]] = result
        records.append(row)
        if int(b["index"][0]) in [0, 40, 80, 120, 160, 200, 300, 400]:
            import matplotlib

            target = out / "visualizations" / label
            target.mkdir(parents=True, exist_ok=True)
            v = valid.numpy()
            g = gt.numpy()
            lo, hi = np.quantile(g[v], [0.01, 0.99])
            hi = max(hi, lo + 0.01)
            cmap = matplotlib.colormaps["turbo_r"]

            def color(a):
                x = (cmap(np.clip((a - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(
                    "uint8"
                )
                x[~v] = 190
                return Image.fromarray(x)

            row_meta = ds.rows[int(b["index"][0])]
            rgb = Image.open(row_meta["rgb"]).convert("RGB")
            panels = [
                rgb,
                color(g),
                color(p.numpy()),
                Image.fromarray(
                    b["native_mask"][0].numpy().astype("uint8") * 255
                ).convert("RGB"),
            ]
            canvas = Image.new("RGB", (1920, 320), "white")
            draw = ImageDraw.Draw(canvas)
            for j, (im, title) in enumerate(
                zip(panels, ["RGB", "Background GT", "Prediction", "Dilated mask"])
            ):
                draw.text((j * 480 + 5, 5), title, fill="black")
                canvas.paste(im.resize((480, 270)), (j * 480, 25))
            draw.text(
                (8, 300),
                f"{label}, ID {row_meta['sample_id']}, shared depth range {lo:.2f}-{hi:.2f}m, no GT alignment",
                fill="black",
            )
            canvas.save(target / (row_meta["sample_id"] + ".jpg"), quality=95)
    if world > 1:
        dist.all_reduce(sums)
        gather = [None] * world if rank == 0 else None
        dist.gather_object(records, gather, dst=0)
    else:
        gather = [records]
    result = {
        r: {
            "images": int(sums[j, 0]),
            **dict(zip(names, (sums[j, 1:] / sums[j, 0].clamp_min(1)).tolist())),
        }
        for j, r in enumerate(regions)
    }
    if rank == 0:
        write(
            out / (label + ".json"),
            {
                "protocol": "native metric depth, no GT alignment, per-image mean",
                "metrics": result,
            },
        )
        (out / (label + "_per_sample.jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for group in gather for r in group)
        )
    model.train()

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--formal-baseline", action="store_true")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument(
        "--parent-sha256",
        default="08b6f574743ef7f3400ffb9725b6d6935f7d661b1a7c3d66f0f2862bf61a75cc",
        help="Expected SHA256 of the 42K checkpoint",
    )
    a = ap.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    torch.manual_seed(42 + rank)
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out
    if sha(CHECKPOINT) != a.parent_sha256.lower():
        raise ValueError("Parent checkpoint hash mismatch")
    with torch.serialization.safe_globals([PosixPath]):
        model, parent = load_checkpoint(CHECKPOINT, BASE, device="cpu", use_ema=True)
    original_config = parent["model_config"]
    parent_update = parent["global_update"]
    del parent
    model.requires_grad_(False)
    model = model.to(device)
    sdpa_encoder(model)
    model.train()
    groups = joint_groups(model)
    parameters = {
        "feature_mapper." + n: p for n, p in model.feature_mapper.named_parameters()
    }
    parameters.update(
        {
            "decoder_lora." + n: p
            for n, p in model.decoder.named_parameters()
            if p.requires_grad
        }
    )
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, foreach=False, fused=False)
    ema = {n: p.detach().clone() for n, p in parameters.items()}
    reference_weights = {n: p.detach().clone() for n, p in parameters.items()}
    step = 0
    epoch0 = 0
    cursor = 0
    best = float("inf")
    bad = 0
    if a.resume:
        c = torch.load(a.resume, map_location="cpu", weights_only=False)
        if (
            c["adaptation"].get("mapper_frozen", True)
            or c["adaptation"]["batch_per_gpu"] != a.batch
        ):
            raise ValueError(
                "Resume requires a joint adaptation checkpoint with matching batch size"
            )
        model.feature_mapper.load_state_dict(c["feature_mapper"], strict=True)
        load_lora_state_dict(model.decoder, c["decoder_lora"])
        optimizer.load_state_dict(c["optimizer"])
        ema = {
            group + "." + n: v.to(device)
            for group in ("feature_mapper", "decoder_lora")
            for n, v in c["ema"][group].items()
        }
        step = c["global_update"]
        epoch0 = c["epoch"]
        cursor = c["batch_next"]
        best = c["best_abs_rel"]
        bad = c["bad_epochs"]
        del c
    task = (
        DDP(model, device_ids=[local], find_unused_parameters=True)
        if world > 1
        else model
    )
    frozen = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
    train = SynAdaptation(DATA, "train", True)
    val = SynAdaptation(DATA, "validation")
    sampler = DistributedSampler(
        train, num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=False
    )
    loader = DataLoader(
        train,
        batch_size=a.batch,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    cfg = {
        "mapper_frozen": False,
        "encoder_frozen": True,
        "original_decoder_frozen": True,
        "joint_training": True,
        "parent_checkpoint": str(CHECKPOINT),
        "parent_update": parent_update,
        "parent_weights": "EMA",
        "base_checkpoint": str(BASE),
        "batch_per_gpu": a.batch,
        "accumulation": a.accum,
        "effective_batch": a.batch * a.accum * world,
        "image_size": 644,
        "mapper_lr": 1e-4,
        "lora_lr": 1e-5,
        "epochs": a.epochs,
        "early_stop_patience": a.patience,
        "train_samples": 14800,
        "validation_samples": 500,
        "recovery_mask": "SAM3 from source RGB",
        "scoring_mask_dilation": "ellipse21 at width640 = ellipse41 at width1280, one iteration",
        "training_target": "last valid supplied layer, not counterfactual rerender",
        "trainable_parameters": sum(p.numel() for p in parameters.values()),
        "loss": "1.5 existing metric log/SILog + .3 existing gradient + .15 existing local Sinkhorn",
        "source_isolation": "official train/validation kept separate; physical-scene separation not established",
    }
    if rank == 0:
        write(out / "config.json", cfg)
        writer = SummaryWriter(
            str(out / "tensorboard"), purge_step=step + 1 if a.resume else None
        )

    def audit():
        for n, p in model.named_parameters():
            if n in frozen and (
                p.requires_grad or p.grad is not None or p._version != frozen[n]
            ):
                raise RuntimeError("Frozen tensor changed: " + n)
        for p, state in optimizer.state.items():
            for key in ["exp_avg", "exp_avg_sq"]:
                if (
                    state[key].dtype != torch.float32
                    or not torch.isfinite(state[key]).all()
                ):
                    raise RuntimeError("Invalid optimizer state")
        if rank == 0:
            write(
                out / "frozen_audit.json",
                {
                    "step": step,
                    "all_frozen_versions_unchanged": True,
                    "frozen_tensor_count": len(frozen),
                    "joint_training": True,
                },
            )

    def save(name, epoch, next_batch):
        if rank:
            return
        payload = {
            "format": "geometry_dit_v3",
            "model_config": original_config,
            "base_checkpoint_sha256": sha(BASE),
            **split_weights(parameters),
            "ema": split_weights(ema),
            "optimizer": optimizer.state_dict(),
            "global_update": step,
            "epoch": epoch,
            "batch_next": next_batch,
            "best_abs_rel": best,
            "bad_epochs": bad,
            "adaptation": cfg,
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
        }
        tmp = out / (name + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(out / name)

    @contextlib.contextmanager
    def use_ema():
        current = {n: p.detach().clone() for n, p in parameters.items()}
        with torch.no_grad():
            for n, p in parameters.items():
                p.copy_(ema[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in parameters.items():
                    p.copy_(current[n])

    if a.formal_baseline:
        restored = {n: p.detach().clone() for n, p in parameters.items()}
        with torch.no_grad():
            for n, p in parameters.items():
                p.copy_(reference_weights[n])
        baseline = evaluate(
            model, val, device, rank, world, out, "initial_reference", 0
        )
        best = baseline["edit"]["abs_rel"]
        with torch.no_grad():
            for n, p in parameters.items():
                p.copy_(restored[n])
        del restored
    if not a.resume:
        baseline = evaluate(
            model, val, device, rank, world, out, "baseline", 28 if a.smoke else 0
        )
        if not a.smoke:
            best = baseline["edit"]["abs_rel"]
    started = time.time()
    window = torch.zeros(5, device=device, dtype=torch.float64)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(epoch0, a.epochs):
        sampler.set_epoch(epoch)
        # Skip indices before reading image data, so resumed samples are not replayed.
        base_batches = list(loader.batch_sampler)
        start = cursor if epoch == epoch0 else 0
        subset_indices = [i for batch in base_batches[start:] for i in batch]
        subset_loader = DataLoader(
            Subset(train, subset_indices),
            batch_size=a.batch,
            num_workers=0,
            pin_memory=True,
            drop_last=True,
        )
        for i, b in enumerate(subset_loader, start=start):
            b = {
                k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in b.items()
            }
            sync = (i + 1) % a.accum == 0 or i + 1 == len(loader)
            group = min(a.accum, len(loader) - (i // a.accum) * a.accum)
            with task.no_sync() if world > 1 and not sync else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = task(b["image"], b["mask"], b["image_valid"])
                loss, parts = objective(p.float(), b)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                (loss / group).backward()
            window += torch.cat(
                [
                    loss.detach().double()[None],
                    parts.double(),
                    torch.ones(1, device=device, dtype=torch.float64),
                ]
            )
            if not sync:
                continue
            norm = torch.nn.utils.clip_grad_norm_(
                list(parameters.values()), 1.0, error_if_nonfinite=True
            )
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * min(1.0, (step + 1) / 100)
            if step == 0:
                check_joint_gradients(optimizer)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():
                for n, p in parameters.items():
                    ema[n].lerp_(p.detach(), 0.001)
            if world > 1:
                dist.all_reduce(window)
            means = (window[:4] / window[4]).tolist()
            window.zero_()
            if rank == 0:
                record = {
                    "step": step,
                    "epoch": epoch,
                    "loss": means[0],
                    "depth": means[1],
                    "gradient": means[2],
                    "sinkhorn": means[3],
                    "grad_norm": float(norm),
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed": time.time() - started,
                    "peak_memory_GiB": torch.cuda.max_memory_allocated() / 2**30,
                }
                with (out / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                for k in ["loss", "depth", "gradient", "sinkhorn", "grad_norm", "lr"]:
                    writer.add_scalar("train/" + k, record[k], step)
                if step % 10 == 0 or step == 1:
                    print(record, flush=True)
            if step == 1 or step % 100 == 0:
                audit()
                save("latest.pth", epoch, i + 1)
            if a.smoke and step >= a.smoke:
                audit()
                save("smoke.pth", epoch, i + 1)
                after = evaluate(
                    model, val, device, rank, world, out, "after_smoke", 28
                )
                if rank == 0:
                    write(
                        out / "SMOKE_PASSED.json",
                        {
                            "step": step,
                            "frozen_check_passed": True,
                            "validation": after,
                        },
                    )
                    writer.close()
                if world > 1:
                    dist.destroy_process_group()
                return
            if step % 200 == 0:
                with use_ema():
                    metrics = evaluate(
                        model, val, device, rank, world, out, "quick_latest", 64
                    )
                if rank == 0:
                    for region, m in metrics.items():
                        for k in ["d1", "abs_rel", "rmse"]:
                            writer.add_scalar("quick/" + region + "/" + k, m[k], step)
        with use_ema():
            metrics = evaluate(
                model, val, device, rank, world, out, f"epoch_{epoch + 1}", 0
            )
        score = metrics["edit"]["abs_rel"]
        if score < best - 0.0005:
            best = score
            bad = 0
            save("best.pth", epoch + 1, 0)
        else:
            bad += 1
        save("latest.pth", epoch + 1, 0)
        if rank == 0:
            with (out / "epochs.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": step,
                            "metrics": metrics,
                            "best": best,
                            "bad_epochs": bad,
                        }
                    )
                    + "\n"
                )
            print("EPOCH_VALIDATION", epoch + 1, metrics, flush=True)
        if a.patience > 0 and bad >= a.patience:
            break
    if rank == 0:
        writer.close()
        write(
            out / "COMPLETE.json",
            {"step": step, "reason": "epoch limit or validation early stop"},
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
