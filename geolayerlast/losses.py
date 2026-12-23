"""Metric anchors, clean-teacher representation alignment and local OT detail.

The local balanced matching objective is inspired by Marigold V2 SinkLoss.
This implementation uses metric log depth, a spatial cost, valid-only windows,
and sampled windows; it is distinct from UOT source attention in the mapper.
"""

import torch
from torch.nn import functional as F

from .depth_losses import (
    FEATURE_LEVEL_WEIGHTS,
    masked_image_mean,
    metric_depth_objectives,
)


def representation_losses(output):
    mapped, target = output["mapped"], output["target"].detach()
    weight = (0.15 + 0.85 * output["coverage"].float()) * output["feature_valid"]
    losses = {k: mapped.float().sum() * 0 for k in ["feature", "relational"]}
    for level_weight, p, t in zip(
        FEATURE_LEVEL_WEIGHTS, mapped.chunk(4, 1), target.chunk(4, 1)
    ):
        p, t = p.float(), t.float()
        rms = t.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(0.1)
        amplitude = F.smooth_l1_loss(p / rms, t / rms, reduction="none").mean(
            1, keepdim=True
        )
        angular = 1 - F.cosine_similarity(p, t, dim=1, eps=1e-6)[:, None]
        losses["feature"] = losses["feature"] + level_weight * masked_image_mean(
            amplitude + 0.15 * angular, weight
        )
        valid = output["feature_valid"].float()
        support = F.adaptive_avg_pool2d(valid, (8, 8))
        a = F.adaptive_avg_pool2d(p * valid, (8, 8)) / support.clamp_min(1e-6)
        b = F.adaptive_avg_pool2d(t * valid, (8, 8)) / support.clamp_min(1e-6)
        a = F.normalize(a.flatten(2), dim=1, eps=1e-6)
        b = F.normalize(b.flatten(2), dim=1, eps=1e-6)
        mask = support.flatten(1) > 0.25
        pair = mask[:, :, None] & mask[:, None, :]
        with torch.autocast(device_type=p.device.type, enabled=False):
            difference = (
                torch.bmm(a.transpose(1, 2), a) - torch.bmm(b.transpose(1, 2), b)
            ).abs()
        losses["relational"] = losses["relational"] + level_weight * masked_image_mean(
            difference, pair
        )
    return losses


def log_gradient_loss(prediction, target, mask, valid):
    valid = valid.bool() & torch.isfinite(target) & (target > 0.001) & (target < 20)
    p = torch.where(valid, prediction.float(), 1.0).clamp_min(0.001).log()
    t = torch.where(valid, target.float(), 1.0).clamp_min(0.001).log()
    weight = 1 + 2 * mask[:, 0].float()
    loss = prediction.float().sum() * 0
    for stride in (1, 2, 4):
        for axis in (-1, -2):
            a, b = [slice(None)] * 3, [slice(None)] * 3
            a[axis] = slice(stride, None)
            b[axis] = slice(None, -stride)
            a, b = tuple(a), tuple(b)
            active = valid[a] & valid[b]
            difference = ((p[a] - p[b]) - (t[a] - t[b])).abs() / stride
            loss = loss + masked_image_mean(difference, active * weight[a]) / 6
    return loss


def geometry_nll(output, target, valid):
    active = valid.bool() & torch.isfinite(target) & (target > 0.001) & (target < 20)
    shape = output["geometry_mean"].shape[-2:]
    weights = F.adaptive_avg_pool2d(active[:, None].float(), shape)[:, 0]
    log_gt = torch.where(active, target.float().clamp_min(0.001).log(), 0)
    mean = F.adaptive_avg_pool2d(log_gt[:, None], shape)[:, 0] / weights.clamp_min(1e-6)
    variance = output["geometry_log_variance"].float()
    nll = 0.5 * (
        torch.exp(-variance) * (output["geometry_mean"].float() - mean).square()
        + variance
    )
    return masked_image_mean(nll, (weights > 0.99) & output["feature_valid"][:, 0])


def local_sinkhorn_log_loss(
    prediction, target, valid, edit_mask, window=5, max_windows=384
):
    """Differentiable balanced5x5 matching; invalid windows are excluded entirely."""
    p = prediction.float().clamp_min(0.001).log() / 2.5
    t = target.float().clamp_min(0.001).log() / 2.5
    active = valid.bool() & torch.isfinite(target) & (target > 0.001) & (target < 20)
    height, width = p.shape[-2:]
    height -= height % window
    width -= width % window

    def windows(x):
        return (
            x[..., :height, :width]
            .unfold(-2, window, window)
            .unfold(-2, window, window)
            .reshape(x.shape[0], -1, window * window)
        )

    a, b = windows(p), windows(t)
    good = windows(active).all(-1)
    edit = windows(edit_mask[:, 0] > 0.5).float().mean(-1)
    yy, xx = torch.meshgrid(
        torch.arange(window, device=p.device),
        torch.arange(window, device=p.device),
        indexing="ij",
    )
    xy = torch.stack((xx, yy), -1).flatten(0, 1).float()
    spatial = (xy[:, None] - xy[None, :]).square().sum(-1) / (window * window)
    results = []
    for index in range(p.shape[0]):
        choices = good[index].nonzero().flatten()
        if not choices.numel():
            continue
        if choices.numel() > max_windows:
            # Sampling varies by update, weighted toward edit windows without
            # defining a separate model or discarding background supervision.
            scores = 0.25 + edit[index, choices]
            choices = choices[torch.multinomial(scores, max_windows, replacement=False)]
        cost = (a[index, choices, :, None] - b[index, choices, None, :]).abs()
        kernel = -(cost + 0.03 * spatial) / 0.08
        for _ in range(5):
            kernel = kernel - torch.logsumexp(kernel, dim=-1, keepdim=True)
            kernel = kernel - torch.logsumexp(kernel, dim=-2, keepdim=True)
        plan = kernel.exp()
        matched = (plan * cost).sum((-1, -2)) / (window * window)
        weight = 0.25 + 0.75 * edit[index, choices]
        results.append((matched * weight).sum() / weight.sum().clamp_min(1e-6))
    return torch.stack(results).mean() if results else prediction.float().sum() * 0


def recovery_losses(output, batch, stage2_weight=0.0, clean_decoder=False):
    has_teacher = "clean_image" in batch
    if has_teacher != ("target" in output):
        raise ValueError("Clean RGB and clean feature target must be present together")
    losses = (
        representation_losses(output)
        if has_teacher
        else {
            key: output["mapped"].float().sum() * 0 for key in ["feature", "relational"]
        }
    )
    losses.update(
        metric_depth_objectives(
            output["depth"],
            batch["clean_depth"],
            batch["transparent_mask"],
            batch["valid_mask"],
        )
    )
    losses["detail"] = log_gradient_loss(
        output["depth"],
        batch["clean_depth"],
        batch["transparent_mask"],
        batch["valid_mask"],
    )
    losses["geometry_nll"] = geometry_nll(
        output, batch["clean_depth"], batch["valid_mask"]
    )
    losses["sinkhorn"] = (
        local_sinkhorn_log_loss(
            output["depth"],
            batch["clean_depth"],
            batch["valid_mask"],
            batch["transparent_mask"],
        )
        if stage2_weight > 0
        else output["depth"].float().sum() * 0
    )
    # Decoder LoRA is supervised by the recovered-branch depth prediction only.
    losses["clean_decoder"] = losses["depth"].detach() * 0
    total = (
        1.5 * losses["depth"]
        + 1.5 * losses["feature"]
        + 0.15 * losses["relational"]
        + 0.3 * losses["detail"]
        + 0.02 * losses["geometry_nll"]
    )
    total = total + stage2_weight * losses["sinkhorn"]
    return total, losses
