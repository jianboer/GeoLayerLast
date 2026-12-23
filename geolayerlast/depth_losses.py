"""Paired feature-flow and metric background-depth supervision (FP32 reductions)."""

import torch

FEATURE_LEVEL_WEIGHTS = (0.50, 0.30, 0.15, 0.05)


def masked_image_mean(value, weight):
    """Each nonempty image contributes equally, irrespective of object area."""
    value, weight = value.float(), weight.float().expand_as(value)
    denom = weight.flatten(1).sum(1)
    numerator = torch.where(weight > 0, value, 0).mul(weight).flatten(1).sum(1)
    active = denom > 0
    means = numerator / denom.clamp_min(1e-12)
    return means.sum() / active.sum().clamp_min(1)


def balanced_regions(value, valid, mask, inside_weight=1.0, outside_weight=0.25):
    """Separate means prevent a small mask from disappearing in a full-image sum."""
    inside, outside = valid & mask, valid & ~mask
    return inside_weight * masked_image_mean(
        value, inside
    ) + outside_weight * masked_image_mean(value, outside)


def metric_depth_objectives(
    prediction, target, mask, valid, min_depth=1e-3, max_depth=20.0
):
    """Metric log-depth L1 plus scale-aware SILog, without gradient regularizers."""
    p, t = prediction.float(), target.float()
    if p.shape != t.shape or p.ndim != 3:
        raise ValueError("depth tensors must be equally shaped BHW arrays")
    m = mask[:, 0] > 0.5 if mask.ndim == 4 else mask > 0.5
    valid = valid.bool() & torch.isfinite(t) & (t >= min_depth) & (t <= max_depth)
    if not torch.isfinite(p[valid]).all():
        raise FloatingPointError("non-finite depth prediction at valid GT pixels")
    safe_p = torch.where(valid, p, torch.ones_like(p)).clamp_min(min_depth)
    safe_t = torch.where(valid, t, torch.ones_like(t)).clamp_min(min_depth)
    error = safe_p.log() - safe_t.log()
    absolute = balanced_regions(error.abs(), valid, m)
    silog = safe_p.sum() * 0
    for region, weight in ((valid & m, 1.0), (valid & ~m, 0.25)):
        count = region.flatten(1).sum(1)
        denominator = count.clamp_min(1)
        first = torch.where(region, error, 0).flatten(1).sum(1) / denominator
        second = torch.where(region, error.square(), 0).flatten(1).sum(1) / denominator
        value = (second - 0.85 * first.square()).clamp_min(0)
        value = (value + 1e-6).sqrt() - 1e-3
        silog = silog + weight * torch.where(count > 0, value, 0).sum() / (
            count > 0
        ).sum().clamp_min(1)
    return {"depth": absolute + 0.5 * silog}
