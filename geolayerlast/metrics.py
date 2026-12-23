import math
from typing import Dict, Mapping

import torch

MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
    "vitg": {
        "encoder": "vitg",
        "features": 384,
        "out_channels": [1536, 1536, 1536, 1536],
    },
}

ENCODER_DIMS = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}


def extract_model_state(payload: Mapping) -> Dict[str, torch.Tensor]:
    """Extract a model state dict and remove one DDP ``module.`` prefix."""
    state = payload
    for key in ("model", "state_dict"):
        if key in state and isinstance(state[key], Mapping):
            state = state[key]
            break
    if not isinstance(state, Mapping) or not state:
        raise ValueError("checkpoint does not contain a non-empty model state dict")
    result = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        result[key[7:] if key.startswith("module.") else key] = value
    if not result:
        raise ValueError("checkpoint model state contains no tensors")
    return result


STRICT_METRIC_NAMES = (
    "d1",
    "d2",
    "d3",
    "abs_rel",
    "sq_rel",
    "rmse",
    "rmse_log",
    "log10",
    "dav2_silog",
    "silog_eigen100",
    "mae",
    "d105",
    "d110",
)


def strict_depth_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    evaluation_mask: torch.Tensor,
    *,
    min_depth: float = 1e-3,
    max_depth: float = 20.0,
    min_valid_pixels: int = 10,
    prediction_clamp: str = "none",
):
    """One-image metrics with GT-only validity and no ground-truth alignment.

    ``dav2_silog`` is the upstream Depth Anything V2 metric (lambda=0.5,
    no factor 100). ``silog_eigen100`` is 100 times the population standard
    deviation of the log residual. Delta values are fractions, not percentages.
    Empty/tiny regions return None; invalid predictions on valid GT raise.
    The caller must resize predictions, never GT, before invoking this function.
    """
    if (
        prediction.ndim != 2
        or prediction.shape != target.shape
        or target.shape != evaluation_mask.shape
    ):
        raise ValueError("strict metrics require matching single-image H x W tensors")
    if not (
        math.isfinite(min_depth)
        and math.isfinite(max_depth)
        and 0 < min_depth < max_depth
    ):
        raise ValueError("depth limits must be finite with 0 < min_depth < max_depth")
    if min_valid_pixels < 1:
        raise ValueError("min_valid_pixels must be at least 1")
    if prediction_clamp not in ("none", "range"):
        raise ValueError("prediction_clamp must be 'none' or 'range'")
    valid = evaluation_mask.bool() & torch.isfinite(target)
    valid &= (target >= min_depth) & (target <= max_depth)
    selected = prediction[valid]
    if not torch.isfinite(selected).all():
        raise ValueError(
            "non-finite prediction on valid GT; refusing to remove failed pixels"
        )
    if prediction_clamp == "none" and torch.any(selected <= 0):
        raise ValueError(
            "non-positive prediction on valid GT under unclipped metric protocol"
        )
    if selected.numel() < min_valid_pixels:
        return None
    pred = selected.double()
    if prediction_clamp == "range":
        pred = pred.clamp(min_depth, max_depth)
    truth = target[valid].double()
    residual = pred - truth
    log_residual = pred.log() - truth.log()
    ratio = torch.maximum(pred / truth, truth / pred)
    log_variance = log_residual.var(unbiased=False)
    result = {
        "abs_rel": (residual.abs() / truth).mean(),
        "sq_rel": (residual.square() / truth).mean(),
        "rmse": residual.square().mean().sqrt(),
        "rmse_log": log_residual.square().mean().sqrt(),
        "log10": (pred.log10() - truth.log10()).abs().mean(),
        "dav2_silog": (log_variance + 0.5 * log_residual.mean().square()).sqrt(),
        "silog_eigen100": 100.0 * log_variance.sqrt(),
        "mae": residual.abs().mean(),
    }
    for key, threshold in (
        ("d1", 1.25),
        ("d2", 1.25**2),
        ("d3", 1.25**3),
        ("d105", 1.05),
        ("d110", 1.10),
    ):
        result[key] = (ratio < threshold).double().mean()
    return {name: float(result[name].item()) for name in STRICT_METRIC_NAMES}


def depth_evaluation_regions(annotation_mask, edit_mask, boundary_radius: int = 3):
    """Return native-grid regions; boundary is a square-kernel two-sided band.

    Morphology uses the image domain only, so an image-edge object does not gain
    an artificial boundary against pixels outside the image.
    """
    import torch.nn.functional as F

    if annotation_mask.ndim != 2 or annotation_mask.shape != edit_mask.shape:
        raise ValueError("region masks must have matching H x W shapes")
    if boundary_radius < 1:
        raise ValueError("boundary_radius must be positive")
    annotation = annotation_mask.bool()
    edit = edit_mask.bool()
    if torch.any(annotation & ~edit):
        raise ValueError("edit mask must include the annotation mask")
    binary = annotation.float()[None, None]
    kernel = 2 * boundary_radius + 1
    dilation = F.max_pool2d(binary, kernel, stride=1, padding=boundary_radius)[
        0, 0
    ].bool()
    erosion = (-F.max_pool2d(-binary, kernel, stride=1, padding=boundary_radius))[
        0, 0
    ].bool()
    return {
        "full": torch.ones_like(annotation),
        "annotation": annotation,
        "edit": edit,
        "outside_annotation": ~annotation,
        "outside_edit": ~edit,
        "boundary": dilation & ~erosion,
        "ring": edit & ~annotation,
    }


class DepthMetricAccumulator:
    """Arithmetic mean of per-image metrics, never pooled-pixel RMSE."""

    def __init__(self):
        self.count = 0
        self.skipped = 0
        self.total = {name: 0.0 for name in STRICT_METRIC_NAMES}

    def update(self, values):
        if values is None:
            self.skipped += 1
            return
        if set(values) != set(STRICT_METRIC_NAMES):
            raise ValueError("metric keys do not match the strict protocol")
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("refusing to aggregate non-finite metrics")
        self.count += 1
        for name, value in values.items():
            self.total[name] += value

    def result(self):
        return {
            "evaluated_images": self.count,
            "skipped_images": self.skipped,
            "metrics": {
                name: value / self.count if self.count else None
                for name, value in self.total.items()
            },
        }
