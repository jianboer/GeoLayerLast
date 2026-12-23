"""Single-image inference with the same native-resolution restoration as evaluation."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from dataset.transforms import IMAGENET_MEAN, IMAGENET_STD

from .evaluation import restore_native_prediction

INPUT_SIZE = 644


@torch.inference_mode()
def predict_depth(
    model: torch.nn.Module, image: Image.Image, mask: Image.Image, *, device=None
) -> np.ndarray:
    """Return an H × W float32 depth map in meters from an evaluation-mode model.

    Pass the source image and its native-size SAM 3 mask. Nonzero pixels
    mark the recovery region. The model stays on its current device.
    """
    if image.size != mask.size:
        raise ValueError("RGB image and mask must have the same dimensions")
    if device is None:
        device = next(model.parameters()).device

    width, height = image.size
    scale = INPUT_SIZE / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (INPUT_SIZE - w) // 2, (INPUT_SIZE - h) // 2
    padding = (left, INPUT_SIZE - w - left, top, INPUT_SIZE - h - top)

    rgb = image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    region = mask.convert("L").resize((w, h), Image.Resampling.NEAREST)
    pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
    pixels = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    recovery = torch.from_numpy(np.array(region) > 0).float().unsqueeze(0)
    valid = torch.ones((1, h, w), dtype=torch.bool)

    def batch(tensor):
        return F.pad(tensor, padding).unsqueeze(0).to(device)

    prediction = model(batch(pixels), batch(recovery), batch(valid))
    depth = restore_native_prediction(prediction[0], (top, left, h, w), (height, width))
    return depth.cpu().numpy()
