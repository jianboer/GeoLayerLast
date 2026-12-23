import math
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

FeatureTuple = Tuple[torch.Tensor, torch.Tensor]


def _timestep_embedding(
    timesteps: torch.Tensor, dim: int, max_period: int = 10000
) -> torch.Tensor:
    """Create sinusoidal timestep embeddings for continuous flow time."""
    if timesteps.ndim != 1:
        raise ValueError("timesteps must have shape [B]")
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat((angles.cos(), angles.sin()), dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_size: int = 256):
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # DiT convention: spread continuous flow time [0, 1] over the usual
        # diffusion-timestep frequency range instead of compressing it near zero.
        embedding = _timestep_embedding(timesteps * 1000.0, self.frequency_size)
        return self.mlp(embedding.to(dtype=self.mlp[0].weight.dtype))


def pack_feature_tokens(
    features: Sequence[FeatureTuple], patch_h: int, patch_w: int
) -> torch.Tensor:
    maps: List[torch.Tensor] = []
    for tokens, _ in features:
        if tokens.shape[1] != patch_h * patch_w:
            raise ValueError("token count does not match patch_h * patch_w")
        maps.append(
            tokens.transpose(1, 2).reshape(
                tokens.shape[0], tokens.shape[2], patch_h, patch_w
            )
        )
    return torch.cat(maps, dim=1)


def unpack_feature_maps(
    feature_maps: torch.Tensor, template: Sequence[FeatureTuple]
) -> List[FeatureTuple]:
    if feature_maps.shape[1] % len(template) != 0:
        raise ValueError(
            "packed channels must be divisible by the number of feature levels"
        )
    chunks = feature_maps.chunk(len(template), dim=1)
    result: List[FeatureTuple] = []
    for feature_map, (_, cls_token) in zip(chunks, template):
        tokens = feature_map.flatten(2).transpose(1, 2)
        result.append((tokens, cls_token))
    return result


def rope_2d(x, xy):
    """Rotate projected Q/K by continuous 2-D patch coordinates."""
    quarter = x.shape[-1] // 4
    frequencies = 10000.0 ** (-torch.arange(quarter, device=x.device).float() / quarter)
    angle = xy.float()[..., None] * frequencies
    angle = angle.reshape(x.shape[0], 1, x.shape[-2], 2 * quarter)
    pairs = x.float().reshape(*x.shape[:-1], 2 * quarter, 2)
    a, b = pairs.unbind(-1)
    rotated = torch.stack(
        (a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1
    )
    return rotated.flatten(-2).to(x.dtype)


class SpatialFFN(nn.Module):
    def __init__(self, dim, ratio=2):
        super().__init__()
        width = dim * ratio
        self.up = nn.Linear(dim, 2 * width)
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.down = nn.Linear(width, dim)

    def forward(self, x, height, width):
        a, gate = self.up(x).chunk(2, -1)
        a = a.transpose(1, 2).reshape(x.shape[0], -1, height, width)
        a = self.local(a).flatten(2).transpose(1, 2)
        return self.down(F.gelu(a) * torch.sigmoid(gate))
