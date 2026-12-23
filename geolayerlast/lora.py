"""Low-rank updates of DPT convolution weights; pretrained tensors stay frozen."""

import math
from typing import Mapping

from torch import nn
from torch.nn import functional as F


class LoRAConv2d(nn.Module):
    """W_eff = W_0 + (alpha / rank) B A after flattening the input kernel.

    A is a spatial convolution, B a 1x1 convolution. This is an exact rank-r
    update of the flattened kernel, not an extra nonlinear decoder block.
    """

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        if base.groups != 1 or base.padding_mode != "zeros":
            raise ValueError("LoRAConv2d supports ungrouped, zero-padded convolutions")
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.enabled = True
        self.lora_A = nn.Parameter(
            base.weight.new_empty(rank, base.in_channels, *base.kernel_size)
        )
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_channels, rank, 1, 1))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        result = self.base(x)
        if not self.enabled:
            return result
        down = F.conv2d(
            x,
            self.lora_A,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
        )
        return result + F.conv2d(down, self.lora_B) * (self.alpha / self.rank)


def inject_decoder_lora(decoder: nn.Module, rank=8, alpha=8.0):
    """Adapt all Conv2d projects/fusion/output layers; leave upsamplers frozen."""
    decoder.requires_grad_(False)
    targets = []

    def visit(module, prefix=""):
        for name, child in list(module.named_children()):
            path = prefix + name
            if isinstance(child, LoRAConv2d):
                raise ValueError("decoder already contains LoRA adapters")
            if isinstance(child, nn.Conv2d):
                setattr(module, name, LoRAConv2d(child, rank, alpha))
                targets.append(path)
            else:
                visit(child, path + ".")

    visit(decoder)
    if not targets:
        raise ValueError("decoder has no Conv2d layers to adapt")
    return targets


def lora_parameters(decoder):
    for module in decoder.modules():
        if isinstance(module, LoRAConv2d):
            yield module.lora_A
            yield module.lora_B


def lora_state_dict(decoder):
    return {
        name: value.detach().cpu()
        for name, value in decoder.state_dict().items()
        if name.endswith(("lora_A", "lora_B"))
    }


def load_lora_state_dict(decoder, state: Mapping):
    expected = set(lora_state_dict(decoder))
    if set(state) != expected:
        raise ValueError(
            "LoRA checkpoint keys differ: missing={}, unexpected={}".format(
                sorted(expected - set(state)), sorted(set(state) - expected)
            )
        )
    decoder.load_state_dict(state, strict=False)
