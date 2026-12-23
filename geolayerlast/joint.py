"""Joint optimization and checkpoint layout for GeoMapper and decoder LoRA."""

import torch


def joint_groups(model, mapper_lr=1e-4, lora_lr=1e-5):
    if min(mapper_lr, lora_lr) <= 0:
        raise ValueError("Both joint training rates must be positive")
    model.set_lora_trainable(True)
    model.set_adapters_enabled(True)
    model.feature_mapper.requires_grad_(True)
    mapper = dict(model.feature_mapper.named_parameters())
    adapters = {n: p for n, p in model.decoder.named_parameters() if p.requires_grad}
    if (
        not mapper
        or not adapters
        or not all(n.endswith(("lora_A", "lora_B")) for n in adapters)
    ):
        raise RuntimeError("Expected trainable GeoMapper and decoder LoRA")
    return [
        dict(params=list(group.values()), lr=lr, base_lr=lr, name=name)
        for group, lr, name in [
            (mapper, mapper_lr, "feature_mapper"),
            (adapters, lora_lr, "decoder_lora"),
        ]
    ]


def check_joint_gradients(optimizer):
    for group in optimizer.param_groups:
        grads = [p.grad.detach() for p in group["params"] if p.grad is not None]
        if (
            not grads
            or not torch.stack([g.abs().amax() for g in grads]).amax().is_nonzero()
        ):
            raise RuntimeError(f"No gradient for {group['name']} on first update")


def split_weights(values):
    return {
        group: {
            n.split(".", 1)[1]: p.detach().cpu()
            for n, p in values.items()
            if n.startswith(group + ".")
        }
        for group in ("feature_mapper", "decoder_lora")
    }
