"""Single-step layer-last metric depth recovery."""

from pathlib import PosixPath
from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from depth_anything_v2.dpt import DepthAnythingV2
from geolayerlast.evaluation import file_sha256
from geolayerlast.lora import inject_decoder_lora, load_lora_state_dict, lora_parameters
from geolayerlast.metrics import ENCODER_DIMS, MODEL_CONFIGS, extract_model_state

from .geomapper import GeoMapper
from .layers import FeatureTuple, pack_feature_tokens, unpack_feature_maps


class GeoLayerLast(nn.Module):
    def __init__(self, dav2, mapper, config):
        super().__init__()
        self.encoder = dav2.pretrained
        self.decoder = dav2.depth_head
        self.encoder_name = dav2.encoder
        self.intermediate_layer_idx = dav2.intermediate_layer_idx[dav2.encoder]
        self.max_depth = float(dav2.max_depth)
        self.feature_mapper = mapper
        self.lora_targets = inject_decoder_lora(
            self.decoder, config["lora_rank"], config["lora_rank"]
        )
        self.model_config = dict(config)
        self.set_lora_trainable(False)

    def set_lora_trainable(self, enabled):
        self.encoder.requires_grad_(False)
        self.decoder.requires_grad_(False)
        for parameter in lora_parameters(self.decoder):
            parameter.requires_grad_(enabled)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.encoder.eval()
        self.decoder.eval()
        return self

    def prepare(self, features, mask, image_valid_mask, height, width):
        source = pack_feature_tokens(features, height, width)
        coverage = F.interpolate(mask.float(), (height, width), mode="area").clamp(0, 1)
        valid = (
            torch.ones_like(coverage, dtype=torch.bool)
            if image_valid_mask is None
            else F.interpolate(image_valid_mask.float(), (height, width), mode="area")
            >= 1 - 1e-6
        )
        # The geometry prior always comes from the source RGB and the frozen base decoder.
        with torch.no_grad():
            from geolayerlast.lora import LoRAConv2d

            adapters = [m for m in self.decoder.modules() if isinstance(m, LoRAConv2d)]
            previous = [m.enabled for m in adapters]
            try:
                for module in adapters:
                    module.enabled = False
                depth = self.decode_features(features, height, width)
            finally:
                for module, enabled in zip(adapters, previous):
                    module.enabled = enabled
            geometry = F.interpolate(
                depth[:, None].clamp_min(1e-3).log(), (height, width), mode="area"
            ).masked_fill(~valid, 0)
        return source, coverage, geometry, valid

    def decode_packed(self, mapped, features, height, width):
        def decode(value):
            return self.decode_features(
                unpack_feature_maps(value, features), height, width
            )

        return (
            checkpoint(decode, mapped, use_reentrant=False)
            if self.training
            else decode(mapped)
        )

    def _encode(self, image: torch.Tensor) -> Tuple[List[FeatureTuple], int, int]:
        patch_h = image.shape[-2] // 14
        patch_w = image.shape[-1] // 14
        if patch_h <= 0 or patch_w <= 0:
            raise ValueError("input image must be at least 14x14")
        with torch.no_grad():
            features = self.encoder.get_intermediate_layers(
                image,
                self.intermediate_layer_idx,
                return_class_token=True,
            )
        return list(features), patch_h, patch_w

    def encode_pair(
        self, transparent_image: torch.Tensor, clean_image: torch.Tensor
    ) -> Tuple[List[FeatureTuple], List[FeatureTuple], int, int]:
        if transparent_image.shape != clean_image.shape:
            raise ValueError(
                "paired transparent and clean images must have identical shapes"
            )
        batch = transparent_image.shape[0]
        features, patch_h, patch_w = self._encode(
            torch.cat((transparent_image, clean_image), dim=0)
        )
        transparent_features: List[FeatureTuple] = []
        clean_features: List[FeatureTuple] = []
        for tokens, cls_token in features:
            transparent_features.append((tokens[:batch], cls_token[:batch]))
            clean_features.append((tokens[batch:], cls_token[batch:]))
        return transparent_features, clean_features, patch_h, patch_w

    def decode_features(self, features, patch_h, patch_w):
        return (self.decoder(features, patch_h, patch_w) * self.max_depth).squeeze(1)

    def set_adapters_enabled(self, enabled):
        from geolayerlast.lora import LoRAConv2d

        for module in self.decoder.modules():
            if isinstance(module, LoRAConv2d):
                module.enabled = enabled

    def recover(self, features, mask, image_valid_mask, height, width):
        source, coverage, geometry, valid = self.prepare(
            features, mask, image_valid_mask, height, width
        )
        result = self.feature_mapper(source, coverage, geometry, valid)
        depth = self.decode_packed(result["mapped"], features, height, width)
        result.update(
            source=source,
            coverage=coverage,
            feature_valid=valid,
            depth=depth.float() * result["scale_log"].exp()[:, None, None],
        )
        return result

    def forward(self, image, mask, image_valid_mask=None, steps=None, solver=None):
        if steps not in (None, 1):
            raise ValueError("GeoLayerLast is a single-step predictor")
        features, height, width = self._encode(image)
        return self.recover(features, mask, image_valid_mask, height, width)["depth"]

    def forward_train(
        self, image, clean_image, mask, image_valid_mask, clean_decoder=False
    ):
        if clean_image is None:
            # Depth-only examples have no clean feature teacher. Never use the
            # transparent RGB itself as a fabricated clean target.
            features, height, width = self._encode(image)
            return self.recover(features, mask, image_valid_mask, height, width)
        features, targets, height, width = self.encode_pair(image, clean_image)
        result = self.recover(features, mask, image_valid_mask, height, width)
        result["target"] = pack_feature_tokens(targets, height, width)
        if clean_decoder:
            result["clean_depth"] = self.decode_packed(
                result["target"], targets, height, width
            )
        return result


def build_model(config, base_checkpoint):
    with torch.serialization.safe_globals([PosixPath]):
        payload = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    encoder = config.get("encoder", "vitl")
    # The fine-tuned DPT's numerical depth scale and encoder must match exactly.
    base_config = payload.get("config", {})
    for key in ("encoder", "max_depth"):
        if key in base_config and base_config[key] != config[key]:
            raise ValueError("Fine-tuned DAV2 differs in " + key)
    dav2 = DepthAnythingV2(**MODEL_CONFIGS[encoder], max_depth=config["max_depth"])
    dav2.load_state_dict(extract_model_state(payload), strict=True)
    if config.get("architecture") == "geometry_recovery_uot_single_step_v3":
        mapper = GeoMapper(
            ENCODER_DIMS[encoder],
            config["hidden_size"],
            config["depth"],
            config["heads"],
            config.get("gradient_checkpointing", False),
            config.get("landmark_side", 12),
        )
        model = GeoLayerLast(dav2, mapper, config)
        # Register decoder adapters with DDP from the start; both groups train jointly
        # from the first update.
        model.set_lora_trainable(True)
        return model
    raise ValueError("Expected the single-step GeoLayerLast architecture")


def load_checkpoint(checkpoint_path, base_checkpoint, device="cpu", use_ema=False):
    with torch.serialization.safe_globals([PosixPath]):
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload["format"] != "geometry_dit_v3":
        raise ValueError("Not a GeoLayerLast checkpoint")
    if file_sha256(base_checkpoint) != payload["base_checkpoint_sha256"]:
        raise ValueError("Fine-tuned DAV2 base hash mismatch")
    model = build_model(payload["model_config"], base_checkpoint)
    state = payload["ema"] if use_ema else payload
    model.feature_mapper.load_state_dict(state["feature_mapper"], strict=True)
    load_lora_state_dict(model.decoder, state["decoder_lora"])
    return model.to(device).eval(), payload
