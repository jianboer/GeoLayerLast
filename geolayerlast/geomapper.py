"""Single-step four-level DiT with uncertainty-aware geometry and UOT reading.

The mask conditions one shared full-frame network. No region-specific branches
or target-interpolated states are used. All spatial reads come from source RGB.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import SpatialFFN, TimestepEmbedder, rope_2d


class AxialGeometryAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
        self.projection = nn.Linear(dim, dim)
        self.spatial_strength = nn.Parameter(torch.full((heads, 2), -2.0))
        self.depth_strength = nn.Parameter(torch.full((heads,), -3.0))

    def forward(self, tokens, xy, mean, variance, valid):
        batch, length, dim = tokens.shape
        q, k, v = (
            self.qkv(tokens)
            .reshape(batch, length, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q, k = rope_2d(self.q_norm(q), xy), rope_2d(self.k_norm(k), xy)
        delta = (xy[:, :, None] - xy[:, None, :]).float() / 36.0
        spatial = torch.einsum(
            "bijd,hd->bhij", delta.square(), F.softplus(self.spatial_strength.float())
        )
        difference = (mean[:, :, None].float() - mean[:, None, :].float()).square()
        uncertainty = 0.25 + variance[:, :, None].float() + variance[:, None, :].float()
        geometry = (difference / uncertainty).clamp_max(12)
        bias = (
            -spatial
            - F.softplus(self.depth_strength.float())[None, :, None, None]
            * geometry[:, None]
        )
        keys = valid.clone()
        keys[:, 0] |= ~keys.any(1)
        bias = bias.masked_fill(~keys[:, None, None, :], float("-inf"))
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        result = result.transpose(1, 2).reshape(batch, length, dim)
        return self.projection(result).masked_fill(~valid[..., None], 0)


class LayerLastTransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norms = nn.ModuleList(
            [nn.LayerNorm(dim, elementwise_affine=False) for _ in range(3)]
        )
        self.attentions = nn.ModuleList(
            [AxialGeometryAttention(dim, heads) for _ in range(2)]
        )
        self.ffn = SpatialFFN(dim)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition, xy, mean, variance, valid, height, width):
        modulation = self.modulation(condition).chunk(9, -1)
        for axis, attention in enumerate(self.attentions):
            shift, scale, gate = modulation[axis * 3 : axis * 3 + 3]
            y = (
                self.norms[axis](x) * (1 + scale[:, None]) + shift[:, None]
            ).masked_fill(~valid[..., None], 0)
            y = y.reshape(x.shape[0], height, width, -1)
            coords = xy.reshape(x.shape[0], height, width, 2)
            mu = mean.reshape(-1, height, width)
            var = variance.reshape(-1, height, width)
            active = valid.reshape(-1, height, width)
            if axis:
                y, coords, mu, var, active = (
                    a.transpose(1, 2) for a in (y, coords, mu, var, active)
                )
            outer, inner = y.shape[1:3]
            y = attention(
                y.reshape(-1, inner, x.shape[-1]),
                coords.reshape(-1, inner, 2),
                mu.reshape(-1, inner),
                var.reshape(-1, inner),
                active.reshape(-1, inner),
            )
            y = y.reshape(x.shape[0], outer, inner, -1)
            if axis:
                y = y.transpose(1, 2)
            x = x + gate[:, None] * y.reshape_as(x)
        shift, scale, gate = modulation[6:9]
        y = (self.norms[2](x) * (1 + scale[:, None]) + shift[:, None]).masked_fill(
            ~valid[..., None], 0
        )
        return (x + gate[:, None] * self.ffn(y, height, width)).masked_fill(
            ~valid[..., None], 0
        )


class UOTSourceReading(nn.Module):
    """Shared correspondence for four full-channel source value maps.

    Fixed positive masses are relaxed with KL marginals using log-domain UOT.
    Row mass is a bounded reading-strength proxy, not a calibrated probability.
    Landmark pooling is independent of the transparent-object mask.
    """

    def __init__(self, dim, landmark_side=12, iterations=5):
        super().__init__()
        self.query, self.key = nn.Linear(dim, 96), nn.Linear(dim, 96)
        self.side, self.iterations = landmark_side, iterations
        self.xy_strength = nn.Parameter(torch.tensor(-2.0))
        self.depth_strength = nn.Parameter(torch.tensor(-4.0))

    def forward(
        self, query, source_hidden, values, mean, variance, valid, height, width
    ):
        batch, _, dim = query.shape
        weight = valid.reshape(batch, 1, height, width).float()
        shape = (min(self.side, height), min(self.side, width))
        support = F.adaptive_avg_pool2d(weight, shape)

        def pool(x):
            return F.adaptive_avg_pool2d(x * weight, shape) / support.clamp_min(1e-6)

        keys = (
            pool(source_hidden.transpose(1, 2).reshape(batch, dim, height, width))
            .flatten(2)
            .transpose(1, 2)
        )
        q = F.normalize(self.query(query).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.key(keys).float(), dim=-1, eps=1e-6)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=q.device),
            torch.linspace(-1, 1, width, device=q.device),
            indexing="ij",
        )
        coords = torch.stack((xx, yy), 0)[None].expand(batch, -1, -1, -1)
        xy = coords.flatten(2).transpose(1, 2)
        memory_xy = pool(coords).flatten(2).transpose(1, 2)
        position = (xy[:, :, None] - memory_xy[:, None]).square().sum(-1)
        memory_mu = pool(mean[:, None]).flatten(1)
        memory_var = pool(variance[:, None]).flatten(1)
        distance = (mean.flatten(1)[:, :, None] - memory_mu[:, None]).square()
        distance = (
            distance / (0.25 + variance.flatten(1)[:, :, None] + memory_var[:, None])
        ).clamp_max(12)
        with torch.autocast(device_type=q.device.type, enabled=False):
            cost = (
                1
                - torch.bmm(q, k.transpose(1, 2))
                + F.softplus(self.xy_strength.float()) * position
                + F.softplus(self.depth_strength.float()) * distance
            )
        active = valid.flatten(1)
        memory_active = support.flatten(1) > 1e-6
        log_a = (
            (-active.sum(1).clamp_min(1).float().log()[:, None])
            .expand_as(active)
            .masked_fill(~active, -1e4)
        )
        log_b = (
            (-memory_active.sum(1).clamp_min(1).float().log()[:, None])
            .expand_as(memory_active)
            .masked_fill(~memory_active, -1e4)
        )
        kernel = -cost / 0.12 + log_a[:, :, None] + log_b[:, None, :]
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        rho = 0.8 / (0.8 + 0.12)
        for _ in range(self.iterations):
            u = rho * (log_a - torch.logsumexp(kernel + v[:, None, :], dim=2))
            v = rho * (log_b - torch.logsumexp(kernel + u[:, :, None], dim=1))
        log_plan = kernel + u[:, :, None] + v[:, None, :]
        mass = log_plan.logsumexp(2)
        probability = (
            (log_plan - mass[:, :, None]).exp().masked_fill(~active[:, :, None], 0)
        )
        confidence = (mass - log_a).exp().clamp(0, 1) * active
        readings = []
        for level in values:
            memory = pool(level).flatten(2).transpose(1, 2)
            # FP32 reductions keep a broad source read stable under BF16 autocast.
            with torch.autocast(device_type=q.device.type, enabled=False):
                read = torch.bmm(probability.float(), memory.float())
            readings.append(read.transpose(1, 2).reshape(batch, -1, height, width))
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
        diagnostics = dict(
            transport_mass=(confidence.sum() / active.sum().clamp_min(1)).detach(),
            transport_entropy=(
                (entropy * active).sum() / active.sum().clamp_min(1)
            ).detach(),
        )
        return readings, confidence.reshape(batch, 1, height, width), diagnostics


@dataclass
class SceneGeometry:
    """Four level-major feature maps and shared spatial geometry."""

    levels: list[torch.Tensor]
    rms: torch.Tensor
    log_variance: torch.Tensor
    x: torch.Tensor
    condition: torch.Tensor
    xy: torch.Tensor
    means: torch.Tensor
    variances: torch.Tensor
    active: torch.Tensor
    normalized: torch.Tensor
    source_hidden: torch.Tensor
    mu: torch.Tensor
    variance: torch.Tensor
    valid: torch.Tensor


class GeoMapper(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_size=512,
        depth=8,
        heads=8,
        gradient_checkpointing=False,
        landmark_side=12,
    ):
        super().__init__()
        if hidden_size % heads or (hidden_size // heads) % 4:
            raise ValueError("RoPE needs a head width divisible by4")
        self.in_channels, self.hidden_size = in_channels, hidden_size
        self.gradient_checkpointing = gradient_checkpointing
        self.checkpoint_block_count = depth
        self.source_embed = nn.Conv2d(in_channels, hidden_size, 1)
        self.mask_embed = nn.Conv2d(1, hidden_size, 1)
        self.level_embed = nn.Parameter(torch.randn(4, hidden_size) * 0.02)
        self.time_embed = TimestepEmbedder(hidden_size)
        self.scene_embed = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size)
        )
        self.geometry_head = nn.Conv2d(hidden_size, 2, 1)
        nn.init.zeros_(self.geometry_head.weight)
        nn.init.zeros_(self.geometry_head.bias)
        self.blocks = nn.ModuleList(
            [LayerLastTransformerBlock(hidden_size, heads) for _ in range(depth)]
        )
        self.level_norm = nn.LayerNorm(hidden_size)
        self.level_attention = nn.MultiheadAttention(
            hidden_size, heads, batch_first=True
        )
        self.level_gate = nn.Parameter(torch.zeros(()))
        self.read_indices = {max(0, depth // 2 - 1), depth - 1}
        self.source_read = UOTSourceReading(hidden_size, landmark_side)
        self.read_hidden_gate = nn.Parameter(torch.tensor(0.01))
        self.output_norm = nn.LayerNorm(hidden_size)
        self.outputs = nn.ModuleList(
            [nn.Linear(hidden_size, in_channels) for _ in range(4)]
        )
        self.read_gates = nn.ModuleList(
            [nn.Conv2d(hidden_size, in_channels, 1) for _ in range(4)]
        )
        self.local_heads = nn.ModuleList(
            [
                nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
                for _ in range(4)
            ]
        )
        self.scale_head = nn.Linear(hidden_size, 1)
        for module in (
            list(self.outputs)
            + list(self.read_gates)
            + list(self.local_heads)
            + [self.scale_head]
        ):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, source, coverage, geometry, valid):
        """Map [B, 4C, H, W] source features using [B, 1, H, W] conditions."""
        scene = self.scene_geometry_encoder(source, coverage, geometry, valid)
        x, readings, confidence, diagnostics = self.layer_last_feature_transformer(
            scene
        )
        batch, _, height, width = valid.shape
        length = height * width
        mapped = self.residual_feature_fusion(
            x, scene.levels, scene.rms, readings, confidence, valid
        )
        pooled = (
            x.reshape(4, batch, length, -1).mean(0) * valid.flatten(1)[..., None]
        ).sum(1) / valid.flatten(1).sum(1, keepdim=True).clamp_min(1)
        scale_log = 0.7 * self.scale_head(pooled).float().squeeze(-1).tanh()
        return dict(
            mapped=mapped,
            geometry_mean=scene.mu,
            geometry_log_variance=scene.log_variance,
            scale_log=scale_log,
            **diagnostics,
        )

    def scene_geometry_encoder(self, source, coverage, geometry, valid):
        """Section 3.1. Encode the scene and refine the frozen log-depth prior."""
        batch, _, height, width = source.shape
        length = height * width
        # Section 3.1: fold four encoder levels into the batch dimension.
        levels = list(source.chunk(4, 1))
        src = torch.cat(levels, 0)
        active = valid.flatten(1).repeat(4, 1)
        valid_levels = valid.repeat(4, 1, 1, 1)
        clean = torch.where(valid_levels, src.float(), 0)
        rms = (
            (
                clean.square().sum((1, 2, 3), keepdim=True)
                / (
                    valid_levels.sum((1, 2, 3), keepdim=True).clamp_min(1)
                    * self.in_channels
                )
            )
            .sqrt()
            .clamp_min(0.1)
            .detach()
        )
        normalized = src / rms
        hidden = self.source_embed(normalized)
        source_hidden = hidden.reshape(4, batch, self.hidden_size, height, width).mean(
            0
        )
        refined = self.geometry_head(source_hidden).float()
        mu = geometry[:, 0].float() + 2 * refined[:, 0].tanh()
        log_variance = -5 + 7 * torch.sigmoid(refined[:, 1] - 0.3)
        variance = log_variance.exp()
        x = (
            (hidden + self.mask_embed(coverage).repeat(4, 1, 1, 1))
            .flatten(2)
            .transpose(1, 2)
        )
        layer_cond = (
            self.level_embed[:, None].expand(4, batch, -1).reshape(4 * batch, -1)
        )
        scene = (hidden.flatten(2) * active[:, None]).sum(-1) / active.sum(
            -1, keepdim=True
        ).clamp_min(1)
        # A fixed single-step DiT condition; no target-dependent state or noise.
        condition = (
            self.time_embed(source.new_full((batch,), 0.5)).repeat(4, 1)
            + layer_cond
            + self.scene_embed(scene)
        )
        x = (x + layer_cond[:, None]).masked_fill(~active[..., None], 0)
        yy, xx = torch.meshgrid(
            torch.arange(height, device=x.device),
            torch.arange(width, device=x.device),
            indexing="ij",
        )
        xy = torch.stack((xx, yy), -1).reshape(1, length, 2).expand(4 * batch, -1, -1)
        means = mu.flatten(1).repeat(4, 1)
        variances = variance.flatten(1).repeat(4, 1)
        return SceneGeometry(
            levels=levels,
            rms=rms,
            log_variance=log_variance,
            x=x,
            condition=condition,
            xy=xy,
            means=means,
            variances=variances,
            active=active,
            normalized=normalized,
            source_hidden=source_hidden,
            mu=mu,
            variance=variance,
            valid=valid,
        )

    def layer_last_feature_transformer(self, scene: SceneGeometry):
        """Section 3.2. Mix levels every two blocks and read twice."""
        x = scene.x
        batch, _, height, width = scene.valid.shape
        length = height * width
        readings = None
        confidence = None
        diagnostics = {}
        for index, block in enumerate(self.blocks):
            args = (
                x,
                scene.condition,
                scene.xy,
                scene.means,
                scene.variances,
                scene.active,
                height,
                width,
            )
            recompute = (
                self.training
                and self.gradient_checkpointing
                and index < self.checkpoint_block_count
            )
            x = (
                checkpoint(block, *args, use_reentrant=False)
                if recompute
                else block(*args)
            )
            if (index + 1) % 2 == 0:
                z = (
                    x.reshape(4, batch, length, -1)
                    .permute(1, 2, 0, 3)
                    .reshape(batch * length, 4, -1)
                )
                norm = self.level_norm(z)
                z = (
                    z
                    + self.level_gate.tanh()
                    * self.level_attention(norm, norm, norm, need_weights=False)[0]
                )
                x = (
                    z.reshape(batch, length, 4, -1)
                    .permute(2, 0, 1, 3)
                    .reshape(4 * batch, length, -1)
                )
                x = x.masked_fill(~scene.active[..., None], 0)
            if index in self.read_indices:
                query = x.reshape(4, batch, length, -1).mean(0)
                normalized_levels = list(scene.normalized.chunk(4, 0))
                readings, confidence, diagnostics = self.source_read(
                    query,
                    scene.source_hidden.flatten(2).transpose(1, 2),
                    normalized_levels,
                    scene.mu,
                    scene.variance,
                    scene.valid,
                    height,
                    width,
                )
                read_hidden = self.source_embed(
                    torch.cat(readings, 0).to(scene.levels[0].dtype)
                )
                x = x + self.read_hidden_gate.tanh() * read_hidden.flatten(2).transpose(
                    1, 2
                )
                x = x.masked_fill(~scene.active[..., None], 0)
        return x, readings, confidence, diagnostics

    def residual_feature_fusion(self, x, levels, rms, readings, confidence, valid):
        """Section 3.3, Eq. (6). Add hidden, gated read and local corrections."""
        batch, _, height, width = valid.shape
        length = height * width
        heads = self.output_norm(x).reshape(4, batch, length, -1)
        outputs = []
        for i, (tokens, level) in enumerate(zip(heads, levels)):
            scalar = rms.chunk(4, 0)[i]
            correction = (
                self.outputs[i](tokens)
                .transpose(1, 2)
                .reshape(batch, self.in_channels, height, width)
                * scalar
            )
            state = tokens.transpose(1, 2).reshape(
                batch, self.hidden_size, height, width
            )
            read = (readings[i] * scalar - level) * confidence
            correction = (
                correction
                + self.read_gates[i](state).tanh() * read
                + self.local_heads[i](level * valid)
            )
            outputs.append(torch.where(valid, level + correction, level))
        return torch.cat(outputs, 1)
