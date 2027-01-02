"""One RGB stream, four observation readouts and one causal token per decision."""

from itertools import pairwise
from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from .spec import (
    CELLS,
    CHANNELS,
    CLASSES,
    FEATURES,
    HEADS,
    HISTORY,
    PADDED,
    READOUTS,
    RGB,
    WIDTH,
    ParameterInventory,
    inventory,
)


def encode(model: "N1", pixels: torch.Tensor, fields: torch.Tensor) -> torch.Tensor:
    """Encode a compact public feature row alongside its corresponding image."""
    records, available, goal = fields.split((model.slots * FEATURES, model.slots, FEATURES), dim=1)
    return model.encode(pixels, records.reshape(-1, model.slots, FEATURES), available.bool(), goal)


def preprocess(rgb: torch.Tensor, *, reference: bool = False) -> torch.Tensor:
    """Normalize native NHWC uint8 RGB and put each channel's 2x2 tile in raster order."""
    h, w = PADDED
    if reference:
        data = rgb.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        data = F.pad(data, (0, w - RGB[1], 0, h - RGB[0]))
        return F.pixel_unshuffle(data, 2).contiguous(memory_format=torch.channels_last)
    data = F.pad(rgb.float().div_(255).sub_(0.5), (0, 0, 0, w - RGB[1], 0, h - RGB[0]))
    tiles = data.view(-1, h // 2, 2, w // 2, 2, 3).permute(0, 1, 3, 5, 2, 4)
    return tiles.reshape(-1, h // 2, w // 2, 12).permute(0, 3, 1, 2)


def _angles(length: int, width: int) -> torch.Tensor:
    freq = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
    return torch.arange(length, dtype=torch.float32)[:, None] * freq


def _spatial() -> torch.Tensor:
    h, w = CELLS
    y, x = (_angles(n, CHANNELS[-1] // 2) for n in CELLS)
    vertical = torch.cat((y.sin(), y.cos()), dim=-1)[:, None].expand(-1, w, -1)
    horizontal = torch.cat((x.sin(), x.cos()), dim=-1)[None].expand(h, -1, -1)
    return torch.cat((vertical, horizontal), dim=-1).reshape(h * w, -1)


class _Vision(nn.Module):
    positions: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.levels = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Conv2d(src, dst, 5, padding=2, bias=False),
                    nn.MaxPool2d(2),
                    nn.GroupNorm(16, dst),
                    nn.SiLU(),
                )
                for src, dst in pairwise(CHANNELS)
            )
        ).to(memory_format=torch.channels_last)
        self.projection = nn.Linear(CHANNELS[-1], WIDTH, bias=False)
        self.register_buffer("positions", _spatial(), persistent=False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.levels(pixels)
        return x.flatten(2).transpose(1, 2).float() + self.positions


def _rotate(x: torch.Tensor, angles: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    x, y = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = angles
    return torch.stack((x * cos - y * sin, x * sin + y * cos), dim=-1).flatten(-2)


class _Block(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.attention_norm = nn.RMSNorm(WIDTH, eps=1e-6)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.mlp_norm = nn.RMSNorm(WIDTH, eps=1e-6)
        self.gate_up = nn.Linear(WIDTH, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, WIDTH, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        allow: torch.Tensor,
        angles: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(b, t, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # Accumulate short masked attention in FP32. Padding queries may
        # attend to themselves, but are never a key for any real query.
        with torch.autocast(device_type=x.device.type, enabled=False):
            if angles is not None:
                q, k = _rotate(q, angles), _rotate(k, angles)
            scores = (q.float() @ k.float().transpose(-1, -2)) * (WIDTH // HEADS) ** -0.5
            attention = scores.masked_fill(~allow[:, None], -torch.inf).softmax(-1)
            h = (attention @ v.float()).transpose(1, 2).reshape(b, t, WIDTH)
        x = x + self.out(h)
        gate, up = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class _Readout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.empty(READOUTS, WIDTH))
        nn.init.normal_(self.queries, std=0.02)
        self.norm = nn.RMSNorm(READOUTS * WIDTH, eps=1e-6)
        self.projection = nn.Linear(READOUTS * WIDTH, WIDTH, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.norm(x[:, -READOUTS:].flatten(1))).float()


class _Temporal(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor
    causal: torch.Tensor
    self_only: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block(1408) for _ in range(2)])
        self.norm = nn.RMSNorm(WIDTH, eps=1e-6)
        theta = _angles(HISTORY, WIDTH // HEADS)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)
        self.register_buffer(
            "causal", torch.ones(HISTORY, HISTORY, dtype=torch.bool).tril(), persistent=False
        )
        self.register_buffer("self_only", torch.eye(HISTORY, dtype=torch.bool), persistent=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        allow = (self.causal & valid[:, None, :]) | self.self_only
        x = x.masked_fill(~valid[..., None], 0)
        for layer in self.layers:
            x = layer(x, allow, (self.cos, self.sin))
        return self.norm(x).masked_fill(~valid[..., None], 0)


class N1(nn.Module):
    """Predict one action from public observations with a 16-token receptive field.

    Notes:
        Only the caller applies the public permission mask. No label, teacher,
        clock, scene ID or evaluator state is an argument of this module.
        Master weights and residuals are FP32, with CUDA BF16 autocast for
        convolutions and linear projections. There is no stochastic layer.

    Attributes:
        vision (_Vision): Five CNN levels, spatial positions and projection.
        auxiliary (nn.Linear): Shared 128-to-512 record projection.
        goal (nn.Linear): Trainable 128-to-512 public goal projection.
        fusion (_Block): Within-draw attention and feed-forward computation.
        readout (_Readout): Four learned queries pooled to one token.
        temporal (_Temporal): Two causal layers using local rotary positions.
        action (nn.Linear): Unmasked 720-class action head.
        slots (int): Configured number of auxiliary records, 4..32.
        fusion_mask (Tensor): Fixed observation-to-readout exclusion.
    """

    fusion_mask: torch.Tensor

    def __init__(self, slots: int) -> None:
        super().__init__()
        self.slots = slots
        self.vision = _Vision()
        self.auxiliary = nn.Linear(FEATURES, WIDTH, bias=False)
        self.goal = nn.Linear(FEATURES, WIDTH, bias=False)
        self.fusion = _Block(2048)
        self.readout = _Readout()
        self.temporal = _Temporal()
        self.action = nn.Linear(WIDTH, CLASSES, bias=False)
        tokens = prod(CELLS) + slots + 1 + READOUTS
        allow = torch.ones(tokens, tokens, dtype=torch.bool)
        allow[:-READOUTS, -READOUTS:] = False
        self.register_buffer("fusion_mask", allow, persistent=False)

    def inventory(self) -> ParameterInventory:
        names = dict(self.named_parameters())
        if any(p.dtype != torch.float32 or not p.requires_grad for p in names.values()):
            raise ValueError("expected trainable FP32 master weights")
        return inventory({name: tuple(p.shape) for name, p in names.items()})

    def encode(
        self,
        pixels: torch.Tensor,
        auxiliary: torch.Tensor,
        visible: torch.Tensor,
        goal: torch.Tensor,
    ) -> torch.Tensor:
        """Encode each draw with its per-slot records, Boolean visibility, and goal."""
        n = pixels.shape[0]
        spatial = self.vision.projection(self.vision(pixels))
        records = self.auxiliary(auxiliary.masked_fill(~visible[..., None], 0))
        task = self.goal(goal)[:, None]
        x = torch.cat((spatial, records, task, self.readout.queries.expand(n, -1, -1)), dim=1)
        keys = F.pad(visible, (prod(CELLS), 1 + READOUTS), value=True)
        return self.readout(self.fusion(x, self.fusion_mask & keys[:, None, :]))

    def next_logits(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Run a right-aligned 16-token window; no cache survives a weight change."""
        return self.action(self.temporal(tokens, valid)[:, -1]).float()

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Apply the same sliding 16-step history to every target, including across cuts.

        Each row has 31 observation positions and a matching Boolean validity
        mask. The first 15 positions are optional context from this segment only.
        Running a separate short causal window per target avoids extending
        the effective receptive field through a second temporal layer.
        """
        x = tokens.unfold(1, HISTORY, 1).transpose(-1, -2).reshape(-1, HISTORY, WIDTH)
        mask = valid.unfold(1, HISTORY, 1).reshape(-1, HISTORY)
        return self.next_logits(x, mask).reshape(-1, HISTORY, CLASSES)
