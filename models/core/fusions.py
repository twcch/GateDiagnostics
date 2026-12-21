"""Fusion rules.

Every rule returns weights that broadcast to the K branch forecasts [K, B, H, C], and the model
outputs sum_k w_k * f_k. A rule is built with (configs, n_branches, **options) and called with the
raw window and the RevIN-normalised window.
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

# Gate values used as starting points; sigmoid(-2) is where every DeReFusion gate started.
LOW = 1 / (1 + math.exp(2))   # 0.119
MID = 0.5
HIGH = 1 - LOW                # 0.881


def logit(p):
    return math.log(p / (1 - p))


class LRScale(nn.Module):
    """Stores a parameter as raw = value / k.

    Adam's step size does not depend on the gradient's scale, so training raw with learning rate lr
    moves the value as training it directly with k * lr would. Unlike a separate param group, the
    factor survives utils.tools.adjust_learning_rate, which resets all groups to one learning rate.
    """

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, raw):
        return raw * self.k

    def right_inverse(self, value):
        return value / self.k


def scale_lr(module, k):
    """Give every parameter of a fusion rule k times the learning rate of the branches."""
    if k != 1:
        for part in list(module.modules()):
            for name, _ in list(part.named_parameters(recurse=False)):
                parametrize.register_parametrization(part, name, LRScale(k))


def need_two(rule, n_branches):
    if n_branches != 2:
        raise ValueError(f"{rule} fuses exactly 2 branches, got {n_branches}")


class Fixed(nn.Module):
    """Constant weights, nothing to learn: (1, 1) is summation, (1/K, ..., 1/K) the average."""

    def __init__(self, configs, n_branches, weights):
        super().__init__()
        if len(weights) != n_branches:
            raise ValueError(f"{len(weights)} weights given for {n_branches} branches")
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1, 1))

    def forward(self, x_raw, x_norm):
        return self.weights


class LinearWeights(nn.Module):
    """One free weight per branch and channel, not forced to sum to one. Starts at the average."""

    def __init__(self, configs, n_branches, lr_mult=1):
        super().__init__()
        self.weight = nn.Parameter(torch.full((n_branches, 1, 1, configs.enc_in), 1 / n_branches))
        scale_lr(self, lr_mult)

    def forward(self, x_raw, x_norm):
        return self.weight


class ScalarGate(nn.Module):
    """One gate per channel, the same for every sample.

    convex:   (1 - g) * f1 + g * f2 with g = sigmoid(a)   (DeReFusion gate v2)
    additive: f1 + g * f2 with g = 2 * sigmoid(a)         (plain summation at g = 1)
    """

    def __init__(self, configs, n_branches, form, init, lr_mult=1):
        super().__init__()
        need_two("ScalarGate", n_branches)
        if form not in ("convex", "additive"):
            raise ValueError(f"form must be 'convex' or 'additive', got {form!r}")
        self.form = form
        start = logit(init if form == "convex" else init / 2)
        self.alpha = nn.Parameter(torch.full((1, 1, configs.enc_in), start))
        scale_lr(self, lr_mult)

    def forward(self, x_raw, x_norm):
        g = torch.sigmoid(self.alpha)
        return torch.stack([1 - g, g] if self.form == "convex" else [torch.ones_like(g), 2 * g])


class VolatilityGate(nn.Module):
    """Convex gate per sample, driven only by the raw window's standard deviation (DeReFusion gate v1).

    even_start=True zeroes the projection, so every sample starts exactly at init. DeReFusion kept
    PyTorch's random projection, which even_start=False reproduces.
    """

    def __init__(self, configs, n_branches, init, lr_mult=1, even_start=True):
        super().__init__()
        need_two("VolatilityGate", n_branches)
        self.proj = nn.Linear(1, configs.pred_len)
        self.bias = nn.Parameter(torch.full((1, configs.pred_len, configs.enc_in), logit(init)))
        if even_start:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        scale_lr(self, lr_mult)

    def forward(self, x_raw, x_norm):
        volatility = x_raw.std(dim=1, unbiased=False, keepdim=True) + 1e-5
        g = torch.sigmoid(self.proj(volatility.transpose(1, 2)).transpose(1, 2) + self.bias)
        return torch.stack([1 - g, g])


class WindowGate(nn.Module):
    """Convex gate per sample, driven by the whole normalised window (DeReFusion gate v3)."""

    def __init__(self, configs, n_branches, init, lr_mult=1, even_start=True, bottleneck=4):
        super().__init__()
        need_two("WindowGate", n_branches)
        self.net = nn.Sequential(nn.Linear(configs.seq_len, bottleneck), nn.ReLU(),
                                 nn.Linear(bottleneck, configs.pred_len))
        self.bias = nn.Parameter(torch.full((1, configs.pred_len, 1), logit(init)))
        if even_start:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        scale_lr(self, lr_mult)

    def forward(self, x_raw, x_norm):
        g = torch.sigmoid(self.net(x_norm.transpose(1, 2)).transpose(1, 2) + self.bias)
        return torch.stack([1 - g, g])


class MoERouter(nn.Module):
    """Softmax weights over K experts per sample, step and channel, starting from the average.

    With two experts this is WindowGate again, so it is meant for pools of three or more.
    """

    def __init__(self, configs, n_branches, lr_mult=1, bottleneck=4):
        super().__init__()
        self.n_branches, self.pred_len = n_branches, configs.pred_len
        self.net = nn.Sequential(nn.Linear(configs.seq_len, bottleneck), nn.ReLU(),
                                 nn.Linear(bottleneck, n_branches * configs.pred_len))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        scale_lr(self, lr_mult)

    def forward(self, x_raw, x_norm):
        scores = self.net(x_norm.transpose(1, 2)).unflatten(-1, (self.n_branches, self.pred_len))  # [B, C, K, H]
        return torch.softmax(scores, dim=2).permute(2, 0, 3, 1)
