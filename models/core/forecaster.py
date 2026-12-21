"""The two forecasters behind every model here: branches trained together, or finished first and frozen."""

import json
from pathlib import Path

import torch
import torch.nn as nn

from layers.StandardNorm import Normalize
from models.core.branches import BRANCHES
from models.core.fusions import Fixed

# A frozen branch must come from a run that shares these with the model loading it, and that was
# trained on --branch_part of the training period: --train_fraction and --train_part then only
# limit what the fusion rule learns from. Learning rate,
# epochs and patience may differ, so the fusion rule can be tuned on its own.
SHARED = ("root_path", "data_path", "features", "target", "seq_len", "pred_len", "pred_offset", "enc_in", "d_model",
          "moving_avg", "dropout", "loss", "batch_size", "rand_seed", "des")


def load_single(configs, branch):
    """Folder name and weights of the newest finished `--model Single-<branch>` run with the same SHARED settings."""
    runs = []
    for path in Path(configs.results_root).glob(f"*_Single-{branch}_*_seed{configs.rand_seed}_*/metadata.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        config = run["config"]
        if (run["status"] == "complete" and config["train_fraction"] == 1
                and config.get("train_part", "all") == configs.branch_part
                and all(config[key] == getattr(configs, key) for key in SHARED)):
            runs.append(run)
    if not runs:
        raise FileNotFoundError(f"No finished Single-{branch} run in {configs.results_root} with the same "
                                f"{', '.join(SHARED)} and train_part={configs.branch_part}. "
                                f"Run --model Single-{branch} first.")
    name = max(runs, key=lambda run: run["started_at"])["setting"]
    print(f"Frozen branch: {name}")
    return name, torch.load(Path(configs.checkpoints, name, "checkpoint.pth"), map_location="cpu", weights_only=True)


class Forecaster(nn.Module):
    """Shared by both: the forward pass, the gate values for the test loop and the runs that were loaded."""

    supports_aux_outputs = True  # the test loop then stores gate.npy and, in result.json, the gate's mean and spread

    def __init__(self, configs):
        super().__init__()
        self.target_only = configs.features == "MS"  # only the last channel has a loss, so only its gate is trained
        self.loaded = []

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, return_aux=False):
        output, forecasts, weights = self._fuse(x_enc)
        if not return_aux:
            return output
        gate = weights.expand_as(forecasts)[1:]  # weight of every branch after the first
        if self.target_only:
            gate = gate[..., -1:]
        return output, {"gate": gate.movedim(0, -1).flatten(2) if len(gate) else None}  # [B, H, C * (K - 1)]

    @torch.no_grad()
    def inspect(self, x_enc):
        """Final forecast, branch forecasts and weights [K, B, H, C]. The branch forecasts are in RevIN
        space when the branches are trained together, and in the data's own scale when they are frozen."""
        output, forecasts, weights = self._fuse(x_enc)
        return {"output": output, "forecasts": forecasts, "weights": weights.expand_as(forecasts)}

    def diagnostics(self):
        """Goes into result.json: which Single-* runs the frozen branches come from."""
        return {"frozen_branches": self.loaded} if self.loaded else None


class FusionForecaster(Forecaster):
    """RevIN -> K branches on the same window -> weighted sum -> inverse RevIN, trained together.

    The fusion rule is built last and inside fork_rng, so one seed gives every rule the same branch
    weights, batch order and dropout masks.

    residual_on_first=True is the sequential residual: RevIN and the first branch come from its
    Single-* run and stay frozen, so the other branch only learns what the first one left over.
    """

    def __init__(self, configs, branches, fusion, residual_on_first=False, **fusion_options):
        super().__init__(configs)
        self.revin = Normalize(configs.enc_in, affine=True)
        self.branches = nn.ModuleList([BRANCHES[name](configs) for name in branches])
        with torch.random.fork_rng(devices=[]):
            self.fusion = fusion(configs, len(branches), **fusion_options)

        self.residual_on_first = residual_on_first
        if residual_on_first:
            if configs.is_training:  # in test mode run.py loads the full checkpoint itself
                name, state = load_single(configs, branches[0])
                self.loaded.append(name)
                for module, prefix in ((self.revin, "revin."), (self.branches[0], "branches.0.")):
                    module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
            self.revin.requires_grad_(False)
            self.branches[0].requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.residual_on_first:
            self.branches[0].eval()
        return self

    def _fuse(self, x_enc):
        x = self.revin(x_enc, "norm")
        forecasts = torch.stack([branch(x) for branch in self.branches])  # [K, B, H, C]
        weights = self.fusion(x_enc, x)
        return self.revin((weights * forecasts).sum(dim=0), "denorm"), forecasts, weights


class FrozenFusion(Forecaster):
    """Two stages: K finished Single-* forecasters are loaded and frozen, then only the fusion rule is trained.

    --learning_rate is therefore the learning rate of the fusion rule. Summation makes no sense here,
    because every frozen branch is already a complete forecast.
    """

    def __init__(self, configs, branches, fusion, **fusion_options):
        super().__init__(configs)
        self.norm = Normalize(configs.enc_in)
        self.experts = nn.ModuleList([FusionForecaster(configs, (name,), Fixed, weights=(1.0,)) for name in branches])
        if configs.is_training:
            for branch, expert in zip(branches, self.experts):
                name, state = load_single(configs, branch)
                self.loaded.append(name)
                expert.load_state_dict(state)
        self.experts.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):  # every rule then sees the same batch order
            self.fusion = fusion(configs, len(branches), **fusion_options)
        # A fixed rule has nothing to train; this keeps run.py's optimiser and backward pass working.
        self.unused = nn.Parameter(torch.zeros(1))

    def train(self, mode=True):
        super().train(mode)
        self.experts.eval()
        return self

    def _fuse(self, x_enc):
        with torch.no_grad():
            forecasts = torch.stack([expert(x_enc) for expert in self.experts])  # [K, B, H, C]
        weights = self.fusion(x_enc, self.norm(x_enc, "norm"))
        return (weights * forecasts).sum(dim=0) + 0 * self.unused, forecasts, weights
