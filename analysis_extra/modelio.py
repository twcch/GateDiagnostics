"""Rebuild a finished run's model from its checkpoint and run it on any split (CPU, inference only)."""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import json, sys, os, io, contextlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from common import REPO

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)  # the configs use paths relative to the repository root
sys.dont_write_bytecode = True

from data_provider.data_loader import Dataset_Custom  # noqa: E402
import importlib  # noqa: E402

_MODEL_CACHE = {}


def model_class(name):
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = importlib.import_module(f"models.{name}").Model
    return _MODEL_CACHE[name]


def run_config(setting):
    meta = json.loads((REPO / "results" / setting / "config.json").read_text(encoding="utf-8"))
    return SimpleNamespace(**meta)


def build(setting):
    """The run's model with its saved weights, in eval mode."""
    cfg = run_config(setting)
    cfg.is_training = 0  # do not search the results folder for frozen branches: the checkpoint holds them
    cfg.results_root, cfg.checkpoints = str(REPO / "results"), str(REPO / "checkpoints")
    with contextlib.redirect_stdout(io.StringIO()):
        model = model_class(cfg.model)(cfg)
    state = torch.load(REPO / "checkpoints" / setting / "checkpoint.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


_DATA_CACHE = {}


def dataset(cfg, flag, train_part=None):
    """The split exactly as the run saw it. train_part overrides the config (all, first_half, second_half)."""
    part = train_part if train_part is not None else getattr(cfg, "train_part", "all")
    key = (cfg.root_path, cfg.data_path, cfg.features, cfg.target, cfg.seq_len, cfg.pred_len, flag, part)
    if key not in _DATA_CACHE:
        args = SimpleNamespace(**vars(cfg))
        args.train_part, args.train_fraction = part, 1.0
        _DATA_CACHE[key] = Dataset_Custom(args, args.root_path, flag=flag, size=[cfg.seq_len, cfg.label_len, cfg.pred_len],
                                          features=cfg.features, data_path=cfg.data_path, target=cfg.target,
                                          timeenc=1, freq=cfg.freq)
    return _DATA_CACHE[key]


def windows(ds):
    """All windows of a split in order: x [N, L, C] and y [N, H, C] in the loader's standardised scale."""
    n = ds.base_length
    xs = np.stack([ds.data_x[i:i + ds.seq_len] for i in range(n)])
    ys = np.stack([ds.data_y[i + ds.seq_len:i + ds.seq_len + ds.pred_len] for i in range(n)])
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32)


@torch.no_grad()
def inspect(model, x):
    out = model.inspect(x)
    return {k: v.numpy() for k, v in out.items()}
