"""Check that models rebuilt from the checkpoints reproduce the errors stored by the runs.

1. Every jointly trained model behind Figure 4: test MSE recomputed from the rebuilt model against the stored one.
2. Every two-stage scalar gate and Average run behind Figure 6 and Table 12: the quadratic of Eq. (5), built from
   the cached branch forecasts and evaluated at the run's gate (or at 0.5), against the stored test MSE.
Differences come from running on a CPU instead of the GPU used for training.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np
import pandas as pd
import torch
from common import *
import modelio

torch.set_num_threads(4)
df = load_index()

MODELS = ["DeRe-Sum", "DeRe-Average", "DeRe-Fixed-g012", "DeRe-ScalarGate-g012-lr1", "DeRe-ScalarGate",
          "DeRe-ScalarGate-g088-lr1", "DeRe-ScalarGate-g012-lr100", "DeRe-ScalarGate-g050-lr100",
          "DeRe-ScalarGate-g088-lr100", "DeRe-AddGate-g012-lr1", "DeRe-AddGate-g100-lr1"]
runs = df[(df.des == "vol") & df.model.isin(MODELS)]
rel = []
for row in runs.itertuples():
    model, cfg = modelio.build(row.setting)
    ds = modelio.dataset(cfg, "test")
    x, y = modelio.windows(ds)
    out = modelio.inspect(model, x)
    pred = ds.inverse_transform_target(out["output"][:, :, -1:])
    true = ds.inverse_transform_target(y.numpy()[:, :, -1:])
    rel.append(abs(float(((pred - true) ** 2).mean()) / row.mse - 1))
rel = np.array(rel)
print(f"jointly trained models: {len(rel)} runs | largest relative difference of the test MSE {rel.max():.2e} | median {np.median(rel):.2e}")

m = pd.read_pickle(CACHE / "moments.pkl")


def quadratic(frame, g):
    return frame.A_test - 2 * frame.B_test * g + frame.C_test * g * g


for des in ["vol", "half"]:
    on = ["pair", "data", "H", "seed"] + (["branch_part"] if des == "half" else [])
    for rule in ["Frozen-ScalarGate", "Frozen-Average"]:
        fz = df[(df.des == des) & df.model.str.endswith(rule) & ~df.model.str.startswith("Pool6")].copy()
        fz["pair"] = fz.model.str.split("-").str[0]
        v = fz.merge(m[m.des == des], on=on, how="left")
        assert v.A_test.notna().all()
        gate = v.gate_mean if rule == "Frozen-ScalarGate" else 0.5
        diff = (quadratic(v, gate) / v.mse_norm - 1).abs()
        print(f"{des:4s} {rule:18s}: {len(v)} runs | largest relative difference {diff.max():.2e} | median {diff.median():.2e}")
