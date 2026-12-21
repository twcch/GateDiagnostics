"""Step 2. Forecasts of every separately trained branch on all training windows, validation and test (standardised scale).

One .npz per Single-* run of the volatility (des=vol) and seen/unseen (des=half) experiments; rebuilt from the checkpoints.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import time
import numpy as np, torch
from common import *
import modelio

torch.set_num_threads(4)
df = load_index()
runs = df[df.model.str.startswith("Single-") & df.des.isin(["vol", "half"])].sort_values(["des", "data", "H", "seed", "model"])
out_dir = CACHE / "branches"
out_dir.mkdir(exist_ok=True)
t0 = time.time()
for k, row in enumerate(runs.itertuples()):
    target = out_dir / f"{row.setting}.npz"
    if target.exists():
        continue
    model, cfg = modelio.build(row.setting)
    saved = {}
    for split in ["train", "val", "test"]:
        ds = modelio.dataset(cfg, split, train_part="all")
        x, y = modelio.windows(ds)
        with torch.no_grad():
            pred = model(x).numpy()[:, -cfg.pred_len:, -1]
        saved[f"pred_{split}"] = pred.astype(np.float32)
        saved[f"y_{split}"] = y.numpy()[:, :, -1].astype(np.float32)
        if split == "test":
            saved["x_test_raw_target"] = x.numpy()[:, :, -1].astype(np.float32)
    saved["n_train_rows"] = np.array(modelio.dataset(cfg, "train", train_part="all").train_boundary)
    np.savez_compressed(target, **saved)
    if k % 100 == 0:
        print(k, len(runs), round(time.time() - t0, 1), flush=True)
print("done", len(runs), round(time.time() - t0, 1))
