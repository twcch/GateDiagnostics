"""Step 1. Index every finished run: one row per run with the configuration keys that vary, metrics and gate statistics.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import json, os, time
import pandas as pd
from common import CACHE, REPO

OUT = CACHE / "index.pkl"

rows = []
t0 = time.time()
names = sorted(os.listdir(REPO / "results"))
for i, name in enumerate(names):
    path = REPO / "results" / name / "result.json"
    if not path.is_file():
        continue
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
    c, d = r["config"], r["details"]
    diag = d.get("model_diagnostics") or {}
    hist = d.get("training_history") or []
    rows.append({
        "setting": name, "status": r["status"], "model": c["model"], "data": c["data_path"][:-4],
        "root": c["root_path"], "des": c["des"], "target": c["target"], "features": c["features"],
        "H": c["pred_len"], "seed": c["rand_seed"], "lr": c["learning_rate"],
        "train_fraction": c.get("train_fraction", 1.0), "train_part": c.get("train_part", "all"),
        "branch_part": c.get("branch_part", "all"), "train_epochs": c["train_epochs"],
        "mse": r["metrics"]["mse"], "mae": r["metrics"]["mae"],
        "mse_norm": (d.get("metrics_normalized") or {}).get("mse"),
        "gate_mean": diag.get("gate_mean"), "gate_std": diag.get("gate_std"),
        "gate_min": diag.get("gate_min"), "gate_max": diag.get("gate_max"),
        "frozen": diag.get("frozen_branches"),
        "best_epoch": d.get("best_epoch"), "epochs": d.get("epochs_trained"),
        "best_val": d.get("best_selection_metric"),
        "train_time": d.get("train_time_s"), "params": d.get("params"), "trainable": d.get("trainable_params"),
        "n": d.get("num_samples"),
        "hist_train": [h["train_loss"] for h in hist], "hist_val": [h["validation"] for h in hist],
        "hist_lr": [h["lr"] for h in hist],
        "started": r.get("attempt_id"),
    })
    if i % 2000 == 0:
        print(i, len(names), round(time.time() - t0, 1), flush=True)
df = pd.DataFrame(rows)
df.to_pickle(OUT)
print(len(df), "rows ->", OUT, round(time.time() - t0, 1), "s")
print(df.groupby(["des"]).size())
