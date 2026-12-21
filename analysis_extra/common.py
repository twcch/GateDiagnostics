"""Shared paths and helpers for the additional analyses of the gate study.

These scripts produce Figures 2, 4, 6 and 8 and Tables 4, 7, 12 and 15 of the manuscript, and the numbers quoted
with them; figure, table and section numbers follow article_v4. No model is trained: everything is read from the
finished runs of this repository (results/, checkpoints/, dataset/). run_all.py lists the steps in order.

Paths, all optional environment variables:
    GATES_REPO   the code repository "Optimal-or-Stuck" (default: the folder that holds analysis_extra/)
    GATES_CACHE  intermediate files, about 250 MB (default: a folder in the system's temporary directory)
    GATES_OUT    figures and tables (default: <repository>/analysis/output/gates/extra)

The batch runner (tools/batch_runner.py) recognises finished runs by a hash of every .py file in the repository
(exp/common/runtime.py, source_fingerprint), and the files in this folder count. Adding or editing a .py file here
changes that hash; runs finished under another hash are run again if their sweep is restarted.
"""
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("GATES_REPO", HERE.parent))
if not (REPO / "results").is_dir():
    raise SystemExit(f"Code repository not found at {REPO}; set GATES_REPO to the Optimal-or-Stuck folder.")
CACHE = Path(os.environ.get("GATES_CACHE", Path(tempfile.gettempdir()) / "optimal_or_stuck_extra"))
OUT = Path(os.environ.get("GATES_OUT", REPO / "analysis" / "output" / "gates" / "extra"))
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ASSETS = ["EUR_USD", "USD_JPY", "2330_TW", "2603_TW", "SP500", "SOX", "GOLD", "BRENT", "BTC_USD"]
ASSET_LABEL = {"EUR_USD": "EUR/USD", "USD_JPY": "USD/JPY", "2330_TW": "TSMC", "2603_TW": "Evergreen Marine",
               "SP500": "S&P 500", "SOX": "SOX", "GOLD": "Gold", "BRENT": "Brent", "BTC_USD": "BTC/USD"}
PAIRS = {"DeRe": ("DLinear", "LSTMTransformer"), "HARGRU": ("HAR", "GRU"), "CoarseFine": ("Coarse", "Fine")}
PAIR_LABEL = {"DeRe": "DLinear + LSTM-Transformer", "HARGRU": "HAR + GRU", "CoarseFine": "Coarse + Fine"}
HORIZONS = [1, 5, 22]
SEEDS = [2021, 2022, 2023, 2024, 2025]
T_CRIT_8 = 2.306


def load_index():
    return pd.read_pickle(CACHE / "index.pkl")


def select(df, **where):
    mask = np.ones(len(df), dtype=bool)
    for key, value in where.items():
        mask &= (df[key].isin(value) if isinstance(value, (list, tuple, set)) else df[key] == value).to_numpy()
    return df[mask]


def asset_log_ratio(a, b, value="mse"):
    """Per-asset mean (over seeds) of log(value_a / value_b). a and b: frames with data, seed and the value."""
    merged = a[["data", "seed", value]].merge(b[["data", "seed", value]], on=["data", "seed"], suffixes=("_a", "_b"))
    merged["lr"] = np.log(merged[f"{value}_a"] / merged[f"{value}_b"])
    return merged.groupby("data")["lr"].mean()


def summarize(per_asset):
    """Mean log ratio as a percentage, t statistic over assets, number of assets with a lower error."""
    x = np.asarray(per_asset, dtype=float)
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1) if n > 1 else np.nan
    t = mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
    return {"pct": 100 * (np.exp(mean) - 1), "t": t, "better": int((x < 0).sum()), "n": n}
