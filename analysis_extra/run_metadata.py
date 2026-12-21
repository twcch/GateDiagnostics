"""Versions, code versions and training time recorded by the runs (Section 4.4 of the manuscript)."""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import json

import numpy as np
import pandas as pd
from common import *

df = load_index().reset_index(drop=True)
rows = []
for s in df.setting:
    m = json.loads((REPO / "results" / s / "metadata.json").read_text())
    rows.append((m["started_at"], m["finished_at"], m.get("device"), m["python"].split()[0], m["source_hash"][:12],
                 (m.get("versions") or {}).get("torch")))
meta = pd.DataFrame(rows, columns=["start", "end", "device", "python", "source", "torch"])
meta["start"] = pd.to_datetime(meta.start)
meta["end"] = pd.to_datetime(meta.end)
print("device:", meta.device.value_counts().to_dict(), "| python:", meta.python.value_counts().to_dict(),
      "| torch:", meta.torch.value_counts().to_dict())

# code version (hash of the repository's .py files) by experiment
meta["des"] = df.des.values
print("\ncode version by experiment:")
print(meta.groupby(["source", "des"]).size().to_string())
for source, g in meta.groupby("source"):
    print(source, "| runs", len(g), "| first start", g.start.min(), "| last end", g.end.max())

# training time
print("\ntraining time recorded by the runs: total hours", round(df.train_time.sum() / 3600, 2),
      "| median seconds", round(df.train_time.median(), 1), "| mean seconds", round(df.train_time.mean(), 1))
span = (meta.end.max() - meta.start.min()).total_seconds()
intervals = meta[["start", "end"]].sort_values("start").to_numpy()
active, (cur_start, cur_end) = 0.0, intervals[0]
for start, end in intervals[1:]:
    if start <= cur_end:
        cur_end = max(cur_end, end)
    else:
        active += (cur_end - cur_start) / np.timedelta64(1, "s")
        cur_start, cur_end = start, end
active += (cur_end - cur_start) / np.timedelta64(1, "s")
print("first start", meta.start.min(), "| last end", meta.end.max(), "| span hours", round(span / 3600, 2),
      "| hours with at least one run", round(active / 3600, 2))
print("mean number of runs at the same time: over the span", round(df.train_time.sum() / span, 1),
      "| while running", round(df.train_time.sum() / active, 1))
