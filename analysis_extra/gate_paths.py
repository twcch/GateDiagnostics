"""Step 9. Gate paths over the test period: synthetic series by regime, and cross-seed agreement on the real series.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from common import *

df = load_index()
L = 30
syn = df[(df.des == "syn") & (df.train_fraction == 1.0)]
rows = []
store = {}
for s in ["000", "025", "050", "075", "100"]:
    for k in range(1, 6):
        name = f"signal{s}_{k}"
        f = pd.read_csv(REPO / "dataset" / "synthetic" / f"{name}.csv")
        n = len(f); n_test = int(n * .2); b1 = n - n_test
        regime_target = f.regime.to_numpy()[b1:b1 + n_test]          # regime on the forecast date (H = 1)
        regime_last = f.regime.to_numpy()[b1 - 1:b1 - 1 + n_test]     # regime on the last input date
        for rule in ["Frozen-VolGate", "Frozen-WindowGate", "Frozen-ScalarGate"]:
            r = syn[(syn.data == name) & (syn.model == f"CoarseFine-{rule}")].iloc[0]
            g = np.load(REPO / "results" / r.setting / "gate.npy")[:, 0, 0]
            assert len(g) == n_test, (len(g), n_test)
            store[(name, rule)] = g
            rows.append({"signal": int(s) / 100, "series": k, "rule": rule, "mean": g.mean(), "sd": g.std(),
                         "gap_target": g[regime_target == 1].mean() - g[regime_target == 0].mean(),
                         "gap_last": g[regime_last == 1].mean() - g[regime_last == 0].mean(), "mse": r.mse})
        store[(name, "regime")] = regime_target
        store[(name, "y")] = f.y.to_numpy()[b1:b1 + n_test]
t = pd.DataFrame(rows)
print(t.groupby(["signal", "rule"])[["mean", "sd", "gap_target", "gap_last"]].mean().round(3).to_string())
print(t[(t.signal == 1.0) | (t.signal == 0.0)].round(3).to_string())
pd.to_pickle({"table": t, "store": store}, CACHE / "traj_syn.pkl")

# real data: cross-seed agreement of the gate path (two-stage, full training data)
vol = df[df.des == "vol"]
rows = []
real = {}
for pair in PAIRS:
    for rule in ["Frozen-VolGate", "Frozen-WindowGate"]:
        for H in HORIZONS:
            for a in ASSETS:
                sub = select(vol, model=f"{pair}-{rule}", H=H, data=a).sort_values("seed")
                G = np.stack([np.load(REPO / "results" / s / "gate.npy")[:, :, 0].mean(axis=1) for s in sub.setting])  # [seed, N]
                c = np.corrcoef(G)
                iu = np.triu_indices(len(G), 1)
                rows.append({"pair": pair, "rule": rule, "H": H, "data": a, "sd_time": G.std(axis=1).mean(), "sd_seed_mean": G.mean(axis=1).std(ddof=1),
                             "corr_seeds": np.nanmean(c[iu]), "level": G.mean()})
                if H == 1:
                    real[(pair, rule, a)] = G
r = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(r.groupby(["pair", "rule", "H"])[["level", "sd_time", "sd_seed_mean", "corr_seeds"]].mean().round(3).to_string())
print("range of time SD (asset means over seeds):", r.sd_time.min().round(3), r.sd_time.max().round(3))
pd.to_pickle({"table": r, "real": real}, CACHE / "traj_real.pkl")
