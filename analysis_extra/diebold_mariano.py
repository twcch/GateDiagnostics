"""Step 6. Diebold-Mariano tests on the test-period loss differentials.

Per asset: squared errors averaged over the forecast steps and the five seeds, Newey-West (Bartlett) variance with
autocovariances up to lag H + 5 (the 7-day rolling target and the H-step horizon make neighbouring forecasts overlap).
Panel: the same statistic on the cross-asset average of the scaled differentials by date (Driscoll-Kraay), which
allows for dependence between assets on the same day.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from scipy import stats
from common import *

df = load_index()
L = 30
_dates = {}


def test_dates(data, H, root="volatility"):
    key = (data, H, root)
    if key not in _dates:
        frame = pd.read_csv(REPO / "dataset" / root / f"{data}.csv", usecols=["date"])
        n = len(frame); n_train, n_test = int(n * .7), int(n * .2)
        b1 = n - n_test
        n_samples = n_test - H + 1
        _dates[key] = pd.to_datetime(frame.date.iloc[b1:b1 + n_samples]).to_numpy()
    return _dates[key]


_err = {}


def sq_err(setting):
    if setting not in _err:
        p = np.load(REPO / "results" / setting / "pred.npy"); t = np.load(REPO / "results" / setting / "true.npy")
        _err[setting] = ((p - t) ** 2).mean(axis=(1, 2))
    return _err[setting]


def mean_loss(frame):
    """Squared error per test sample, averaged over the seeds of one asset."""
    return np.mean([sq_err(s) for s in frame.sort_values("seed").setting], axis=0)


def nw_t(d, bandwidth):
    d = np.asarray(d, float); n = len(d); u = d - d.mean()
    var = (u ** 2).sum() / n
    for k in range(1, bandwidth):
        var += 2 * (1 - k / bandwidth) * (u[k:] * u[:-k]).sum() / n
    return d.mean() / np.sqrt(var / n) if var > 0 else np.nan


def dm_family(pairs_of_frames, H, root="volatility"):
    """pairs_of_frames: {asset: (frame_a, frame_b)}; negative statistics favour a."""
    out, panel = {}, []
    for data, (a, b) in pairs_of_frames.items():
        la, lb = mean_loss(a), mean_loss(b)
        d = la - lb
        out[data] = nw_t(d, H + 6)
        panel.append(pd.Series(d / lb.mean(), index=test_dates(data, H, root)))
    wide = pd.concat(panel, axis=1)
    avg = wide.mean(axis=1, skipna=True).sort_index()
    return out, nw_t(avg.to_numpy(), H + 6), len(avg)


rows = []
half = df[df.des == "half"]
for pair in ["DeRe", "HARGRU", "CoarseFine", "Pool6"]:
    rules = ["Frozen-MoE"] if pair == "Pool6" else ["Frozen-ScalarGate", "Frozen-Linear", "Frozen-VolGate", "Frozen-WindowGate"]
    for rule in rules:
        for H, bp in [(1, "first_half"), (5, "first_half"), (5, "second_half"), (22, "first_half")]:
            sub = select(half, model=f"{pair}-{rule}", H=H, branch_part=bp)
            frames = {data: (g[g.train_part != bp], g[g.train_part == bp]) for data, g in sub.groupby("data")}
            per_asset, panel_t, n_dates = dm_family(frames, H)
            t = np.array(list(per_asset.values()))
            rows.append({"family": "unseen_vs_seen", "pair": pair, "rule": rule, "setting": f"H{H}" + (" swapped" if bp == "second_half" else ""),
                         "dm_better": int((t < -1.96).sum()), "dm_worse": int((t > 1.96).sum()), "dm_neg": int((t < 0).sum()),
                         "panel_t": panel_t, "n_dates": n_dates})
vol = df[df.des == "vol"]
for pair in ["DeRe", "HARGRU", "CoarseFine"]:
    for H in HORIZONS:
        sub = select(vol, H=H)
        for mode, ref, rules in [("joint", "Sum", ["ScalarGate", "VolGate", "WindowGate"]),
                                 ("frozen", "Frozen-Average", ["Frozen-ScalarGate", "Frozen-VolGate", "Frozen-WindowGate"])]:
            for rule in rules:
                a, b = select(sub, model=f"{pair}-{rule}"), select(sub, model=f"{pair}-{ref}")
                frames = {data: (a[a.data == data], b[b.data == data]) for data in ASSETS}
                per_asset, panel_t, n_dates = dm_family(frames, H)
                t = np.array(list(per_asset.values()))
                rows.append({"family": f"gate_vs_ref_{mode}", "pair": pair, "rule": rule, "setting": f"H{H}",
                             "dm_better": int((t < -1.96).sum()), "dm_worse": int((t > 1.96).sum()), "dm_neg": int((t < 0).sum()),
                             "panel_t": panel_t, "n_dates": n_dates})
out = pd.DataFrame(rows)
out.to_pickle(CACHE / "dm.pkl")
pd.set_option("display.width", 200)
print(out.round(2).to_string())
u = out[(out.family == "unseen_vs_seen") & (out.pair != "Pool6")]
print("\nunseen vs seen: panel |t|>1.96 favouring unseen:", int((u.panel_t < -1.96).sum()), "of", len(u), "| favouring seen:", int((u.panel_t > 1.96).sum()))
print(u.groupby("pair").apply(lambda g: pd.Series({"panel_better": int((g.panel_t < -1.96).sum()), "panel_worse": int((g.panel_t > 1.96).sum()),
      "asset_tests_better": int(g.dm_better.sum()), "asset_tests_worse": int(g.dm_worse.sum()), "asset_tests": 9 * len(g)}), include_groups=False).to_string())
for fam in ["gate_vs_ref_joint", "gate_vs_ref_frozen"]:
    g = out[out.family == fam]
    print(fam, "| panel better:", int((g.panel_t < -1.96).sum()), "worse:", int((g.panel_t > 1.96).sum()), "of", len(g),
          "| asset-level better:", int(g.dm_better.sum()), "worse:", int(g.dm_worse.sum()), "of", 9 * len(g))
