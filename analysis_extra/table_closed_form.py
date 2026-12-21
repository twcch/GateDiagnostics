"""Table 12 of the manuscript: closed-form scalar gates (Eq. 5) computed on different rows, and what they do to the test error.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from scipy import stats
from common import *

m = pd.read_pickle(CACHE / "moments.pkl")
df = load_index()


def gstar(B, C):
    return np.clip(B / C, 0, 1)


def mse(A, B, C, g):
    return A - 2 * B * g + C * g * g


def versus_average(frame, weight):
    """Test MSE with the given weight relative to the plain average of the two branches."""
    logr = np.log(mse(frame.A_test, frame.B_test, frame.C_test, weight) / mse(frame.A_test, frame.B_test, frame.C_test, 0.5))
    per_asset = logr.groupby(frame.data).mean()
    s = summarize(per_asset)
    s["p"] = float(stats.ttest_1samp(per_asset, 0).pvalue)
    return s


rows = []
# (A) branches trained on one half of the training rows
for pair in PAIRS:
    for H, bp in [(1, "first_half"), (5, "first_half"), (5, "second_half"), (22, "first_half")]:
        f = m[(m.des == "half") & (m.branch_part == bp) & (m.pair == pair) & (m.H == H)].reset_index(drop=True)
        assert len(f) == 45, len(f)
        other = "second_half" if bp == "first_half" else "first_half"
        setting = f"H{H}" + (" swapped" if bp == "second_half" else "")
        g = df[(df.des == "half") & (df.model == f"{pair}-Frozen-ScalarGate") & (df.H == H) & (df.branch_part == bp)]
        for name, split in [("seen", bp), ("unseen", other), ("validation", "val"), ("test", "test")]:
            w = gstar(f[f"B_{split}"], f[f"C_{split}"])
            rec = {"block": "half", "pair": pair, "setting": setting, "rows": name, "weight": float(w.mean()), **versus_average(f, w)}
            if name in ("seen", "unseen"):
                gg = g[(g.train_part == bp) == (name == "seen")]
                assert len(gg) == 45
                rec.update({"trained_gate": float(gg.gate_mean.mean()), "trained_best_epoch": float(gg.best_epoch.mean()),
                            "trained_epochs": float(gg.epochs.mean()), "share_best_epoch_1": float((gg.best_epoch == 1).mean())})
                # share of runs whose selected gate lies above the closed-form weight of the validation rows
                both = f.merge(gg[["data", "seed", "gate_mean"]], on=["data", "seed"])
                assert len(both) == 45
                rec["share_gate_above_validation"] = float((both.gate_mean > gstar(both.B_val, both.C_val)).mean())
            rows.append(rec)
# (B) branches trained on all training rows
for pair in PAIRS:
    for H in HORIZONS:
        f = m[(m.des == "vol") & (m.pair == pair) & (m.H == H)].reset_index(drop=True)
        assert len(f) == 45, len(f)
        g = df[(df.des == "vol") & (df.model == f"{pair}-Frozen-ScalarGate") & (df.H == H)]
        assert len(g) == 45
        f = f.merge(g[["data", "seed", "gate_mean", "best_epoch", "epochs"]], on=["data", "seed"])
        for name, split in [("train", "train_all"), ("validation", "val"), ("test", "test")]:
            w = gstar(f[f"B_{split}"], f[f"C_{split}"])
            rows.append({"block": "full", "pair": pair, "setting": f"H{H}", "rows": name, "weight": float(w.mean()), **versus_average(f, w)})
        rows.append({"block": "full", "pair": pair, "setting": f"H{H}", "rows": "trained", "weight": float(f.gate_mean.mean()),
                     **versus_average(f, f.gate_mean), "trained_best_epoch": float(f.best_epoch.mean()), "trained_epochs": float(f.epochs.mean()),
                     "share_best_epoch_1": float((f.best_epoch == 1).mean())})
out = pd.DataFrame(rows)
out.to_csv(OUT / "table_closed_form_gate.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(out.round(3).to_string())
# unseen against seen with closed-form weights (paired, per asset)
print("\nclosed form: unseen against seen rows (paired log ratio of test MSE)")
for pair in PAIRS:
    for H, bp in [(1, "first_half"), (5, "first_half"), (5, "second_half"), (22, "first_half")]:
        f = m[(m.des == "half") & (m.branch_part == bp) & (m.pair == pair) & (m.H == H)].reset_index(drop=True)
        other = "second_half" if bp == "first_half" else "first_half"
        ws, wu = gstar(f[f"B_{bp}"], f[f"C_{bp}"]), gstar(f[f"B_{other}"], f[f"C_{other}"])
        logr = np.log(mse(f.A_test, f.B_test, f.C_test, wu) / mse(f.A_test, f.B_test, f.C_test, ws))
        s = summarize(logr.groupby(f.data).mean())
        print(pair, H, bp, {k: round(v, 3) for k, v in s.items()})
