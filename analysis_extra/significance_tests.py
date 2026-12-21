"""Step 5. Robustness of the significance statements: exact Wilcoxon signed-rank tests, multiplicity corrections, MAE.

Families: (1) unseen against seen rows, Table 10 of the manuscript (48 comparisons + 4 Pool6);
(2) gates against the reference of their training mode, Table 6 (54 comparisons).
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import itertools
import numpy as np, pandas as pd
from scipy import stats
from common import *

df = load_index()


def exact_wilcoxon(x):
    x = np.asarray(x, float)
    x = x[x != 0]
    return float(stats.wilcoxon(x, alternative="two-sided", method="exact").pvalue) if len(x) else np.nan


def t_p(x):
    x = np.asarray(x, float)
    return float(stats.ttest_1samp(x, 0).pvalue)


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1, running)
    return adj


def bh(p):
    p = np.asarray(p); order = np.argsort(p)[::-1]; m = len(p)
    adj = np.empty(m); running = 1
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, p[i] * m / rank); adj[i] = running
    return adj


def compare(a, b, value):
    per_asset = asset_log_ratio(a, b, value)
    s = summarize(per_asset)
    return {**s, "p_t": t_p(per_asset), "p_w": exact_wilcoxon(per_asset), "sign": int(np.sign(per_asset.mean()))}


# ---- family 1: seen against unseen rows ----
half = df[df.des == "half"]
rows = []
for value in ["mse", "mae"]:
    for pair in ["DeRe", "HARGRU", "CoarseFine", "Pool6"]:
        rules = ["Frozen-MoE"] if pair == "Pool6" else ["Frozen-ScalarGate", "Frozen-Linear", "Frozen-VolGate", "Frozen-WindowGate"]
        for rule in rules:
            for H, bp in [(1, "first_half"), (5, "first_half"), (5, "second_half"), (22, "first_half")]:
                sub = select(half, model=f"{pair}-{rule}", H=H, branch_part=bp)
                seen, unseen = sub[sub.train_part == bp], sub[sub.train_part != bp]
                rows.append({"value": value, "pair": pair, "rule": rule, "setting": f"H{H}" + (" swapped" if bp == "second_half" else ""),
                             **compare(unseen, seen, value)})
f1 = pd.DataFrame(rows)
f1.to_pickle(CACHE / "stats_family1.pkl")

# ---- family 2: gates against the reference of their training mode ----
vol = df[df.des == "vol"]
rows = []
for value in ["mse", "mae"]:
    for pair in ["DeRe", "HARGRU", "CoarseFine"]:
        for H in HORIZONS:
            sub = select(vol, H=H)
            for mode, ref, rules in [("joint", "Sum", ["ScalarGate", "VolGate", "WindowGate", "Residual"]),
                                     ("frozen", "Frozen-Average", ["Frozen-ScalarGate", "Frozen-VolGate", "Frozen-WindowGate", "Frozen-Linear"])]:
                for rule in rules:
                    rows.append({"value": value, "pair": pair, "H": H, "mode": mode, "rule": rule,
                                 **compare(select(sub, model=f"{pair}-{rule}"), select(sub, model=f"{pair}-{ref}"), value)})
f2 = pd.DataFrame(rows)
f2.to_pickle(CACHE / "stats_family2.pkl")

for value in ["mse", "mae"]:
    a = f1[(f1.value == value) & (f1.pair != "Pool6")].copy()
    a["holm"] = holm(a.p_t.values); a["bh"] = bh(a.p_t.values); a["bh_w"] = bh(a.p_w.values)
    print(f"\n== {value}: unseen against seen rows, 48 comparisons ==")
    print("unseen lower:", int((a.pct < 0).sum()), "| t-test p<.05:", int(((a.p_t < .05) & (a.pct < 0)).sum()), "better,", int(((a.p_t < .05) & (a.pct > 0)).sum()), "worse",
          "| Wilcoxon p<.05:", int(((a.p_w < .05) & (a.pct < 0)).sum()), "better,", int(((a.p_w < .05) & (a.pct > 0)).sum()), "worse",
          "| Holm<.05:", int(((a.holm < .05) & (a.pct < 0)).sum()), "| BH<.05:", int(((a.bh < .05) & (a.pct < 0)).sum()), "better,", int(((a.bh < .05) & (a.pct > 0)).sum()), "worse",
          "| BH on Wilcoxon:", int(((a.bh_w < .05) & (a.pct < 0)).sum()))
    print(a.groupby("pair").apply(lambda g: pd.Series({"lower": int((g.pct < 0).sum()), "t05": int(((g.p_t < .05) & (g.pct < 0)).sum()),
                                                        "w05": int(((g.p_w < .05) & (g.pct < 0)).sum()), "holm": int(((g.holm < .05) & (g.pct < 0)).sum()),
                                                        "bh": int(((g.bh < .05) & (g.pct < 0)).sum()), "worse_t": int(((g.p_t < .05) & (g.pct > 0)).sum()),
                                                        "worse_bh": int(((g.bh < .05) & (g.pct > 0)).sum())}), include_groups=False).to_string())
    p6 = f1[(f1.value == value) & (f1.pair == "Pool6")]
    print("Pool6:", p6[["setting", "pct", "t", "p_t", "p_w"]].round(4).to_string())
    b = f2[(f2.value == value) & (f2.rule.str.contains("Gate"))].copy()
    b["holm"] = holm(b.p_t.values); b["bh"] = bh(b.p_t.values)
    print(f"\n== {value}: gates against Sum / Average, 54 comparisons ==")
    for mode in ["joint", "frozen"]:
        g = b[b["mode"] == mode]
        print(mode, "| lower:", int((g.pct < 0).sum()), "| t better:", int(((g.p_t < .05) & (g.pct < 0)).sum()), "worse:", int(((g.p_t < .05) & (g.pct > 0)).sum()),
              "| Wilcoxon better:", int(((g.p_w < .05) & (g.pct < 0)).sum()), "worse:", int(((g.p_w < .05) & (g.pct > 0)).sum()),
              "| Holm better:", int(((g.holm < .05) & (g.pct < 0)).sum()), "worse:", int(((g.holm < .05) & (g.pct > 0)).sum()),
              "| BH better:", int(((g.bh < .05) & (g.pct < 0)).sum()), "worse:", int(((g.bh < .05) & (g.pct > 0)).sum()))
