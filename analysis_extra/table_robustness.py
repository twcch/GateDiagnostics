"""Table 15 of the manuscript: do the significance statements survive other tests, multiplicity corrections and another error measure?
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from common import *

f1 = pd.read_pickle(CACHE / "stats_family1.pkl"); f2 = pd.read_pickle(CACHE / "stats_family2.pkl"); dm = pd.read_pickle(CACHE / "dm.pkl")


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1, running)
    return adj


def bh(p):
    p = np.asarray(p); order = np.argsort(p)[::-1]; m = len(p); adj = np.empty(m); running = 1
    for k, i in enumerate(order):
        running = min(running, p[i] * m / (m - k)); adj[i] = running
    return adj


def counts(g, col):
    return f"{int(((g[col] < .05) & (g.pct < 0)).sum())}/{int(((g[col] < .05) & (g.pct > 0)).sum())}"


rows = []
a = f1[(f1.value == "mse") & (f1.pair != "Pool6")].copy(); a["holm"] = holm(a.p_t.values); a["bh"] = bh(a.p_t.values)
am = f1[(f1.value == "mae") & (f1.pair != "Pool6")].copy()
d1 = dm[(dm.family == "unseen_vs_seen") & (dm.pair != "Pool6")]
for label, sel in [("DeRe", "DeRe"), ("HARGRU", "HARGRU"), ("CoarseFine", "CoarseFine"), ("all", None)]:
    g = a if sel is None else a[a.pair == sel]; gm = am if sel is None else am[am.pair == sel]; gd = d1 if sel is None else d1[d1.pair == sel]
    rows.append({"family": "unseen vs seen", "group": label, "n": len(g), "mse_lower": int((g.pct < 0).sum()), "t": counts(g, "p_t"), "wilcoxon": counts(g, "p_w"),
                 "holm": counts(g, "holm"), "bh": counts(g, "bh"),
                 "dm_panel": f"{int((gd.panel_t < -1.96).sum())}/{int((gd.panel_t > 1.96).sum())}",
                 "dm_asset": f"{int(gd.dm_better.sum())}/{int(gd.dm_worse.sum())}", "dm_asset_n": 9 * len(gd),
                 "mae_lower": int((gm.pct < 0).sum()), "mae_t": counts(gm, "p_t")})
b = f2[(f2.value == "mse") & f2.rule.str.contains("Gate")].copy(); b["holm"] = holm(b.p_t.values); b["bh"] = bh(b.p_t.values)
bm = f2[(f2.value == "mae") & f2.rule.str.contains("Gate")].copy()
for mode in ["joint", "frozen"]:
    g = b[b["mode"] == mode]; gm = bm[bm["mode"] == mode]; gd = dm[dm.family == f"gate_vs_ref_{mode}"]
    rows.append({"family": "gate vs reference", "group": mode, "n": len(g), "mse_lower": int((g.pct < 0).sum()), "t": counts(g, "p_t"), "wilcoxon": counts(g, "p_w"),
                 "holm": counts(g, "holm"), "bh": counts(g, "bh"),
                 "dm_panel": f"{int((gd.panel_t < -1.96).sum())}/{int((gd.panel_t > 1.96).sum())}",
                 "dm_asset": f"{int(gd.dm_better.sum())}/{int(gd.dm_worse.sum())}", "dm_asset_n": 9 * len(gd),
                 "mae_lower": int((gm.pct < 0).sum()), "mae_t": counts(gm, "p_t")})
out = pd.DataFrame(rows)
out.to_csv(OUT / "table_significance_robustness.csv", index=False)
pd.set_option("display.width", 250)
print(out.to_string())
print("\nt-test critical p: uses p<.05 two-sided with df 8; check equals |t|>2.306:",
      int(((a.t.abs() > 2.306) != (a.p_t < .05)).sum()), int(((b.t.abs() > 2.306) != (b.p_t < .05)).sum()))
# details quoted in the text
print("\nDeRe unseen vs seen, panel DM t by rule/setting:")
print(d1[d1.pair == "DeRe"][["rule", "setting", "dm_better", "dm_worse", "panel_t"]].round(2).to_string())
print("panel t range DeRe:", d1[d1.pair == "DeRe"].panel_t.min().round(2), d1[d1.pair == "DeRe"].panel_t.max().round(2))
print("the comparison where seen is significantly better:")
print(a[(a.p_t < .05) & (a.pct > 0)][["pair", "rule", "setting", "pct", "t", "p_t", "p_w", "holm", "bh"]].round(4).to_string())
print(d1[d1.panel_t > 1.96][["pair", "rule", "setting", "panel_t", "dm_better", "dm_worse"]].round(2).to_string())
p6 = f1[(f1.value == "mse") & (f1.pair == "Pool6")]; p6d = dm[(dm.family == "unseen_vs_seen") & (dm.pair == "Pool6")]
print("Pool6:", p6[["setting", "pct", "t", "p_t", "p_w"]].round(4).to_string()); print(p6d[["setting", "panel_t", "dm_better", "dm_worse"]].round(2).to_string())
print("\nexact Wilcoxon: smallest attainable two-sided p with 9 assets:", 2 / 2 ** 9)
print("\njoint gates significantly better (t):"); print(b[(b["mode"] == "joint") & (b.p_t < .05) & (b.pct < 0)][["pair", "H", "rule", "pct", "t", "holm", "bh"]].round(4).to_string())
print("joint gates worse after Holm:"); print(b[(b["mode"] == "joint") & (b.holm < .05) & (b.pct > 0)][["pair", "H", "rule", "pct", "t", "holm"]].round(4).to_string())
print("frozen gates worse after Holm:"); print(b[(b["mode"] == "frozen") & (b.holm < .05) & (b.pct > 0)][["pair", "H", "rule", "pct", "t", "holm"]].round(4).to_string())
print("frozen gates worse (t):"); print(b[(b["mode"] == "frozen") & (b.p_t < .05) & (b.pct > 0)][["pair", "H", "rule", "pct", "t", "holm", "bh"]].round(4).to_string())
print("frozen worse by panel DM:"); print(dm[(dm.family == "gate_vs_ref_frozen") & (dm.panel_t > 1.96)][["pair", "rule", "setting", "panel_t"]].round(2).to_string())
print("joint better by panel DM:"); print(dm[(dm.family == "gate_vs_ref_joint") & (dm.panel_t < -1.96)][["pair", "rule", "setting", "panel_t"]].round(2).to_string())
print("n_dates:", dm.n_dates.min(), dm.n_dates.max())
