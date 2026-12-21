"""Numbers quoted with Figure 4 of the manuscript (joint training, DLinear + LSTM-Transformer): output scale and effective share.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from scipy import stats
from common import *

e = pd.read_pickle(CACHE / "effective.pkl")
key = ["data", "H", "seed"]
ref = e[e.model == "DeRe-Sum"].set_index(key)[["sd_f1", "sd_f2", "share2", "sd_total"]].add_suffix("_sum")
e = e.join(ref, on=key)
e["rel_f1"] = e.sd_f1 / e.sd_f1_sum; e["rel_f2"] = e.sd_f2 / e.sd_f2_sum
e["rel_c1"] = e.sd_c1 / e.sd_f1_sum; e["rel_c2"] = e.sd_c2 / e.sd_f2_sum
e["need_f2"] = 1 / e.w2; e["need_f1"] = 1 / e.w1
e["rel_total"] = e.sd_total / e.sd_total_sum
NAMES = {"DeRe-Sum": "Sum", "DeRe-Average": "Average (fixed 0.5)", "DeRe-Fixed-g012": "Fixed 0.119", "DeRe-ScalarGate-g012-lr1": "start 0.119, x1",
         "DeRe-ScalarGate": "start 0.5, x1", "DeRe-ScalarGate-g088-lr1": "start 0.881, x1", "DeRe-ScalarGate-g012-lr100": "start 0.119, x100",
         "DeRe-ScalarGate-g050-lr100": "start 0.5, x100", "DeRe-ScalarGate-g088-lr100": "start 0.881, x100",
         "DeRe-AddGate-g012-lr1": "additive 0.12, x1", "DeRe-AddGate-g100-lr1": "additive 1.0, x1"}
# one value per asset-horizon combination (mean over seeds; geometric mean for ratios)
for c in ["rel_f1", "rel_f2", "rel_c1", "rel_c2", "need_f1", "need_f2", "rel_total"]:
    e["log_" + c] = np.log(e[c])
combo = e.groupby(["model", "data", "H"]).agg(gate=("w2", "mean"), share2=("share2", "mean"),
                                              **{c: ("log_" + c, "mean") for c in ["rel_f1", "rel_f2", "rel_c1", "rel_c2", "need_f1", "need_f2", "rel_total"]}).reset_index()
for c in ["rel_f1", "rel_f2", "rel_c1", "rel_c2", "need_f1", "need_f2", "rel_total"]:
    combo[c] = np.exp(combo[c])
pd.set_option("display.width", 250)
summary = combo.groupby("model").agg(gate_mean=("gate", "mean"), share_mean=("share2", "mean"), share_median=("share2", "median"),
                                     share_min=("share2", "min"), share_max=("share2", "max"),
                                     f2_median=("rel_f2", "median"), need_f2_median=("need_f2", "median"), c2_median=("rel_c2", "median"),
                                     f1_median=("rel_f1", "median"), need_f1_median=("need_f1", "median"), c1_median=("rel_c1", "median"),
                                     total_median=("rel_total", "median"))
summary.index = [NAMES[i] for i in summary.index]
print(summary.loc[list(NAMES.values())].round(3).to_string())
summary.loc[list(NAMES.values())].to_csv(OUT / "table_branch_scale_summary.csv")
# spread across the three starts within a combination (base learning rate and x100)
for tag, models in [("x1", ["DeRe-ScalarGate-g012-lr1", "DeRe-ScalarGate", "DeRe-ScalarGate-g088-lr1"]),
                    ("x100", ["DeRe-ScalarGate-g012-lr100", "DeRe-ScalarGate-g050-lr100", "DeRe-ScalarGate-g088-lr100"])]:
    w = combo[combo.model.isin(models)].pivot_table(index=["data", "H"], columns="model", values=["gate", "share2"])
    print(tag, "| range of the gate across starts, median over 27:", round((w["gate"].max(axis=1) - w["gate"].min(axis=1)).median(), 3),
          "| range of the share:", round((w["share2"].max(axis=1) - w["share2"].min(axis=1)).median(), 3),
          "| combos where share rises with the start:", int(((w["share2"][models[0]] < w["share2"][models[1]]) & (w["share2"][models[1]] < w["share2"][models[2]])).sum()))
# trainable start 0.119 against the fixed 0.119
a = combo[combo.model == "DeRe-ScalarGate-g012-lr1"].set_index(["data", "H"]); b = combo[combo.model == "DeRe-Fixed-g012"].set_index(["data", "H"])
print("trainable 0.119 vs fixed 0.119: share", a.share2.mean().round(3), b.share2.mean().round(3), "| f2 ratio median", a.rel_f2.median().round(2), b.rel_f2.median().round(2),
      "| correlation of shares across combos", np.corrcoef(a.share2, b.share2.loc[a.index])[0, 1].round(3))
# rank correlation between gate and share over all 6 x 27 points
six = combo[combo.model.str.contains("ScalarGate")]
print("Spearman(gate, share) over", len(six), "points:", stats.spearmanr(six.gate, six.share2).statistic.round(3))
print("Sum share: mean", combo[combo.model == "DeRe-Sum"].share2.mean().round(3), "median", combo[combo.model == "DeRe-Sum"].share2.median().round(3),
      "min/max", combo[combo.model == "DeRe-Sum"].share2.min().round(3), combo[combo.model == "DeRe-Sum"].share2.max().round(3))
