"""Figure 4 of the manuscript: joint training, nominal gate against the branches' raw output scale and effective share.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *
from plotstyle import *

setup()
e = pd.read_pickle(CACHE / "effective.pkl")
key = ["data", "H", "seed"]
ref = e[e.model == "DeRe-Sum"].set_index(key)[["sd_f1", "sd_f2", "share2"]].add_suffix("_sum")
e = e.join(ref, on=key)
e["rel_f1"] = e.sd_f1 / e.sd_f1_sum; e["rel_f2"] = e.sd_f2 / e.sd_f2_sum
MODELS = {"DeRe-ScalarGate-g012-lr1": (0.119, 1), "DeRe-ScalarGate": (0.5, 1), "DeRe-ScalarGate-g088-lr1": (0.881, 1),
          "DeRe-ScalarGate-g012-lr100": (0.119, 100), "DeRe-ScalarGate-g050-lr100": (0.5, 100), "DeRe-ScalarGate-g088-lr100": (0.881, 100)}
sub = e[e.model.isin(MODELS)].copy()
sub["start"] = sub.model.map(lambda m: MODELS[m][0]); sub["lr"] = sub.model.map(lambda m: MODELS[m][1])
# one point per asset-horizon combination: geometric mean of the scale ratios and mean share over the five seeds
sub["log_f1"] = np.log(sub.rel_f1); sub["log_f2"] = np.log(sub.rel_f2)
pts = sub.groupby(["model", "start", "lr", "data", "H"]).agg(gate=("w2", "mean"), log_f1=("log_f1", "mean"), log_f2=("log_f2", "mean"),
                                                             share2=("share2", "mean")).reset_index()
pts["rel_f1"] = np.exp(pts.log_f1); pts["rel_f2"] = np.exp(pts.log_f2)
sum_share = e[e.model == "DeRe-Sum"].groupby(["data", "H"]).share2.mean()
print(pts.groupby(["lr", "start"])[["gate", "rel_f1", "rel_f2", "share2"]].median().round(3).to_string())
print("Sum share: median", sum_share.median().round(3), "IQR", sum_share.quantile([.25, .75]).round(3).tolist(), "mean", sum_share.mean().round(3))

fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.05))
ax = axes[0]
g = np.linspace(0.06, 0.94, 200)
ax.plot(g, 1 / g, color=INK, lw=1.2, ls=(0, (5, 3)), zorder=1)
ax.plot(g, 1 / (1 - g), color=INK, lw=1.2, ls=(0, (1.2, 2.2)), zorder=1)
for lr, face in [(1, True), (100, False)]:
    p = pts[pts.lr == lr]
    ax.scatter(p.gate, p.rel_f2, s=17, marker="o", facecolor=BLUE if face else "none", edgecolor=BLUE, linewidth=0.9,
               alpha=0.75 if face else 0.9, zorder=3)
    ax.scatter(p.gate, p.rel_f1, s=17, marker="s", facecolor=ORANGE if face else "none", edgecolor=ORANGE, linewidth=0.9,
               alpha=0.75 if face else 0.9, zorder=3)
ax.axhline(1, color=GRID, lw=0.8, zorder=0)
ax.set_yscale("log"); ax.set_ylim(0.45, 20); ax.set_xlim(0, 1)
ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off()
ax.set_xlabel("Gate value after training")
ax.set_ylabel("Raw branch output scale\nrelative to the Sum model")
panel_title(ax, "a", "Output scale of each branch")
ax.annotate("1/g", xy=(0.085, 1 / 0.085), xytext=(0.15, 14.5), fontsize=9, style="italic", ha="left", va="center")
ax.annotate("1/(1 − g)", xy=(0.93, 1 / 0.07), xytext=(0.70, 14.5), fontsize=9, style="italic", ha="left", va="center")

ax = axes[1]
lo, hi = sum_share.quantile(.25), sum_share.quantile(.75)
ax.axhspan(lo, hi, color="#e6e6e6", lw=0, zorder=0)
ax.axhline(sum_share.median(), color=INK, lw=1.2, ls=(0, (5, 3)), zorder=1)
ax.plot([0, 1], [0, 1], color=MUTED, lw=1.0, ls=(0, (1.2, 2.2)), zorder=1)
for lr, face in [(1, True), (100, False)]:
    p = pts[pts.lr == lr]
    ax.scatter(p.gate, p.share2, s=17, marker="o", facecolor=BLUE if face else "none", edgecolor=BLUE, linewidth=0.9,
               alpha=0.75 if face else 0.9, zorder=3)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("Gate value after training")
ax.set_ylabel("Share of the forecast variation\nfrom LSTM-Transformer")
panel_title(ax, "b", "Effective share of the second branch")
ax.text(0.985, sum_share.median() - 0.035, "Sum model (median, IQR)", ha="right", va="top", fontsize=9)
ax.text(0.20, 0.055, "share = gate value", ha="left", va="center", fontsize=9, color=MUTED)

handles = [Line2D([], [], marker="o", ls="", color=BLUE, markersize=5, label="LSTM-Transformer, base gate learning rate"),
           Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=BLUE, markersize=5, label="LSTM-Transformer, 100 × rate"),
           Line2D([], [], marker="s", ls="", color=ORANGE, markersize=5, label="DLinear, base gate learning rate"),
           Line2D([], [], marker="s", ls="", markerfacecolor="none", markeredgecolor=ORANGE, markersize=5, label="DLinear, 100 × rate"),
           Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="Full compensation, LSTM-Transformer"),
           Line2D([], [], color=INK, lw=1.2, ls=(0, (1.2, 2.2)), label="Full compensation, DLinear")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handletextpad=0.5)
fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.305, wspace=0.3)
save(fig, OUT / "fig_branch_scale")
pts.drop(columns=["log_f1", "log_f2"]).to_csv(OUT / "fig_branch_scale.csv", index=False)
print("ok")
