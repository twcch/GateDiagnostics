"""Figure 6 of the manuscript: scalar-gate loss as a function of the weight on rows the branches saw, did not see, and test rows.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *
from plotstyle import *

setup()
m = pd.read_pickle(CACHE / "moments.pkl")
df = load_index()
half = m[(m.des == "half") & (m.branch_part == "first_half")]
gates = df[(df.des == "half") & df.model.str.endswith("Frozen-ScalarGate") & (df.branch_part == "first_half")].copy()
gates["pair"] = gates.model.str.split("-").str[0]
gates["rows"] = np.where(gates.train_part == gates.branch_part, "seen", "unseen")
G = np.linspace(0, 1, 201)
SPLITS = {"seen": "first_half", "unseen": "second_half", "test": "test"}


def curve(frame, split):
    """Mean over assets (of the seed means) of log[MSE(g) / MSE(0.5)] on one split, as a percentage change."""
    A, B, C = (frame[f"{k}_{split}"].to_numpy()[:, None] for k in "ABC")
    mse = A - 2 * B * G[None] + C * G[None] ** 2
    ref = A - B + C / 4
    logr = pd.DataFrame(np.log(mse / ref), index=frame.data.to_numpy())
    return 100 * (np.exp(logr.groupby(level=0).mean().mean(axis=0).to_numpy()) - 1)


fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.55), sharex=True)
records = []
for i, H in enumerate([1, 5]):
    for j, pair in enumerate(PAIRS):
        ax = axes[i, j]
        f = half[(half.pair == pair) & (half.H == H)]
        curves = {name: curve(f, split) for name, split in SPLITS.items()}
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.plot(G, curves["seen"], color=ORANGE, lw=1.6, zorder=2)
        ax.plot(G, curves["unseen"], color=BLUE, lw=1.6, zorder=2)
        ax.plot(G, curves["test"], color=INK, lw=1.4, ls=(0, (5, 3)), zorder=3)
        gstar = {name: float(np.clip(f[f"B_{split}"] / f[f"C_{split}"], 0, 1).mean()) for name, split in SPLITS.items()}
        trained = gates[(gates.pair == pair) & (gates.H == H)].groupby("rows").gate_mean.mean()
        test_at = lambda x: float(np.interp(x, G, curves["test"]))
        ax.plot(gstar["seen"], test_at(gstar["seen"]), marker="s", ms=6.5, color=ORANGE, mec="white", mew=0.8, ls="", zorder=5)
        ax.plot(gstar["unseen"], test_at(gstar["unseen"]), marker="o", ms=6.5, color=BLUE, mec="white", mew=0.8, ls="", zorder=5)
        ax.plot(trained["seen"], test_at(trained["seen"]), marker="s", ms=5.5, mfc="white", mec=ORANGE, mew=1.2, ls="", zorder=4)
        ax.plot(trained["unseen"], test_at(trained["unseen"]), marker="o", ms=5.5, mfc="white", mec=BLUE, mew=1.2, ls="", zorder=4)
        lo = min(c.min() for c in curves.values()); hi = max(curves["test"].max(), curves["unseen"].max(), 2)
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        if i == 0:
            ax.set_title(PAIR_LABEL[pair], fontsize=10, pad=14)
        ax.text(0.0, 1.03, rf"$\bf{{({'abcdef'[3 * i + j]})}}$ " + ("1 day" if H == 1 else "5 days"), transform=ax.transAxes, ha="left", va="bottom", fontsize=10)
        if i == 1:
            ax.set_xlabel("Weight on " + {"DeRe": "LSTM-Transformer", "HARGRU": "GRU", "CoarseFine": "Fine"}[pair])
        for name in SPLITS:
            records.append({"pair": pair, "H": H, "rows": name, "closed_form_weight_mean": gstar[name],
                            "curve_minimum_at": float(G[np.argmin(curves[name])]), "curve_minimum_pct": float(curves[name].min()),
                            "test_change_at_closed_form_pct": test_at(gstar[name]),
                            "trained_gate_mean": float(trained[name]) if name in trained.index else np.nan,
                            "test_change_at_trained_pct": test_at(trained[name]) if name in trained.index else np.nan})
for ax in axes[:, 0]:
    ax.set_ylabel("MSE relative to\nplain averaging (%)")
handles = [Line2D([], [], color=ORANGE, lw=1.6, label="Loss on rows seen by the branches"),
           Line2D([], [], color=BLUE, lw=1.6, label="Loss on unseen rows"),
           Line2D([], [], color=INK, lw=1.4, ls=(0, (5, 3)), label="Loss on the test set"),
           Line2D([], [], marker="s", ls="", color=ORANGE, mec="white", ms=6.5, label="Closed-form weight, seen rows"),
           Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=6.5, label="Closed-form weight, unseen rows"),
           Line2D([], [], marker="s", ls="", mfc="white", mec=ORANGE, mew=1.2, ms=5.5, label="Trained gate, seen rows"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.2, ms=5.5, label="Trained gate, unseen rows")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.8, handletextpad=0.6)
fig.subplots_adjust(left=0.095, right=0.985, top=0.915, bottom=0.265, hspace=0.3, wspace=0.26)
save(fig, OUT / "fig_gate_loss")
rec = pd.DataFrame(records)
rec.to_csv(OUT / "fig_gate_loss.csv", index=False)
pd.set_option("display.width", 220)
print(rec.round(3).to_string())
