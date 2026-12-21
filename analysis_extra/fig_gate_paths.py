"""Figure 8 of the manuscript: the data-dependent gates over the test period (two-stage training, Coarse + Fine, H = 1).
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *
from plotstyle import *

setup()
df = load_index()
syn = pd.read_pickle(CACHE / "traj_syn.pkl")
table, store = syn["table"], syn["store"]
SERIES = 2            # of the five series, the one whose weight gaps at signal 1 are closest to the five-series means
REAL_ASSET, REAL_SEED = "BTC_USD", 2021   # the asset with the median time variation of the window gate
SHADE = "#e4e4e4"


def smooth(g, k=20):
    """Centred k-day moving average (shorter windows at the two ends)."""
    return pd.Series(g).rolling(k, center=True, min_periods=1).mean().to_numpy()


def shade(ax, regime):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], regime, [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)


fig = plt.figure(figsize=(WIDTH_IN, 4.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.66, wspace=0.16, left=0.07, right=0.975, top=0.93, bottom=0.235)
ax_a = fig.add_subplot(gs[0, :]); ax_b = fig.add_subplot(gs[1, 0]); ax_c = fig.add_subplot(gs[1, 1])
records = []
for ax, tag, letter, title in [(ax_a, "100", "a", "Synthetic series, signal strength 1"), (ax_b, "000", "b", "Synthetic series, signal strength 0")]:
    name = f"signal{tag}_{SERIES}"
    regime = store[(name, "regime")]
    shade(ax, regime)
    x = np.arange(len(regime))
    ax.plot(x, store[(name, "Frozen-WindowGate")], color=ORANGE, lw=0.45, alpha=0.32, zorder=1)
    ax.plot(x, smooth(store[(name, "Frozen-WindowGate")]), color=ORANGE, lw=1.3, zorder=2)
    ax.plot(x, store[(name, "Frozen-VolGate")], color=BLUE, lw=1.3, zorder=3)
    ax.axhline(store[(name, "Frozen-ScalarGate")][0], color=INK, lw=1.1, ls=(0, (5, 3)), zorder=4)
    ax.set_xlim(0, len(regime)); ax.set_ylim(-0.03, 1.03); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Day of the test period"); panel_title(ax, letter, title)
    for rule in ["Frozen-VolGate", "Frozen-WindowGate", "Frozen-ScalarGate"]:
        r = table[(table.signal == int(tag) / 100) & (table.series == SERIES) & (table.rule == rule)].iloc[0]
        records.append({"panel": letter, "series": name, "rule": rule, "mean": r["mean"], "sd_over_time": r["sd"], "gap_trending_minus_ranging": r["gap_last"]})
ax_a.set_ylabel("Weight on Fine"); ax_b.set_ylabel("Weight on Fine")

vol = df[(df.des == "vol") & (df.data == REAL_ASSET) & (df.H == 1) & (df.seed == REAL_SEED)]
f = pd.read_csv(REPO / "dataset" / "volatility" / f"{REAL_ASSET}.csv", parse_dates=["date"])
n = len(f); n_test = int(n * .2); dates = f.date.iloc[n - n_test:].to_numpy()
for rule, color, lw, z in [("Frozen-WindowGate", ORANGE, 1.3, 2), ("Frozen-VolGate", BLUE, 1.3, 3)]:
    s = vol[vol.model == f"CoarseFine-{rule}"].iloc[0]
    g = np.load(REPO / "results" / s.setting / "gate.npy")[:, 0, 0]
    assert len(g) == len(dates)
    if rule == "Frozen-WindowGate":
        ax_c.plot(dates, g, color=color, lw=0.45, alpha=0.32, zorder=1)
        ax_c.plot(dates, smooth(g), color=color, lw=lw, zorder=z)
    else:
        ax_c.plot(dates, g, color=color, lw=lw, zorder=z)
    records.append({"panel": "c", "series": f"{REAL_ASSET} seed {REAL_SEED}", "rule": rule, "mean": g.mean(), "sd_over_time": g.std(), "gap_trending_minus_ranging": np.nan})
s = vol[vol.model == "CoarseFine-Frozen-ScalarGate"].iloc[0]
ax_c.axhline(s.gate_mean, color=INK, lw=1.1, ls=(0, (5, 3)), zorder=4)
records.append({"panel": "c", "series": f"{REAL_ASSET} seed {REAL_SEED}", "rule": "Frozen-ScalarGate", "mean": s.gate_mean, "sd_over_time": 0.0, "gap_trending_minus_ranging": np.nan})
ax_c.set_xlim(dates[0], dates[-1]); ax_c.set_ylim(-0.03, 1.03); ax_c.set_yticks([0, 0.5, 1]); ax_c.set_yticklabels([])
ax_c.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax_c.set_xlabel("Date"); panel_title(ax_c, "c", f"Real volatility, {ASSET_LABEL[REAL_ASSET]}")

handles = [Line2D([], [], color=BLUE, lw=1.4, label="Volatility gate"), Line2D([], [], color=ORANGE, lw=1.3, label="Window gate, 20-day moving average"),
           Line2D([], [], color=ORANGE, lw=0.6, alpha=0.45, label="Window gate, daily values"),
           Line2D([], [], color=INK, lw=1.1, ls=(0, (5, 3)), label="Scalar gate"),
           Patch(facecolor=SHADE, edgecolor="none", label="Trending regime (synthetic series)")]
handles = [handles[0], handles[3], handles[1], handles[4], handles[2]]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
save(fig, OUT / "fig_gate_paths")
rec = pd.DataFrame(records); rec.to_csv(OUT / "fig_gate_paths.csv", index=False)
print(rec.round(3).to_string())
# numbers quoted in the text
s0 = table[(table.signal == 0) & (table.rule == "Frozen-WindowGate")].sd; s1 = table[(table.signal == 1) & (table.rule == "Frozen-WindowGate")].sd
print("window gate time SD, signal 0:", s0.round(3).tolist(), "mean", s0.mean().round(3), "| signal 1:", s1.round(3).tolist(), "mean", s1.mean().round(3))
v0 = table[(table.signal == 0) & (table.rule == "Frozen-VolGate")].sd; v1 = table[(table.signal == 1) & (table.rule == "Frozen-VolGate")].sd
print("volatility gate time SD, signal 0:", v0.round(3).tolist(), "| signal 1:", v1.round(3).tolist())
real = pd.read_pickle(CACHE / "traj_real.pkl")["table"]
cf = real[(real.pair == "CoarseFine") & (real.H == 1)]
print(cf.pivot_table(index="data", columns="rule", values=["sd_time", "corr_seeds"]).round(3).to_string())
