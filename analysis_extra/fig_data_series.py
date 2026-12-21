"""Figure 2 of the manuscript: the nine volatility series with the training, validation and test periods.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *
from plotstyle import *

setup()
fig, axes = plt.subplots(3, 3, figsize=(WIDTH_IN, 4.9), sharex=True)
rows = []
for ax, a in zip(axes.ravel(), ASSETS):
    f = pd.read_csv(REPO / "dataset" / "volatility" / f"{a}.csv", parse_dates=["date"])
    n = len(f); n_train, n_test = int(n * .7), int(n * .2)
    d_val, d_test = f.date.iloc[n_train], f.date.iloc[n - n_test]
    ax.axvspan(d_val, d_test, color="#ececec", lw=0)
    ax.axvspan(d_test, f.date.iloc[-1], color="#d2d2d2", lw=0)
    ax.plot(f.date, f.Volatility, color=BLUE, lw=0.55)
    ax.set_title(ASSET_LABEL[a], fontsize=9.5, pad=3)
    ax.set_ylim(0, None); ax.margins(x=0)
    ax.xaxis.set_major_locator(mdates.YearLocator(2, month=1, day=1)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax.tick_params(labelsize=8.5)
    rows.append({"asset": a, "label": ASSET_LABEL[a], "first_date": f.date.iloc[0].date(), "validation_start": d_val.date(),
                 "test_start": d_test.date(), "last_date": f.date.iloc[-1].date(), "n": n, "n_train": n_train,
                 "n_validation": n - n_train - n_test, "n_test": n_test})
for ax in axes[:, 0]:
    ax.set_ylabel("Volatility (%)", fontsize=9.5)
handles = [Line2D([], [], color=BLUE, lw=1.2, label="Annualized 7-day volatility"),
           Patch(facecolor="white", edgecolor="#888888", lw=0.6, label="Training period"),
           Patch(facecolor="#ececec", edgecolor="none", label="Validation period"),
           Patch(facecolor="#d2d2d2", edgecolor="none", label="Test period")]
fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=2.2)
fig.subplots_adjust(left=0.065, right=0.99, top=0.955, bottom=0.115, hspace=0.32, wspace=0.2)
save(fig, OUT / "fig_data_series")
pd.DataFrame(rows).to_csv(OUT / "fig_data_series.csv", index=False)
print("ok")
