"""Tables 4 and 7 of the manuscript: descriptive statistics and mean ranks; plus a few facts quoted in the text.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from common import *

warnings.filterwarnings("ignore")
d = pd.read_pickle(CACHE / "data_stats.pkl")
crit = adfuller(pd.read_csv(REPO / "dataset" / "volatility" / "SP500.csv").Volatility.to_numpy(), autolag="AIC", regression="c")[4]
print("ADF critical values (constant):", {k: round(v, 3) for k, v in crit.items()})
d["label"] = d.asset.map(ASSET_LABEL)
cols = ["asset", "label", "n", "skew", "kurt", "acf1", "acf5", "acf22", "adf", "adf_p", "adf_lags", "test_over_train_mean", "test_over_train_sd"]
d[cols].to_csv(OUT / "table_data_statistics.csv", index=False)
print(d[cols].round(4).to_string())
for c in ["skew", "kurt", "acf1", "acf5", "acf22", "adf", "test_over_train_mean", "test_over_train_sd"]:
    print(c, "min", round(d[c].min(), 4), d.asset[d[c].idxmin()], "| max", round(d[c].max(), 4), d.asset[d[c].idxmax()])

t = pd.read_pickle(CACHE / "rank_table.pkl")
order = ["Sum", "Residual", "Joint scalar", "Joint volatility", "Joint window", "Average", "Linear weights", "Two-stage scalar", "Two-stage volatility", "Two-stage window"]
rows = {}; test = {}
for name, pair in [("all", None), ("DeRe", "DeRe"), ("HARGRU", "HARGRU"), ("CoarseFine", "CoarseFine")]:
    tt = t if pair is None else t[[i[0] == pair for i in t.index]]
    rows[name] = tt.rank(axis=1).mean()[order]
    n, k = tt.shape
    chi2, p = stats.friedmanchisquare(*[tt[c].to_numpy() for c in tt.columns])
    cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    test[name] = {"n": n, "chi2": chi2, "p": p, "cd": cd}
ranks = pd.DataFrame(rows)
ranks.to_csv(OUT / "table_mean_ranks.csv")
pd.DataFrame(test).to_csv(OUT / "table_mean_ranks_tests.csv")
print(ranks.round(2).to_string()); print(pd.DataFrame(test).round(4).to_string())
print("ties in ranks:", int((t.rank(axis=1) % 1 != 0).sum().sum()))
# Wilcoxon: which two-stage gates are significantly worse than Average
f2 = pd.read_pickle(CACHE / "stats_family2.pkl")
b = f2[(f2.value == "mse") & f2.rule.str.contains("Gate") & (f2["mode"] == "frozen")]
print(b[(b.p_w < .05) & (b.pct > 0)][["pair", "H", "rule", "pct", "p_w"]].to_string())
print(b[(b.p_t < .05) & (b.pct < 0) & ~(b.p_w < .05)][["pair", "H", "rule", "pct", "t", "p_t", "p_w"]].to_string())
f1 = pd.read_pickle(CACHE / "stats_family1.pkl"); a = f1[(f1.value == "mse") & (f1.pair != "Pool6")]
print("family 1: same comparisons significant under t and Wilcoxon:", int(((a.p_t < .05) == (a.p_w < .05)).all()))
