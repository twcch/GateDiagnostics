"""Step 7. Descriptive statistics of the nine volatility series and of the split periods.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf
from common import *

warnings.filterwarnings("ignore")
rows = []
for a in ASSETS:
    f = pd.read_csv(REPO / "dataset" / "volatility" / f"{a}.csv", parse_dates=["date"])
    v = f["Volatility"].to_numpy()
    n = len(v); n_train, n_test = int(n * .7), int(n * .2); n_val = n - n_train - n_test
    tr, va, te = v[:n_train], v[n_train:n_train + n_val], v[n - n_test:]
    ac = acf(v, nlags=22, fft=True)
    adf = adfuller(v, autolag="AIC", regression="c")
    r = f["log_return"].to_numpy()
    rows.append({"asset": a, "n": n, "start": f.date.iloc[0].date(), "end": f.date.iloc[-1].date(),
                 "train_end": f.date.iloc[n_train - 1].date(), "test_start": f.date.iloc[n - n_test].date(),
                 "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                 "skew": stats.skew(v), "kurt": stats.kurtosis(v, fisher=False),
                 "acf1": ac[1], "acf5": ac[5], "acf7": ac[7], "acf22": ac[22],
                 "adf": adf[0], "adf_p": adf[1], "adf_lags": adf[2],
                 "mean_train": tr.mean(), "mean_val": va.mean(), "mean_test": te.mean(),
                 "sd_train": tr.std(ddof=1), "sd_test": te.std(ddof=1),
                 "test_over_train_mean": te.mean() / tr.mean(), "test_over_train_sd": te.std(ddof=1) / tr.std(ddof=1),
                 "ret_acf1": acf(r, nlags=1, fft=True)[1], "ret_kurt": stats.kurtosis(r, fisher=False)})
d = pd.DataFrame(rows)
d.to_pickle(CACHE / "data_stats.pkl")
pd.set_option("display.width", 250)
print(d[["asset", "n", "start", "end", "train_end", "test_start"]].to_string())
print(d[["asset", "mean", "sd", "min", "max", "skew", "kurt", "acf1", "acf5", "acf7", "acf22", "adf", "adf_p", "adf_lags"]].round(3).to_string())
print(d[["asset", "mean_train", "mean_val", "mean_test", "sd_train", "sd_test", "test_over_train_mean", "test_over_train_sd", "ret_acf1", "ret_kurt"]].round(3).to_string())
