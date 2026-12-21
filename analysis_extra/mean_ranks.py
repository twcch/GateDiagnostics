"""Step 8. Friedman test and mean ranks of the ten fusion rules of Table 6 (ranks within pair, horizon and asset)."""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from scipy import stats
from common import *

df = load_index()
vol = df[df.des == "vol"]
RULES = [("Sum", "Sum"), ("Residual", "Residual"), ("ScalarGate", "Joint scalar"), ("VolGate", "Joint volatility"), ("WindowGate", "Joint window"),
         ("Frozen-Average", "Average"), ("Frozen-Linear", "Linear weights"), ("Frozen-ScalarGate", "Two-stage scalar"),
         ("Frozen-VolGate", "Two-stage volatility"), ("Frozen-WindowGate", "Two-stage window")]


def table(pairs, horizons=HORIZONS, extra=()):
    """Blocks: asset x horizon (x pair); entries: mean MSE over seeds relative to Naive-Last (log)."""
    blocks = []
    for pair in pairs:
        for H in horizons:
            sub = select(vol, H=H)
            naive = select(sub, model="Naive-Last").groupby("data").mse.mean()
            row = {}
            for rule, label in RULES:
                m = select(sub, model=f"{pair}-{rule}").groupby("data").mse.mean()
                row[label] = np.log(m / naive)
            for name, label in extra:
                branch = PAIRS[pair][0] if name == "first" else PAIRS[pair][1]
                row[label] = np.log(select(sub, model=f"Single-{branch}").groupby("data").mse.mean() / naive)
            f = pd.DataFrame(row); f.index = [(pair, H, a) for a in f.index]
            blocks.append(f)
    return pd.concat(blocks)


def friedman(t):
    ranks = t.rank(axis=1)
    n, k = t.shape
    stat, p = stats.friedmanchisquare(*[t[c].to_numpy() for c in t.columns])
    # Iman-Davenport F
    ff = (n - 1) * stat / (n * (k - 1) - stat)
    p_f = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (n - 1))
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    return ranks.mean().sort_values(), stat, p, ff, p_f, cd, n, k


for name, pairs in [("all pairs", list(PAIRS)), ("DeRe", ["DeRe"]), ("HARGRU", ["HARGRU"]), ("CoarseFine", ["CoarseFine"])]:
    for extra in [(), (("first", "First branch"), ("second", "Second branch"))]:
        t = table(pairs, extra=extra)
        mr, stat, p, ff, p_f, cd, n, k = friedman(t)
        print(f"\n== {name} | k={k} rules, n={n} blocks | Friedman chi2={stat:.2f} p={p:.2e} | Iman-Davenport F={ff:.2f} p={p_f:.2e} | Nemenyi CD(0.05)={cd:.3f}")
        print(mr.round(3).to_string())
t = table(list(PAIRS))
t.to_pickle(CACHE / "rank_table.pkl")
for H in HORIZONS:
    tt = t[[i[1] == H for i in t.index]]
    mr, stat, p, ff, p_f, cd, n, k = friedman(tt)
    print(f"\n== H={H} all pairs | n={n} | chi2={stat:.2f} p={p:.2e} | CD={cd:.3f}"); print(mr.round(2).to_string())
