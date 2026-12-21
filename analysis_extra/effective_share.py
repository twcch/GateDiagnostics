"""Step 4. Joint training: nominal gate value against what each branch actually contributes to the forecast.

For every jointly trained DLinear + LSTM-Transformer run of the start / learning-rate experiment, the model is
rebuilt from its checkpoint and run on the test windows. In RevIN space the forecast is c1 + c2 with
c_k = w_k * f_k. Recorded per run: the nominal gate, the size of each branch's raw output f_k, the size of each
weighted contribution c_k, and the share of the forecast's variance that comes from the second branch,
cov(c2, c1 + c2) / var(c1 + c2) (the two shares add up to one).
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import time
import numpy as np, pandas as pd, torch
from common import *
import modelio

torch.set_num_threads(4)
MODELS = ["DeRe-Sum", "DeRe-Average", "DeRe-Fixed-g012", "DeRe-ScalarGate-g012-lr1", "DeRe-ScalarGate",
          "DeRe-ScalarGate-g088-lr1", "DeRe-ScalarGate-g012-lr100", "DeRe-ScalarGate-g050-lr100",
          "DeRe-ScalarGate-g088-lr100", "DeRe-AddGate-g012-lr1", "DeRe-AddGate-g100-lr1"]
df = load_index()
runs = df[(df.des == "vol") & df.model.isin(MODELS)].sort_values(["data", "H", "seed", "model"])
rows, t0 = [], time.time()
for k, row in enumerate(runs.itertuples()):
    model, cfg = modelio.build(row.setting)
    ds = modelio.dataset(cfg, "test")
    x, y = modelio.windows(ds)
    out = modelio.inspect(model, x)
    f = out["forecasts"][..., -1]            # [K, N, H] target channel, RevIN space
    w = out["weights"][..., -1]              # [K, N, H]
    c = w * f
    total = c.sum(axis=0)
    centred = total - total.mean()
    var_total = float((centred ** 2).mean())
    share2 = float(((c[1] - c[1].mean()) * centred).mean() / var_total)
    state = model.state_dict()
    rec = {"model": row.model, "data": row.data, "H": row.H, "seed": row.seed, "mse": row.mse,
           "w1": float(w[0].mean()), "w2": float(w[1].mean()),
           "sd_f1": float(f[0].std()), "sd_f2": float(f[1].std()),
           "sd_c1": float(c[0].std()), "sd_c2": float(c[1].std()), "sd_total": float(total.std()),
           "share2": share2,
           "corr_f": float(np.corrcoef(f[0].ravel(), f[1].ravel())[0, 1]),
           "norm_out2": float(state["branches.1.channel_proj.weight"][-1].norm()),
           "norm_time2": float(state["branches.1.time_proj.weight"].norm()),
           "norm_out1": float(torch.cat([state["branches.0.linear_seasonal.weight"].flatten(),
                                         state["branches.0.linear_trend.weight"].flatten()]).norm()),
           "revin_w": float(state["revin.affine_weight"][-1]), "revin_b": float(state["revin.affine_bias"][-1])}
    rows.append(rec)
    if k % 200 == 0:
        print(k, len(runs), round(time.time() - t0, 1), flush=True)
out = pd.DataFrame(rows)
out.to_pickle(CACHE / "effective.pkl")
print("done", len(out), round(time.time() - t0, 1))
