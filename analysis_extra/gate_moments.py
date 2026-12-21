"""Step 3. Moments of the scalar-gate loss on the rows the branches saw, did not see, validation and test.

With frozen branches the MSE is quadratic in the weight g of the second branch:
    MSE(g) = A - 2 B g + C g^2,  A = mean(e1^2), B = mean(e1 d), C = mean(d^2),  e1 = y - f1, d = f2 - f1,
so three moments per split describe the whole curve and its minimiser g* = B / C (clipped to [0, 1]), Eq. (5) of the manuscript.
"""
import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository
import numpy as np, pandas as pd
from common import *

df = load_index()
singles = df[df.model.str.startswith("Single-") & df.des.isin(["vol", "half"])]
L = 30


def load(setting):
    return np.load(CACHE / "branches" / f"{setting}.npz")


def moments(f1, f2, y):
    e1, d = y - f1, f2 - f1
    return float((e1 ** 2).mean()), float((e1 * d).mean()), float((d ** 2).mean())


rows = []
for des, parts in [("vol", ["all"]), ("half", ["first_half", "second_half"])]:
    for part in parts:
        sub = select(singles, des=des, train_part=part)
        for (data, H, seed), grp in sub.groupby(["data", "H", "seed"]):
            by_branch = {m.replace("Single-", ""): s for m, s in zip(grp.model, grp.setting)}
            for pair, (b1, b2) in PAIRS.items():
                if b1 not in by_branch or b2 not in by_branch:
                    continue
                z1, z2 = load(by_branch[b1]), load(by_branch[b2])
                n_train = int(z1["n_train_rows"]); middle = n_train // 2
                n_windows = len(z1["y_train"])
                start = np.arange(n_windows)
                masks = {"train_all": np.ones(n_windows, bool),
                         "first_half": start + L + H <= middle,
                         "second_half": start >= middle}
                rec = {"des": des, "branch_part": part, "pair": pair, "data": data, "H": H, "seed": seed}
                for name, mask in masks.items():
                    A, B, C = moments(z1["pred_train"][mask], z2["pred_train"][mask], z1["y_train"][mask])
                    rec.update({f"A_{name}": A, f"B_{name}": B, f"C_{name}": C, f"n_{name}": int(mask.sum())})
                for split in ["val", "test"]:
                    A, B, C = moments(z1[f"pred_{split}"], z2[f"pred_{split}"], z1[f"y_{split}"])
                    rec.update({f"A_{split}": A, f"B_{split}": B, f"C_{split}": C, f"n_{split}": len(z1[f"y_{split}"])})
                rows.append(rec)
out = pd.DataFrame(rows)
out.to_pickle(CACHE / "moments.pkl")
print(len(out), out.groupby(["des", "branch_part", "pair"]).size().to_string())
