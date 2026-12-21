"""Run every step in order: a few minutes on a laptop CPU, no model is trained.

    python analysis_extra/run_all.py                 all steps
    python analysis_extra/run_all.py fig_gate_loss   only the named steps (the earlier steps must have run once)

Needs numpy, pandas, scipy, statsmodels, matplotlib and torch, and the repository's results/, checkpoints/ and
dataset/ folders (see common.py for the paths). The code version of the repository, which its batch runner uses to
recognise finished runs, is printed before and after and must stay the same.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STEPS = [
    "build_index",           # 1  index of the finished runs
    "cache_branches",        # 2  forecasts of the separately trained branches, rebuilt from the checkpoints
    "gate_moments",          # 3  moments of the scalar-gate loss (Eq. 5)
    "effective_share",       # 4  output scale and effective share of the branches under joint training
    "significance_tests",    # 5  Wilcoxon, Holm, Benjamini-Hochberg, MAE
    "diebold_mariano",       # 6  Diebold-Mariano tests by asset and pooled over assets
    "data_statistics",       # 7  descriptive statistics of the nine series
    "mean_ranks",            # 8  Friedman test and mean ranks
    "gate_paths",            # 9  gate paths over the test period
    "table_data_and_ranks",  # Tables 4 and 7
    "table_closed_form",     # Table 12
    "table_robustness",      # Table 15
    "table_branch_scale",    # numbers quoted with Figure 4
    "fig_data_series",       # Figure 2
    "fig_branch_scale",      # Figure 4
    "fig_gate_loss",         # Figure 6
    "fig_gate_paths",        # Figure 8
    "run_metadata",          # versions and training time (Section 4.4)
    "verify_rebuild",        # rebuilt models against the stored errors
]


def code_version():
    sys.path.insert(0, str(HERE))
    from common import REPO
    sys.path.insert(0, str(REPO))
    from exp.common.runtime import source_fingerprint
    return source_fingerprint(REPO)


if __name__ == "__main__":
    wanted = sys.argv[1:] or STEPS
    unknown = [s for s in wanted if s not in STEPS]
    if unknown:
        raise SystemExit(f"Unknown step(s): {unknown}")
    before = code_version()
    print("code version of the repository:", before, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for step in wanted:
        print(f"\n===== {step} =====", flush=True)
        subprocess.run([sys.executable, str(HERE / f"{step}.py")], check=True, cwd=HERE, env=env)
    after = code_version()
    print("\ncode version of the repository:", after)
    if after != before:
        raise SystemExit("The code version of the repository changed while these scripts ran.")
