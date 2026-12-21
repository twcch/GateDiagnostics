# GateDiagnostics

Research code for **Diagnosing Nearly Constant Gate Weights in Financial Time Series Forecasting**<br>
Chih-Chien Hsieh and Mu-Yen Chen · National Cheng Kung University

[CPU example](#cpu-example) · [Paper experiments](#paper-experiments) · [Figures and tables](#figures-and-tables) · [Citation](#citation)

When a gate gives almost every input the same weight, would a different constant weight work better? Would changing the weight for each input improve forecasts further? This repository tests both questions on nine financial assets and on synthetic series with a controlled regime signal.

A convex gate combines two forecasts as $\hat{y} = (1-g)f_1(x) + g f_2(x)$. The weight $g$ belongs to the **second branch**. Under joint training, branches with unconstrained linear output layers can rescale their outputs to preserve the forecast as a constant $g$ changes. Prediction loss alone cannot identify that weight.

The distinction between weight and contribution matters in practice. For DLinear + LSTM-Transformer with a Scalar gate initialized at 0.119 and trained at the baseline learning rate, the mean weight on LSTM-Transformer was **0.130**, yet its mean effective share of normalized forecast variance was **0.333**.

| Question | Finding reported in the paper |
| --- | --- |
| **RQ1** · How do initialization and learning rate affect the gate? | For DLinear + LSTM-Transformer, three starting weights gave mean Scalar gate weights ranging from **0.130 to 0.837** at the baseline learning rate. Increasing the effective gate learning rate narrowed the range to **0.342 to 0.375** and increased variation across seeds. |
| **RQ2** · Does the fitting sample matter? | The study trained the branches on half of the training period, then froze them. Fitting the fusion rule on the other half gave lower test MSE than reusing the same half in **44 of 48** comparisons. Only DLinear + LSTM-Transformer showed reductions that remained significant after adjustment for multiple comparisons. |
| **RQ3** · When does adaptation help? | Input-dependent gates outperformed a learned constant gate under a strong synthetic regime signal. On financial volatility, the mean test MSE reduction was **0.71%** when all gates used the same data held out from branch training. |

## CPU example

Run the commands from the repository root. The paper used Python 3.11.18, PyTorch 2.6.0 and an NVIDIA GeForce RTX 4090. The example needs only the [core dependencies](requirements/core.txt) and runs without market data.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/core.txt
```

Train the Coarse and Fine branches independently, freeze them, then fit a constant gate and an input-dependent gate to the same forecasts. This four-run example uses two epochs per model and one synthetic series with the strongest regime signal (`signal100_1`).

```bash
python make_synthetic_data.py
python run_batch_long_term_forecast.py \
  --experiment synthetic --datasets signal100_1 \
  --models Single-Coarse Single-Fine CoarseFine-Frozen-ScalarGate CoarseFine-Frozen-WindowGate \
  --set train_fraction=1.0 --set train_epochs=2 \
  --gpu_type cpu --max_parallel 1 --threads_per_job 1 \
  --set results_root=./results_smoke --set checkpoints=./checkpoints_smoke \
  --run_dir batch_runs/smoke
```

Compare test mean squared error (MSE) and the distribution of weights assigned to Fine. If you rerun the example, this snippet selects the latest completed attempt for each gate.

```bash
python - <<'PY'
import json
from pathlib import Path

runs = [json.loads(p.read_text()) for p in Path("results_smoke").glob("*/result.json")]
for model in ("CoarseFine-Frozen-ScalarGate", "CoarseFine-Frozen-WindowGate"):
    matches = [r for r in runs if r["status"] == "complete" and r["config"]["model"] == model]
    run = max(matches, key=lambda r: r["attempt_id"])
    stats = run["details"]["model_diagnostics"]
    print(model, f'MSE={run["metrics"]["mse"]:.4f}',
          f'mean={stats["gate_mean"]:.4f}', f'SD={stats["gate_std"]:.4f}')
PY
```

Expect two rows. The Scalar gate has zero standard deviation across test windows by design. The Window gate can vary with the input. Compare MSE to see whether that variation helped on this series. The short run uses separate output directories so it stays out of the paper analysis.

## Paper experiments

### Prepare the data

For CUDA training, use a CUDA-enabled build of PyTorch 2.6.0 with the core dependencies above. Install the [additional dependencies](requirements/tools.txt) for market data and statistical analysis.

> **Before downloading**, back up any study CSVs you want to keep. [`download_data.py`](download_data.py) removes the corresponding processed files before fetching each asset and overwrites the raw files. Data providers may revise historical observations.

```bash
python -m pip install -r requirements/tools.txt
python download_data.py
python make_synthetic_data.py
```

Check that the downloader reports `9 of 9 series are ready`. Generated data, checkpoints and results are excluded from version control.

| Directory | Contents |
| --- | --- |
| `dataset/volatility/` | Daily observations for 2015–2025. Yahoo Finance supplies EUR/USD, USD/JPY, S&P 500, SOX, gold futures, Brent crude oil futures and BTC/USD. TWSE prices for TSMC and Evergreen Marine come through FinMind. |
| `dataset/volatility_long/` | The same series from 2010 through 2025, excluding BTC/USD. |
| `dataset/synthetic/` | Five series of 10,000 observations at each signal strength (0, 0.25, 0.5, 0.75, 1). The model sees only `y`. The `regime` column identifies ranging and trending periods for analysis. |

The financial CSVs contain `date`, `log_return` and `Volatility`. After excluding weekends, the [preprocessing code](tools/data/build_volatility_dataset.py) computes annualized volatility in percent as the sample standard deviation of seven consecutive log returns multiplied by $100\sqrt{252}$. The models use 30 observations of both channels to forecast the next 1, 5 or 22 trading days. The chronological train, validation and test split is approximately 70%, 10% and 20%.

### Choose a comparison

The two batch scripts implement the **19,475 runs** in Table 5. Use `--list` on either script to inspect the experiments and `--experiment` to select one row.

| Script | `--experiment` | Design | Runs |
| --- | --- | --- | ---: |
| [Main](run_batch_long_term_forecast.py) | `volatility` | 9 assets × 3 horizons × 5 seeds × 53 model configurations | 7,155 |
| Main | `synthetic` | Vary regime strength and training sample size at H = 1 | 975 |
| Main | `training_size` | Fit the rule on the latest 10%, 25%, 50% or 100% of training data at H = 5 | 2,480 |
| Main | `returns` | Forecast log returns at H = 5 | 2,385 |
| [Supplement](run_batch_long_term_forecast_1.py) | `heldout` | Train branches on the first half and fit the rule separately on each half at H = 1, 5, 22 | 4,860 |
| Supplement | `swapped` | Train branches on the second half and repeat both fits at H = 5 | 1,620 |

Both halves in the supplement belong to the training period and share its standardization statistics. Validation and test periods stay fixed. The paper calls a block *unseen* when it was excluded from branch parameter estimation.

### Model names

The prefixes `DeRe`, `HARGRU` and `CoarseFine` identify the [branch pairs](models/core/branches.py) DLinear + LSTM-Transformer, HAR + GRU and Coarse + Fine, respectively. The three [gate types](models/core/fusions.py) differ in what they use to assign a weight.

- `ScalarGate` learns one constant per channel.
- `VolGate` uses the standard deviation within each window before reversible instance normalization (RevIN).
- `WindowGate` uses the full window after RevIN.

For example, [`DeRe-ScalarGate`](models/DeRe-ScalarGate.py) trains both branches and the gate jointly. [`DeRe-Frozen-ScalarGate`](models/DeRe-Frozen-ScalarGate.py) fits the gate after freezing the branches. When filtering with `--models`, include the matching `Single-*` models for [two-stage training](models/core/forecaster.py) unless their checkpoints and results already exist. The launcher runs those models first.

Preview the nine S&P 500 runs for three initial Scalar weights (0.119, 0.500 and 0.881) across three horizons at the baseline learning rate. Remove `--dry_run` to train them.

```bash
python run_batch_long_term_forecast.py \
  --experiment volatility --datasets SP500 --seeds 2021 \
  --models DeRe-ScalarGate-g012-lr1 DeRe-ScalarGate DeRe-ScalarGate-g088-lr1 \
  --dry_run
```

### Run the full study

Both launchers default to CUDA. Adjust `--max_parallel` to fit available memory or pass `--gpu_type cpu` for CPU execution. The commands below run the full grid, including the synthetic experiments.

```bash
python run_batch_long_term_forecast.py --max_parallel 4
python run_batch_long_term_forecast_1.py --max_parallel 4
```

Financial experiments use seeds 2021–2025. Synthetic experiments use seed 2021 across five realizations per signal strength. Training uses Adam, MSE, batches of 32 and up to 100 epochs with early stopping after 30 epochs without validation improvement. Evaluation uses the best validation checkpoint.

Rerun the same command to resume. The [batch runner](tools/batch_runner.py) checks completed runs and their artifacts. Changes to Python source files, data or the environment can trigger new runs. Logs and manifests live in `batch_runs/gates/` and `batch_runs/gates_heldout/`.

### Read the results

Each run writes `results/<setting>/result.json`, its configuration and metadata, and test forecasts and targets in `pred.npy` and `true.npy`. For the two-branch gates, `gate.npy` holds the second branch's weights. Model weights are stored in `checkpoints/<setting>/checkpoint.pth`.

The paper evaluates MSE on the original target scale. For the main comparison, average the log MSE ratio of model to benchmark across seeds within each asset, then across assets. Convert that mean $r$ to a percentage change using $100(\exp(r)-1)$. Negative values indicate lower error.

## Figures and tables

After both batches finish, keep the matching `dataset/`, `results/` and `checkpoints/` directories together. The [analysis index](analysis_extra/build_index.py) reads every `results/*/result.json`, so keep exploratory runs and duplicate attempts outside the study results directory.

```bash
python analysis_extra/run_all.py
```

The [analysis script](analysis_extra/run_all.py) rebuilds forecasts from checkpoints on CPU, checks them against saved results and writes selected paper outputs to `analysis/output/gates/extra/`. Set `GATES_OUT` to change the output directory and `GATES_CACHE` to change the cache location.

| Paper output | Files |
| --- | --- |
| Figures 2, 4, 6 and 8 | `fig_data_series`, `fig_branch_scale`, `fig_gate_loss` and `fig_gate_paths` in PDF, PNG and CSV |
| Tables 4, 7, 12 and 15 | `table_data_statistics.csv`, `table_mean_ranks.csv`, `table_closed_form_gate.csv` and `table_significance_robustness.csv` |

## License and acknowledgements

GateDiagnostics is released under the [MIT License](LICENSE). It builds on FinTSLib, a fork of THUML's [Time-Series-Library](https://github.com/thuml/Time-Series-Library). Forks and adaptations are welcome. This personal research repository does not accept external pull requests.
