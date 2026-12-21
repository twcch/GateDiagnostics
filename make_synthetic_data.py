"""Make the synthetic series of the gate study, in which how much a gate can learn is set by hand.

    python make_synthetic_data.py      # dataset/synthetic/signal<0 to 100>_<series>.csv

Each series is a level with momentum plus noise, and switches between two regimes. While ranging, most
of a move is noise and a long average (branch Coarse) forecasts best; while trending, most of it lasts
and the last days (branch Fine) forecast best. The signal sets how far the regimes lie apart: at 0 they
are the same, so the best weight is a constant; at 1 they differ most. At every signal both regimes are
equally hard to forecast one day ahead (error variance 1), and series k uses the same shocks and the
same regime dates, so only the signal changes.

Columns: date, regime (0 ranging, 1 trending), y. The models only get y; regime serves to check
afterwards whether a gate follows it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("dataset/synthetic")
SIGNALS = [0, 0.25, 0.5, 0.75, 1]
SERIES = 5                   # independent series per signal
DAYS = 10000                 # the loader trains on the first 70%
REGIME_DAYS = 200            # average length of a regime
MOMENTUM, STAY = 0.7, 0.95   # share of yesterday's move, and of the level, that is left today
RATIO, CONTRAST = 0.1, 100   # variance of lasting shocks over noise; divided or multiplied by CONTRAST ** signal


def one_day_error(ratio):
    """Variance of the best one-day-ahead error when the noise has variance 1 (Kalman filter, steady state)."""
    move = np.array([[STAY, MOMENTUM], [0, MOMENTUM]])
    state = np.eye(2)
    for _ in range(5000):
        gain = state[:, :1] / (state[0, 0] + 1)
        state = move @ (state - gain @ state[:1]) @ move.T + ratio
    return state[0, 0] + 1


def simulate(signal, seed):
    rng = np.random.default_rng(seed)
    switches = rng.random(DAYS) < 1 / REGIME_DAYS
    regime = (rng.integers(2) + np.cumsum(switches)) % 2
    noise, shock = rng.standard_normal(DAYS), rng.standard_normal(DAYS)

    ratios = np.array([RATIO / CONTRAST ** signal, RATIO * CONTRAST ** signal])
    scale = np.sqrt([1 / one_day_error(ratio) for ratio in ratios])
    noise, shock = noise * scale[regime], shock * (scale * np.sqrt(ratios))[regime]

    y, level, velocity = np.empty(DAYS), 0.0, 0.0
    for day in range(DAYS):
        velocity = MOMENTUM * velocity + shock[day]
        level = STAY * level + velocity
        y[day] = level + noise[day]
    dates = pd.bdate_range("1985-01-01", periods=DAYS).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "regime": regime, "y": y})


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for signal in SIGNALS:
        for series in range(1, SERIES + 1):
            frame = simulate(signal, seed=series)
            frame.to_csv(FOLDER / f"signal{round(100 * signal):03d}_{series}.csv", index=False, float_format="%.8f")
    print(f"{len(SIGNALS) * SERIES} series of {DAYS} days in {FOLDER}")


if __name__ == "__main__":
    main()
