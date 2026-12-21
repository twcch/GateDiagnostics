"""Download the nine series of the gate study and build the CSVs that the batch scripts read.

    pip install -U yfinance
    python download_data.py          # run again to fetch everything anew

dataset/raw/<name>.csv               Date, Close; from START (or the first day available) to END
dataset/volatility/<name>.csv        date, log_return, Volatility; weekdays from 2015 to END
dataset/volatility_long/<name>.csv   the same from 2010, for the training-size experiment; without BTC

Two Taiwan stocks come from TWSE prices through FinMind, because Yahoo's adjusted series miss some
capital reductions; the rest comes from Yahoo Finance. Prices are never altered here: suspicious
days are only listed, so check them before training. Yahoo's USD/TWD is not used: on 2014-12-31 and on
many days of 2015 and 2016 its quotes are wrong. The long series start in 2010 because Yahoo's
currencies are wrong on several days of 2008 and its Brent misses two weeks of April 2009.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.data.adjust_tw_prices import build as fetch_taiwan_stock
from tools.data.build_volatility_dataset import volatility_frame
from tools.data.fetch_tsbooster_data import download_yfinance

START, END = "2007-07-01", "2025-12-31"  # END is included
RAW = Path("dataset/raw")
STUDY = {Path("dataset/volatility"): "2015-01-01", Path("dataset/volatility_long"): "2010-01-01"}  # folder: first day
NOT_LONG = {"BTC_USD"}  # starts in September 2014

YAHOO = {"EUR_USD": "EURUSD=X", "USD_JPY": "JPY=X", "SP500": "^GSPC", "SOX": "^SOX",
         "GOLD": "GC=F", "BRENT": "BZ=F", "BTC_USD": "BTC-USD"}
TAIWAN = {"2330_TW": "2330", "2603_TW": "2603"}


def fetch_yahoo(name, symbol):
    day_after = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance leaves the end date out
    prices, version = download_yfinance(symbol, START, day_after)
    prices = prices.dropna().rename(columns={"date": "Date"})
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.strftime("%Y-%m-%d")
    prices = prices.drop_duplicates("Date", keep="last").sort_values("Date")
    if prices.empty:
        raise ValueError(f"Yahoo returned no data for {symbol}")
    RAW.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW / f"{name}.csv", index=False)
    manifest = {"source": "Yahoo Finance", "symbol": symbol, "yfinance": version, "rows": len(prices),
                "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()}
    (RAW / f"{name}.csv.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build_study_csv(name, folder, first_day):
    prices = pd.read_csv(RAW / f"{name}.csv")
    weekday = pd.to_datetime(prices["Date"]).dt.dayofweek < 5  # BTC trades all week, the others do not
    frame = volatility_frame(prices[weekday].reset_index(drop=True))
    frame = frame[frame["date"].between(first_day, END)].reset_index(drop=True)
    gaps = pd.to_datetime(pd.Series([first_day, *frame["date"], END])).diff().dt.days
    if gaps.max() > 20:  # the longest closure is the Lunar New Year
        raise ValueError(f"{int(gaps.max())} days without data between {first_day} and {END}")
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}.csv", index=False)
    return frame


def suspicious_days(frame):
    """Days that jump by more than 8 typical moves and are mostly undone the next day: often a bad quote."""
    move, following = frame["log_return"], frame["log_return"].shift(-1)
    typical = 1.4826 * (move - move.median()).abs().median()
    undone = (move * following < 0) & ((move + following).abs() < 0.3 * move.abs())
    return frame.loc[(move.abs() > 8 * typical) & undone, ["date", "log_return"]]


def main():
    failed = []
    for name in [*YAHOO, *TAIWAN]:
        folders = [folder for folder in STUDY if not (name in NOT_LONG and folder.name == "volatility_long")]
        for folder in folders:  # a failed download must not leave an older study CSV behind
            (folder / f"{name}.csv").unlink(missing_ok=True)
        try:
            if name in YAHOO:
                fetch_yahoo(name, YAHOO[name])
            else:
                fetch_taiwan_stock(TAIWAN[name], RAW, start=START, end=END, overwrite=True)
            frames = [build_study_csv(name, folder, STUDY[folder]) for folder in folders]
        except Exception as error:
            failed.append(name)
            print(f"{name:8s} FAILED: {type(error).__name__}: {error}")
            continue
        for folder, frame in zip(folders, frames):
            largest = frame["log_return"].abs().idxmax()
            print(f"{name:8s} {folder.name:15s} {len(frame)} days "
                  f"{frame['date'].iloc[0]} .. {frame['date'].iloc[-1]} | "
                  f"unchanged price {np.mean(frame['log_return'] == 0):.1%} | "
                  f"zero volatility {sum(frame['Volatility'] == 0)} | "
                  f"largest move {frame['log_return'][largest]:+.1%} on {frame['date'][largest]}")
        for day in suspicious_days(frames[-1]).itertuples():
            print(f"         check {day.date}: {day.log_return:+.1%}, undone the next day")
    total = len(YAHOO) + len(TAIWAN)
    print(f"\n{total - len(failed)} of {total} series are ready"
          + (f"; failed: {', '.join(failed)}. Run this again." if failed else "."))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
