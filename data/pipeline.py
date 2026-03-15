from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class DataBundle:
    train_df: pd.DataFrame
    test_df: pd.DataFrame


def load_yahoo_prices(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No Yahoo Finance data returned for ticker '{ticker}'.")

    # Normalize column names for downstream feature code.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = [str(col).lower() for col in df.columns]

    if "close" not in df.columns:
        raise ValueError("Downloaded data is missing required 'close' column.")

    out = df.reset_index()
    out.columns = [str(col).lower() for col in out.columns]
    return out


def generate_synthetic_prices(n_steps: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = 0.0002
    vol = 0.01
    returns = drift + vol * rng.standard_normal(n_steps)
    prices = 100.0 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({"close": prices})
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret_1"] = out["close"].pct_change()
    out["ret_5"] = out["close"].pct_change(5)
    out["ma_10"] = out["close"].rolling(10).mean()
    out["ma_30"] = out["close"].rolling(30).mean()
    out["ma_ratio"] = out["ma_10"] / out["ma_30"] - 1.0
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out = out.dropna().reset_index(drop=True)
    return out


def train_test_split_time(df: pd.DataFrame, train_ratio: float = 0.8) -> DataBundle:
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    return DataBundle(train_df=train_df, test_df=test_df)


def save_processed(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
