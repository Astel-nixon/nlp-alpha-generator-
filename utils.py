# utils.py
# Shared helpers for price fetching, caching, and quantitative metrics.
# Kept separate to ensure the signal generation and backtesting logic remains clean.

import os
import time
import json
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timezone

# Suppressing warnings to keep the backtest console output clean, 
# particularly from expected Pandas SettingWithCopy warnings during matrix operations.
import warnings
warnings.filterwarnings("ignore")


#  Price Data Module 

def fetch_prices(tickers, start_date="2022-01-01", end_date="2024-01-01", cache_dir="data/prices/"):
    """
    Pulls daily OHLCV for a list of tickers via yfinance.
    Caches to CSV to prevent redundant API calls on subsequent backtest runs.
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("Please install yfinance: pip install yfinance")

    os.makedirs(cache_dir, exist_ok=True)
    dfs = {}

    for ticker in tickers:
        path = os.path.join(cache_dir, f"{ticker}_{start_date[:4]}.csv")
        
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        else:
            print(f"Fetching {ticker}...")
            raw = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
            
            if raw.empty:
                print(f"Warning: No data found for {ticker}")
                continue
                
            raw.to_csv(path)
            df = raw
            
        dfs[ticker] = df["Close"].rename(ticker)

    # Combine all individual ticker series into a single price matrix
    prices = pd.DataFrame(dfs).dropna(how="all")
    prices.index = pd.to_datetime(prices.index)
    
    return prices


def get_forward_returns(prices, horizons=[1, 5, 10]):
    """
    Computes forward returns at multiple horizons to test signal validity.
    Horizon=1 represents the return from today's close to tomorrow's close.
    """
    result = {}
    for h in horizons:
        # CRITICAL: Negative shift aligns today's signal with tomorrow's return.
        # Failing to shift introduces catastrophic lookahead bias.
        fwd = prices.pct_change(h).shift(-h)  
        fwd.columns = [f"{col}_fwd{h}d" for col in fwd.columns]
        result[h] = fwd
        
    return result


# -- Quantitative Metrics
# IC (Information Coefficient) is the standard metric for evaluating alpha signals.
# IC > 0.05 is considered useful, IC > 0.10 is exceptionally strong.

def information_coefficient(signal: pd.Series, forward_return: pd.Series) -> float:
    """
    Calculates the Spearman rank correlation between the signal and forward return.
    Ensures strict index alignment before computation.
    """
    from scipy.stats import spearmanr
    
    # Drop NaNs to ensure arrays are perfectly aligned before calculating correlation
    aligned = pd.concat([signal, forward_return], axis=1).dropna()
    
    if len(aligned) < 10:
        return np.nan
        
    ic, _ = spearmanr(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(ic)


def rolling_ic(signal: pd.Series, forward_return: pd.Series, window: int = 60) -> pd.Series:
    """
    Computes a rolling Information Coefficient to evaluate signal stability over time.
    """
    from scipy.stats import spearmanr
    aligned = pd.concat([signal, forward_return], axis=1).dropna()
    
    ics = []
    dates = []
    
    for i in range(window, len(aligned)):
        window_data = aligned.iloc[i-window:i]
        ic, _ = spearmanr(window_data.iloc[:, 0], window_data.iloc[:, 1])
        ics.append(ic)
        dates.append(aligned.index[i])
        
    return pd.Series(ics, index=dates)


def hit_rate(signal: pd.Series, forward_return: pd.Series) -> float:
    """
    Calculates the percentage of times the signal direction matched the return direction.
    """
    aligned = pd.concat([signal, forward_return], axis=1).dropna()
    aligned.columns = ["signal", "fwd_ret"]
    
    # Only evaluate days where the model took a directional view
    active = aligned[aligned["signal"] != 0]
    if len(active) == 0:
        return np.nan
        
    hits = (np.sign(active["signal"]) == np.sign(active["fwd_ret"])).mean()
    return float(hits)


def signal_decay(signal: pd.Series, prices: pd.DataFrame, ticker: str, max_horizon: int = 15) -> pd.DataFrame:
    """
    Computes IC across progressive horizons to determine optimal holding periods.
    Standard news signals typically decay toward 0 within 1 to 3 days.
    """
    results = []
    for h in range(1, max_horizon + 1):
        fwd = prices[ticker].pct_change(h).shift(-h)
        ic = information_coefficient(signal, fwd)
        results.append({"horizon_days": h, "IC": round(ic, 4)})
        
    return pd.DataFrame(results)


# -- Infrastructure Helpers 

def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def cache_exists(path):
    return os.path.exists(path)


# --- Performance Analytics

def compute_metrics(equity: pd.Series, ann_factor=252) -> dict:
    """
    Calculates standard portfolio performance metrics from an equity curve.
    """
    eq = equity.dropna().values
    ret = pd.Series(eq).pct_change().dropna().values
    
    if len(ret) == 0:
        return {}
        
    total = (eq[-1] / eq[0] - 1) * 100
    ann = ((eq[-1] / eq[0]) ** (ann_factor / len(ret)) - 1) * 100
    sharpe = ret.mean() / ret.std() * np.sqrt(ann_factor) if ret.std() > 0 else 0
    
    rm = np.maximum.accumulate(eq)
    max_dd = ((eq - rm) / rm).min() * 100
    
    # Standard dictionary formatting without AI-style vertical alignment
    return {
        "total_return_pct": round(total, 2),
        "ann_return_pct": round(ann, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd, 2)
    }