# v1_finbert_baseline.py
# Baseline Model: Raw FinBERT Sentiment without Entity Extraction
#
# The Hypothesis: If FinBERT categorizes a headline as "positive", we go LONG, else
#                 If "negative", we go SHORT.
#
# The Flaw (Why v2 exists): This naive approach ignores WHAT the news is about.
# It treats a highly tradeable event (e.g., Earnings Beat) exactly the same 
# as a noisy, non-tradeable event (e.g., Patent Lawsuit), simply because 
# both might trigger a strong sentiment score.

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

import warnings
warnings.filterwarnings("ignore")

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# --- Load FinBERT 
# Using the ProsusAI version, which is the standard for financial research.
# Downloads ~440MB on the first run, then caches locally.

print("Loading FinBERT pipeline...")
finbert = pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    tokenizer="ProsusAI/finbert",
    device=-1,  # Set to 0 if executing on a machine with a GPU
    truncation=True,
    max_length=512,
)
print("FinBERT loaded successfully.")

#  Sample Headlines ---
# A hardcoded dataset to validate the pipeline mechanics.
# In the production v2 pipeline, this is replaced by the news_scraper.py module.

SAMPLE_HEADLINES = [
    {"ticker": "AAPL", "date": "2023-02-03", "text": "Apple reports record quarterly revenue beating analyst estimates"},
    {"ticker": "AAPL", "date": "2023-05-05", "text": "Apple iPhone sales disappoint as China demand weakens"},
    {"ticker": "MSFT", "date": "2023-01-25", "text": "Microsoft cloud revenue surges beating Wall Street forecasts"},
    {"ticker": "MSFT", "date": "2023-04-26", "text": "Microsoft reports strong earnings as Azure growth accelerates"},
    {"ticker": "GOOGL", "date": "2023-02-02", "text": "Alphabet misses revenue estimates as advertising market weakens"},
    {"ticker": "GOOGL", "date": "2023-04-25", "text": "Google parent Alphabet beats profit forecasts on ad recovery"},
    {"ticker": "META", "date": "2023-02-01", "text": "Meta reports revenue miss as advertising slowdown continues"},
    {"ticker": "AMZN", "date": "2023-04-27", "text": "Amazon profit surges beating estimates on AWS cloud strength"},
]

df = pd.DataFrame(SAMPLE_HEADLINES)
df["date"] = pd.to_datetime(df["date"])

# --- Run FinBERT Inference

print("\nRunning FinBERT inference on sample headlines...")
results = finbert(df["text"].tolist(), batch_size=8)

df["sentiment"] = [r["label"].lower() for r in results]
df["confidence"] = [round(r["score"], 4) for r in results]

# - Signal Generation 
# Only take a position when the model's confidence exceeds a strict threshold.
# This filters out ambiguous text.

CONFIDENCE_THRESHOLD = 0.70

df["signal"] = 0
df.loc[(df["sentiment"] == "positive") & (df["confidence"] > CONFIDENCE_THRESHOLD), "signal"] = 1
df.loc[(df["sentiment"] == "negative") & (df["confidence"] > CONFIDENCE_THRESHOLD), "signal"] = -1

print("\n--- V1 Signal Output ---")
print(df[["date", "ticker", "text", "sentiment", "confidence", "signal"]].to_string(index=False))

df.to_csv("data/v1_signals.csv", index=False)

# -- Sanity Check: Directional Price Move 
# A manual check to see if the raw sentiment direction matches the T + 1 price return.
# Full statistical Information Coefficient (IC) logic resides in event_backtest.py.

print("\n--- Sanity Check: Signal vs Next-Day Price Move ---")
try:
    from utils import fetch_prices
    tickers = df["ticker"].unique().tolist()
    prices = fetch_prices(tickers, start_date="2023-01-01", end_date="2024-01-01")

    hits = 0
    misses = 0
    
    for _, row in df.iterrows():
        if row["signal"] == 0:
            continue
            
        date = row["date"]
        ticker = row["ticker"]
        
        if ticker not in prices.columns:
            continue
            
        # Edge Case: Find the next available trading day (handling weekends/holidays)
        future_dates = prices.index[prices.index > date]
        if len(future_dates) == 0:
            continue
            
        next_day = future_dates[0]
        ret = (prices.loc[next_day, ticker] / prices.loc[date, ticker] - 1) * 100
        
        # Did the signal direction match the return direction?
        correct = (row["signal"] > 0 and ret > 0) or (row["signal"] < 0 and ret < 0)
        status = "✓" if correct else "✗"
        
        if correct:
            hits += 1
        else:
            misses += 1
            
        print(f"  {status}  {ticker} {date.date()} | Signal: {row['signal']:+d} | Next Day Return: {ret:+.2f}% | Model: {row['sentiment']} ({row['confidence']:.2f})")

    total_trades = hits + misses
    if total_trades > 0:
        hit_rate = (hits / total_trades) * 100
        print(f"\n  Hit Rate: {hits}/{total_trades} = {hit_rate:.0f}%")
        print("  (Random baseline is 50%. This demonstrates basic viability, but lacks statistical rigor without V2's entity extraction.)")

except Exception as e:
    print(f"  Could not execute price check: {e}")
    print("  Ensure yfinance is installed and network is available.")

# --- V1 Limitations & Project Justification 
print("\n--- V1 Limitations (Solved by V2 Pipeline) ---")
print("1. Context Blindness: Treats 'Apple sues Samsung' the same as 'Apple beats earnings'.")
print("2. Source Naivety: Uses hardcoded headlines instead of live scraping.")
print("3. No Signal Decay: Does not calculate optimal holding periods.")
print("-> Moving to v2 (entity_extractor.py + event_backtest.py) solves these issues.")