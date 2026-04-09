# signals and signal_builder.py
# Takes entity extraction output and aggregates it into one daily signal per ticker.

import pandas as pd
import numpy as np
import os

# --- Signal Thresholds 
LONG_THRESHOLD  =  0.30    # Weighted signal above this   -> go long
SHORT_THRESHOLD = -0.30    # Weighted signal below this -> go short

def build_daily_signals(entities_df: pd.DataFrame, long_threshold: float = LONG_THRESHOLD, short_threshold: float = SHORT_THRESHOLD) -> pd.DataFrame:
    """
    Aggregates article-level entities into a single daily signal per ticker.
    Resolves conflicting news on the same day using weighted normalisation.
    """
    df = entities_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Step 1: Filter out the noise and only keep tradeable events with a directional view.
    tradeable = df[(df["tradeable"] == True) & (df["final_signal"] != 0)].copy()

    if len(tradeable) == 0:
        print("Warning: No tradeable signals found in the dataset.")
        return pd.DataFrame()

    # Step 2: Calculate the absolute power of each article
    
    # Base direction (+/- 1) * Event Importance (0.1 to 1.0) * NLP Conviction (0 to 1.0)
    tradeable["weighted_signal"] = tradeable["final_signal"] * tradeable["weight"] * tradeable["confidence"]

    # Step 3: Aggregate conflicts by ticker and date
    grouped = tradeable.groupby(["date", "ticker"])

    # Standard Pandas aggregation — avoiding AI-style vertical alignment
    agg = grouped.agg(
        raw_signal=("weighted_signal", "sum"),
        n_articles=("headline", "count"),
        avg_confidence=("confidence", "mean"),
        dominant_event=("event_type", lambda x: x.value_counts().index[0])
    ).reset_index()

    # Step 4: Normalise by volume
    # Dividing by the square root of article count prevents 10 repetitive 
    # minor articles from mathematically overpowering 1 major earnings article.
    agg["signal_strength"] = agg["raw_signal"] / np.sqrt(agg["n_articles"])

    # Step 5: Discretise into a final trading view
    agg["signal"] = 0
    agg.loc[agg["signal_strength"] > long_threshold, "signal"] = 1
    agg.loc[agg["signal_strength"] < short_threshold, "signal"] = -1

    return agg.sort_values(["date", "ticker"]).reset_index(drop=True)