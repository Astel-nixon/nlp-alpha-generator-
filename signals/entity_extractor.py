# signals/entity_extractor.py
#
# Connects the MSc dissertation methodology here (Few-Shot Entity Extraction) 
# to financial signal generation.
#
# Goal: Identify the company, the event type, and the sentiment.
# Why: "Apple beats earnings" (Tradeable, Positive) vs. 
#      "Apple sues Samsung" (Not tradeable, Noisy).

import re
import json
import os
from dataclasses import dataclass, asdict
from typing import Optional
import warnings
warnings.filterwarnings("ignore")

# --- Event Taxonomy 
# Defines tradeability and conviction (weight) for different market events.

EVENT_TYPES = {
    "earnings_beat": {"tradeable": True, "weight": 1.0, "direction": "positive"},
    "earnings_miss": {"tradeable": True, "weight": 1.0, "direction": "negative"},
    "revenue_beat": {"tradeable": True, "weight": 0.8, "direction": "positive"},
    "revenue_miss": {"tradeable": True, "weight": 0.8, "direction": "negative"},
    "guidance_raised": {"tradeable": True, "weight": 0.9, "direction": "positive"},
    "guidance_lowered": {"tradeable": True, "weight": 0.9, "direction": "negative"},
    "merger_acquisition": {"tradeable": True, "weight": 0.7, "direction": "positive"},
    "executive_change": {"tradeable": True, "weight": 0.6, "direction": "negative"},
    "analyst_upgrade": {"tradeable": True, "weight": 0.5, "direction": "positive"},
    "analyst_downgrade": {"tradeable": True, "weight": 0.5, "direction": "negative"},
    "layoffs": {"tradeable": True, "weight": 0.4, "direction": "mixed"},
    "product_launch": {"tradeable": True, "weight": 0.4, "direction": "positive"},
    "legal_regulatory": {"tradeable": False, "weight": 0.2, "direction": "mixed"},
    "macro_general": {"tradeable": False, "weight": 0.1, "direction": "mixed"},
    "unknown": {"tradeable": False, "weight": 0.0, "direction": "neutral"},
}

@dataclass
class ExtractedEntity:
    ticker: str
    date: str
    headline: str
    event_type: str
    company: str
    key_person: Optional[str]
    tradeable: bool
    weight: float
    direction: str
    raw_sentiment: str
    confidence: float
    final_signal: int


# --- Rule-Based Event Classifier (Version 1)
# Fast, interpretable keyword mapping for basic extraction.

EARNINGS_BEAT_KEYWORDS = ["beats", "beat", "exceeds", "topped", "surpassed", "above estimates", "record revenue"]
EARNINGS_MISS_KEYWORDS = ["misses", "missed", "miss", "below estimates", "fell short", "worse than expected"]
GUIDANCE_RAISE_KEYWORDS = ["raises guidance", "raised guidance", "raised outlook", "lifted guidance"]
GUIDANCE_LOWER_KEYWORDS = ["lowers guidance", "lowered guidance", "cuts forecast", "warned"]
MERGER_KEYWORDS = ["acquires", "acquisition", "merger", "buys", "takeover"]
EXEC_CHANGE_KEYWORDS = ["ceo resigns", "cfo resigns", "steps down", "fired", "departs", "new ceo"]
ANALYST_UP_KEYWORDS = ["upgrade", "upgraded", "buy rating", "price target raised", "outperform"]
ANALYST_DOWN_KEYWORDS = ["downgrade", "downgraded", "sell rating", "underperform", "price target cut"]
LAYOFF_KEYWORDS = ["layoffs", "layoff", "job cuts", "workforce reduction", "restructuring"]
PRODUCT_KEYWORDS = ["launches", "launch", "unveils", "announces new", "releases"]
LEGAL_KEYWORDS = ["lawsuit", "sued", "fined", "penalty", "investigation", "probe", "antitrust"]

def classify_event_rule_based(headline: str) -> str:
    """Classifies events based on keyword heuristics. Order dictates priority."""
    h = headline.lower()

    if any(k in h for k in GUIDANCE_RAISE_KEYWORDS): return "guidance_raised"
    if any(k in h for k in GUIDANCE_LOWER_KEYWORDS): return "guidance_lowered"
    if any(k in h for k in EARNINGS_BEAT_KEYWORDS): return "earnings_beat"
    if any(k in h for k in EARNINGS_MISS_KEYWORDS): return "earnings_miss"
    if any(k in h for k in ANALYST_UP_KEYWORDS): return "analyst_upgrade"
    if any(k in h for k in ANALYST_DOWN_KEYWORDS): return "analyst_downgrade"
    if any(k in h for k in EXEC_CHANGE_KEYWORDS): return "executive_change"
    if any(k in h for k in MERGER_KEYWORDS): return "merger_acquisition"
    if any(k in h for k in LAYOFF_KEYWORDS): return "layoffs"
    if any(k in h for k in PRODUCT_KEYWORDS): return "product_launch"
    if any(k in h for k in LEGAL_KEYWORDS): return "legal_regulatory"

    return "unknown"


# --- LLM-Based Event Classifier (V2 - Few-Shot method)
# Direct application of MSc dissertation methodology.

FEW_SHOT_EXAMPLES = """
Classify the financial news headline into one of these event types:
earnings_beat, earnings_miss, guidance_raised, guidance_lowered,
merger_acquisition, executive_change, analyst_upgrade, analyst_downgrade,
layoffs, product_launch, legal_regulatory, macro_general, unknown.

Examples:
Headline: "Apple reports record quarterly revenue beating analyst estimates"
Event type: earnings_beat
Company: Apple
Key person: None

Headline: "Meta CEO Mark Zuckerberg announces 10000 job cuts"
Event type: layoffs
Company: Meta
Key person: Mark Zuckerberg

Now classify this headline:
Headline: "{headline}"
"""

def classify_event_llm(headline: str, model_fn=None) -> dict:
    """Uses few-shot prompting to extract structured entity relationships."""
    if model_fn is None:
        event_type = classify_event_rule_based(headline)
        return {"event_type": event_type, "company": "", "key_person": None}

    prompt = FEW_SHOT_EXAMPLES.format(headline=headline)

    try:
        response = model_fn(prompt)
        lines = response.strip().lower().split("\n")
        result = {"event_type": "unknown", "company": "", "key_person": None}

        for line in lines:
            if "event type:" in line:
                et = line.split("event type:")[-1].strip()
                if et in EVENT_TYPES:
                    result["event_type"] = et
            elif "company:" in line:
                result["company"] = line.split("company:")[-1].strip()
            elif "key person:" in line:
                kp = line.split("key person:")[-1].strip()
                result["key_person"] = None if kp in ["none", "n/a", ""] else kp

        return result

    except Exception as e:
        print(f"LLM classification failed: {e}. Falling back to rules.")
        event_type = classify_event_rule_based(headline)
        return {"event_type": event_type, "company": "", "key_person": None}


# --- Main Extraction Pipeline 

def extract_entities(df_news: "pd.DataFrame", finbert_pipeline=None, use_llm: bool = False, model_fn=None) -> list[ExtractedEntity]:
    """
    Core signal generation logic.
    Combines Event Context and FinBERT Sentiment to create a tradeable signal.
    """
    import pandas as pd
    entities = []

    for _, row in df_news.iterrows():
        headline = str(row.get("headline", ""))
        if len(headline) < 5:
            continue

        # 1. Event Classification (Who and What)
        if use_llm and model_fn is not None:
            llm_result = classify_event_llm(headline, model_fn)
            event_type = llm_result["event_type"]
            company = llm_result["company"]
            key_person = llm_result["key_person"]
        else:
            event_type = classify_event_rule_based(headline)
            company = str(row.get("ticker", ""))
            key_person = None

        event_info = EVENT_TYPES[event_type]

        # 2. Sentiment Scoring (FinBERT)
        raw_sentiment = "neutral"
        confidence = 0.5

        if finbert_pipeline is not None:
            try:
                text = headline
                if row.get("body") and len(str(row["body"])) > 10:
                    text = headline + " " + str(row["body"])[:200]
                
                result = finbert_pipeline(text[:512], truncation=True)[0]
                raw_sentiment = result["label"].lower()
                confidence = result["score"]
            except Exception:
                pass

        # 3. Alpha Generation: Integrating Context and Sentiment
        final_signal = 0

        # We demand high confidence from the NLP model to trade
        if event_info["tradeable"] and confidence > 0.65:
            expected_dir = event_info["direction"]
            
            # The sentiment MUST validate the event taxonomy
            if expected_dir == "positive" and raw_sentiment == "positive":
                final_signal = 1
            elif expected_dir == "negative" and raw_sentiment == "negative":
                final_signal = -1
            elif expected_dir == "mixed":
                if raw_sentiment == "positive": final_signal = 1
                if raw_sentiment == "negative": final_signal = -1

        entities.append(ExtractedEntity(
            ticker=str(row.get("ticker", "")),
            date=str(row.get("date", ""))[:10],
            headline=headline,
            event_type=event_type,
            company=company or str(row.get("ticker", "")),
            key_person=key_person,
            tradeable=event_info["tradeable"],
            weight=event_info["weight"],
            direction=event_info["direction"],
            raw_sentiment=raw_sentiment,
            confidence=round(confidence, 4),
            final_signal=final_signal,
        ))

    return entities

if __name__ == "__main__":
    import pandas as pd
    from transformers import pipeline as hf_pipeline

    news_path = "data/news/all_news.csv"
    if not os.path.exists(news_path):
        print("Run scraper/news_scraper.py first.")
    else:
        df_news = pd.read_csv(news_path).head(50)
        
        print("Loading FinBERT...")
        finbert = hf_pipeline("text-classification", model="ProsusAI/finbert", device=-1, truncation=True, max_length=512)

        print("Extracting entities...")
        entities = extract_entities(df_news, finbert_pipeline=finbert)

        os.makedirs("data", exist_ok=True)
        records = [asdict(e) for e in entities]
        pd.DataFrame(records).to_csv("data/entities.csv", index=False)
        print("Saved to data/entities.csv")