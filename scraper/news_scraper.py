# scraper/news_scraper.py
# Pulls financial news from free sources — no API key needed for most of these.
#
# Sources used:
#   1. Finnhub free tier used: Structured news with ticker tags (Avg:- 100 req/min free).
#   2. Yahoo Finance RSS: Headline + summary and  no rate limits.
#   3. Reuters RSS: Good quality financial news.
#
# All stored as: {ticker, date, headline, body, source}
# Cached to data/news/ as JSON to prevent re-scraping on every run.
#
# Note that Finnhub requires a free API key (https://finnhub.io)
# If unavailable, the Yahoo and Reuters feeds will still function mostly.

import os
import json
import time
import requests
import feedparser
import pandas as pd
from datetime import datetime, timedelta, timezone
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings("ignore")

os.makedirs("data/news", exist_ok=True)

# -- Configuration 

# Paste free key here or set as environment variable FINNHUB_KEY
FINNHUB_KEY = os.environ.get("FINNHUB_KEY", "")

# Tickers we want news for
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN",
    "NVDA", "TSLA", "JPM", "GS", "NFLX"
]

# How many days back to pull
LOOKBACK_DAYS = 365


# --- Source 1: Finnhub API

def fetch_finnhub(ticker: str, days_back: int = 365) -> list:
    """
    Pulls historical company news from Finnhub.
    Requires a free API key set as an environment variable.
    """
    if not FINNHUB_KEY:
        return []

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)

    url = "https://finnhub.io/api/v1/company-news"
    params = {
        "symbol": ticker,
        "from": start.strftime("%Y-%m-%d"),
        "to": end.strftime("%Y-%m-%d"),
        "token": FINNHUB_KEY,
    }

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        articles = r.json()
    except Exception as e:
        print(f"Finnhub error for {ticker}: {e}")
        return []

    results = []
    for article in articles:
        results.append({
            "ticker": ticker,
            "date": datetime.fromtimestamp(article.get("datetime", 0), tz=timezone.utc).strftime("%Y-%m-%d"),
            "headline": article.get("headline", ""),
            "body": article.get("summary", ""),
            "source": article.get("source", "finnhub"),
            "url": article.get("url", "")
        })

    # Respect rate limits for free tier
    time.sleep(0.7)   
    return results


# --- Source 2: Yahoo Finance RSS

def fetch_yahoo_rss(ticker: str) -> list:
    """
    Yahoo Finance has an RSS feed for every ticker.
    No API key, no rate limits, good quality.
    Downside: only gives ~20 most recent articles.
    """
    url = f"https://finance.yahoo.com/rss/headline?s={ticker}"
    try:
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"Yahoo RSS error for {ticker}: {e}")
        return []

    results = []
    for entry in feed.entries:
        # Parse date safely
        try:
            date = datetime(*entry.published_parsed[:6]).strftime("%Y-%m-%d")
        except Exception:
            date = datetime.now().strftime("%Y-%m-%d")

        # Strip HTML from summary
        body = ""
        if hasattr(entry, "summary"):
            body = BeautifulSoup(entry.summary, "html.parser").get_text()

        results.append({
            "ticker": ticker,
            "date": date,
            "headline": entry.get("title", ""),
            "body": body,
            "source": "yahoo_finance",
            "url": entry.get("link", "")
        })

    return results


# --- Source 3: Reuters RSS 

def fetch_reuters_rss() -> list:
    """
    Reuters business/finance RSS — not ticker-specific but high quality.
    We will match articles to tickers by scanning the headline for company names.
    """
    feeds = [
        "https://feeds.reuters.com/reuters/businessNews",
        "https://feeds.reuters.com/reuters/technologyNews",
    ]

    results = []
    for feed_url in feeds:
        try:
            feed = feedparser.parse(feed_url)
        except Exception:
            continue

        for entry in feed.entries:
            try:
                date = datetime(*entry.published_parsed[:6]).strftime("%Y-%m-%d")
            except Exception:
                date = datetime.now().strftime("%Y-%m-%d")

            body = ""
            if hasattr(entry, "summary"):
                body = BeautifulSoup(entry.summary, "html.parser").get_text()

            results.append({
                "ticker": None,  # Will be filled by ticker matching downstream
                "date": date,
                "headline": entry.get("title", ""),
                "body": body,
                "source": "reuters",
                "url": entry.get("link", "")
            })

    return results


# --- Ticker Matching for Reuters 
# Maps company names to tickers so we can assign general articles.

COMPANY_TICKER_MAP = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "meta": "META",
    "facebook": "META",
    "amazon": "AMZN",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "netflix": "NFLX",
    "jpmorgan": "JPM",
    "goldman": "GS",
}

def match_ticker(headline: str, body: str = "") -> str | None:
    text = (headline + " " + body).lower()
    for name, ticker in COMPANY_TICKER_MAP.items():
        if name in text:
            return ticker
    return None


# --- Main Fetch Function

def fetch_all_news(tickers=None, use_cache=True) -> pd.DataFrame:
    """
    Fetches news from all sources, deduplicates, and returns a clean DataFrame.
    Caches result so re-runs are instantaneous.
    """
    tickers = tickers or DEFAULT_TICKERS
    cache_path = "data/news/all_news.csv"

    if use_cache and os.path.exists(cache_path):
        print(f"Loading cached news from {cache_path}")
        df = pd.read_csv(cache_path, parse_dates=["date"])
        print(f"{len(df)} articles loaded.")
        return df

    all_articles = []

    # 1. Finnhub (ticker-specific and highest quality)
    if FINNHUB_KEY:
        print("Fetching from Finnhub...")
        for ticker in tickers:
            print(f"{ticker}...", end=" ", flush=True)
            articles = fetch_finnhub(ticker, LOOKBACK_DAYS)
            all_articles.extend(articles)
            print(f"{len(articles)} articles")
    else:
        print("No FINNHUB_KEY set — skipping Finnhub.")
        print("Get a free key at https://finnhub.io")

    # 2. Yahoo RSS (ticker-specific and mainly recent only)
    print("\nFetching from Yahoo Finance RSS...")
    for ticker in tickers:
        articles = fetch_yahoo_rss(ticker)
        all_articles.extend(articles)
        print(f"{ticker}: {len(articles)} articles")
        time.sleep(0.3)

    # 3. Reuters (general market news and requires ticker matching)
    print("\nFetching from Reuters RSS...")
    reuters = fetch_reuters_rss()
    for article in reuters:
        article["ticker"] = match_ticker(article["headline"], article["body"])
        
    # Only keep Reuters articles that successfully matched a ticker
    reuters = [a for a in reuters if a["ticker"] is not None]
    all_articles.extend(reuters)
    print(f"{len(reuters)} articles matched to tickers.")

    # --- Core Data Engineering 
    
    # Build dataframe
    df = pd.DataFrame(all_articles)
    df["date"] = pd.to_datetime(df["date"])

    # Edge Case Handling: Deduplicate on headline and date to prevent signal inflation
    df = df.drop_duplicates(subset=["headline", "date"])

    # Drop rows with empty or malformed headlines
    df = df[df["headline"].str.len() > 10].reset_index(drop=True)

    # Sort chronologically for the backtester
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    df.to_csv(cache_path, index=False)
    print(f"\nSaved {len(df)} articles to {cache_path}")

    return df


# --- Entry Point

if __name__ == "__main__":
    df = fetch_all_news(use_cache=False)

    print("\n--- News Dataset Summary ---")
    print(f"Total articles : {len(df)}")
    print(f"Date range     : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Tickers        : {sorted(df['ticker'].dropna().unique())}")
    
    print("\nArticles per ticker:")
    print(df['ticker'].value_counts().to_string())
    
    print("\nSources:")
    print(df['source'].value_counts().to_string())
    
    print("\nSample headlines:")
    print(df[["date", "ticker", "headline"]].head(10).to_string(index=False))