# NLP Alpha Signal Generator

Extracts systematic trading signals from financial news using FinBERT sentiment analysis and LLM-based entity relation extraction. Built on methodology developed during my MSc dissertation on *Faithful Summarization and Entity Relation Extraction in Large Language Models* (University of Bristol, 2024).

**Live dashboard: `streamlit run dashboard/app.py`



## The Core Idea behind it

Financial news contains structured information and earnings beats, management changes, analyst upgrades that moves stock prices. The challenge is converting unstructured text into a quantifiable, backtestable signal.

Two problems to solve:

**Problem 1 — Sentiment alone isn't enough.** Generic sentiment models treat "Apple sues Samsung" and "Apple beats earnings" the same way (both could score "negative"). But one is a much stronger trading signal than the other.

**Problem 2 — Not all events are tradeable.** Legal disputes and macroeconomic commentary are noisy. Earnings surprises and guidance changes have consistent, predictable effects.

**Solution:** Classify the "event type" first, then apply sentiment within that event context. Only trade events where the relationship between sentiment and price direction is reliable.

---

## Connection to MSc Dissertation

My dissertation (*Entity Relation Extraction in LLMs*, Bristol 2024) showed that:
- Zero-shot LLM extraction misses most entities
- Few-shot examples dramatically improve extraction accuracy
- NLI validation (ChatGPT scoring) confirmed the improvement

This project applies the same pipeline to financial text:

| Dissertation | This Project |
|---|---|
| BBC news articles | Financial news (Finnhub, Yahoo, Reuters) |
| Extract who/what/relationship | Extract company/event_type/direction |
| Evaluate with NLI scoring | Evaluate with Information Coefficient |
| Compare zero/one/few-shot | Compare rule-based vs LLM extraction |

---

## Pipeline

```
Financial News
      │
      ▼
[News Scraper]          Finnhub API + Yahoo Finance RSS + Reuters RSS
      │
      ▼
[Entity Extractor]      Event type classification (earnings/M&A/guidance/...)
      │                 FinBERT sentiment score
      │                 Few-shot LLM verification (same method as dissertation)
      ▼
[Signal Builder]        Weighted aggregation → daily signal per ticker
      │                 Signal = event_weight × sentiment_direction × confidence
      ▼
[Backtest Engine]       Information Coefficient, hit rate, signal decay
      │
      ▼
[Streamlit Dashboard]   Live news feed + signals + performance charts
```

---

## Event Type Taxonomy

Not all news is equal. Each event type carries a tradeable flag and signal weight:

| Event Type | Tradeable | Weight | Expected Direction |
|---|---|---|---|
| earnings_beat | ✓ | 1.0 | positive |
| earnings_miss | ✓ | 1.0 | negative |
| guidance_raised | ✓ | 0.9 | positive |
| guidance_lowered | ✓ | 0.9 | negative |
| merger_acquisition | ✓ | 0.7 | positive |
| executive_change | ✓ | 0.6 | negative |
| analyst_upgrade | ✓ | 0.5 | positive |
| analyst_downgrade | ✓ | 0.5 | negative |
| layoffs | ✓ | 0.4 | mixed |
| legal_regulatory | ✗ | 0.2 | — |
| macro_general | ✗ | 0.1 | — |

---

## Evaluation Metrics

### Information Coefficient (IC)
Spearman rank correlation between the signal and forward return. The standard metric at quantitative hedge funds for evaluating alpha factors.

$$IC = \text{Spearman}(\text{signal}_t, \text{return}_{t+h})$$

| IC | Interpretation |
|---|---|
| < 0.02 | No signal |
| 0.02–0.05 | Weak, marginal |
| 0.05–0.10 | Useful signal |
| > 0.10 | Strong signal |

Most published factors have IC in the 0.03–0.08 range. News-based signals tend to be stronger at short horizons (1–3 days) and decay quickly.

### Signal Decay
IC computed at horizons 1d through 15d. A well-behaved signal should show peak IC at 1–2 days and decay toward zero by day 10. This tells you the optimal holding period.

### t-statistic on IC
$$t = IC \times \sqrt{\frac{n-2}{1 - IC^2}}$$

With $|t| > 2$ we can reject the null hypothesis that IC = 0 at 95% confidence.

### Hit Rate
Fraction of signals where direction was correct. Random baseline = 50%. Consistent 52–55% is meaningful at scale.

---

## Project Structure

```
nlp-alpha/
├── v1_finbert_baseline.py      # baseline: raw sentiment, no entity extraction
├── scraper/
│   └── news_scraper.py         # Finnhub + Yahoo + Reuters
├── signals/
│   ├── entity_extractor.py     # event classification + FinBERT + signal
│   └── signal_builder.py       # aggregate to daily ticker signal
├── backtest/
│   └── event_backtest.py       # IC, hit rate, decay, PnL simulation
├── dashboard/
│   └── app.py                  # Streamlit live dashboard
├── data/                       # cached CSVs (auto-created)
├── results/                    # output charts + metrics
├── utils.py
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# step 1: baseline (no scraping needed)
python v1_finbert_baseline.py

# step 2: scrape real news
# optional: set FINNHUB_KEY env variable for more data
# get free key at https://finnhub.io
export FINNHUB_KEY=your_key_here
python scraper/news_scraper.py

# step 3: extract entities + build signals
python signals/entity_extractor.py
python signals/signal_builder.py

# step 4: backtest
python backtest/event_backtest.py

# step 5: launch dashboard
streamlit run dashboard/app.py
```

---

## Data Sources

| Source | Type | Auth | Cost |
|---|---|---|---|
| Finnhub | Ticker-specific news, structured | Free API key | Free tier |
| Yahoo Finance RSS | Ticker-specific headlines | None | Free |
| Reuters RSS | General financial news | None | Free |
| yfinance | Price data for backtesting | None | Free |

---

## Limitations

**Short-horizon only.** News signals decay within 1–3 days. This is not a long-term factor — it requires daily rebalancing and has higher turnover costs.

**Event classification accuracy.** The rule-based classifier misses nuanced headlines. The LLM classifier is more accurate but requires an API key. Real production systems use fine-tuned models trained on labeled financial news (e.g. FinBERT-NER).

**Lookahead in backtesting.** We use the close price on the day of the article as entry. In practice, articles arrive at various times during the day — intraday data would give a more accurate picture.

**Article volume.** Free sources provide limited historical depth. A production version would use Bloomberg Terminal, Refinitiv, or Benzinga Pro for full coverage.

---

## Extensions

- [ ] Fine-tune FinBERT on labeled financial event data
- [ ] Add earnings call transcript analysis (quarterly, high alpha)  
- [ ] Combine with regime filter from regime-momentum project
- [ ] AWS Lambda deployment for real-time signal generation
- [ ] Interactive Brokers integration for automated execution

---

## Tech Stack

- Python 3.10+
- `transformers` (HuggingFace) — FinBERT
- `feedparser` — RSS scraping
- `yfinance` — price data
- `scipy` — Spearman IC, t-test
- `streamlit` — dashboard
- `pandas`, `numpy`, `matplotlib`

---

*Part of a personal quant and data science research portfolio. Not financial advice in anyway.*
