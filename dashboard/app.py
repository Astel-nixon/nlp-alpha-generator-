# dashboard/app.py
# Streamlit dashboard — live news + NLP signals
# Run using: streamlit run dashboard/app.py

import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

# Ensure imports work from the dashboard subdirectory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(page_title="NLP Alpha Dashboard", page_icon="📰", layout="wide")

# --- Custom Styling used 
st.markdown("""
<style>
    .main { background-color: #0d1117; }
    .stMetric { background-color: #161b22; padding: 10px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

st.title("📰 NLP Alpha Signal Dashboard")
st.caption("Financial news -> Entity extraction -> Trading signals")

# -- Data Loading & Caching 
# Caching prevents the app from reloading CSVs from disk on every UI interaction.

@st.cache_data(ttl=300)
def load_signals():
    path = "data/daily_signals.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"])

@st.cache_data(ttl=300)
def load_news():
    path = "data/news/all_news.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"])

@st.cache_data(ttl=300)
def load_entities():
    path = "data/entities.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"])

@st.cache_data(ttl=300)
def load_equity():
    path = "results/nlp_equity.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, index_col=0, parse_dates=True)

signals = load_signals()
news = load_news()
entities = load_entities()
equity = load_equity()

# --- Sidebar Filters

st.sidebar.header("Filters")

if signals is not None:
    tickers = sorted(signals["ticker"].dropna().unique())
    selected_tickers = st.sidebar.multiselect("Tickers", tickers, default=tickers[:5])
    show_only_signals = st.sidebar.checkbox("Show only active signals", value=True)
else:
    selected_tickers = []
    show_only_signals = False

st.sidebar.markdown("---")
st.sidebar.markdown("**About this project**")
st.sidebar.markdown("""
Extracts trading signals from financial news using:
- "FinBERT" for financial sentiment.
- Entity extraction this to classify event types (earnings, M&A, guidance, executive changes).
- Signal strength weighted by event type importance.

Built on methodology from MSc dissertation:
backbone:- Faithful Summarization and Entity Relation Extraction in LLMs
""")

# --- Current Signals Panel 

st.subheader("📊 Current Signals")

if signals is not None and len(signals) > 0:
    # Isolating the most recent chronological signal for each ticker
    latest = signals.sort_values("date").groupby("ticker").last().reset_index()

    if selected_tickers:
        latest = latest[latest["ticker"].isin(selected_tickers)]

    if show_only_signals:
        latest = latest[latest["signal"] != 0]

    # Generating dynamic metric columns
    cols = st.columns(min(len(latest), 5))
    for i, (_, row) in enumerate(latest.iterrows()):
        if i >= 5:
            break
            
        with cols[i % 5]:
            signal_val = row["signal"]
            if signal_val > 0:
                delta_str = "▲ LONG"
                delta_color = "normal"
            elif signal_val < 0:
                delta_str = "▼ SHORT"
                delta_color = "inverse"
            else:
                delta_str = "— FLAT"
                delta_color = "off"

            st.metric(
                label=row["ticker"],
                value=row.get("dominant_event", ""),
                delta=delta_str,
                delta_color=delta_color,
            )
            st.caption(f"Conf: {row.get('avg_confidence', 0):.2f} | n={int(row.get('n_articles', 0))}")
else:
    st.info("No signal data found. Run the full quantitative pipeline first.")

st.divider()

# --- Two Column Layout: News Feed and Equity Curve

left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.subheader("📰 Recent News & Signals")

    if entities is not None and len(entities) > 0:
        disp = entities.copy()
        if selected_tickers:
            disp = disp[disp["ticker"].isin(selected_tickers)]
        if show_only_signals:
            disp = disp[disp["final_signal"] != 0]

        disp = disp.sort_values("date", ascending=False).head(30)

        for _, row in disp.iterrows():
            signal = row["final_signal"]
            if signal > 0:
                badge = "🟢 LONG"
            elif signal < 0:
                badge = "🔴 SHORT"
            else:
                badge = "⚪ FLAT"

            tradeable = "✓" if row.get("tradeable") else "✗"
            event = row.get("event_type", "unknown")
            conf = row.get("confidence", 0)
            date = str(row.get("date", ""))[:10]

            with st.expander(f"{badge} **{row['ticker']}** | {event} | {date}"):
                st.write(f"**Headline:** {row['headline']}")
                st.write(f"**Sentiment:** {row.get('raw_sentiment','')} (Confidence: {conf:.2f})")
                st.write(f"**Tradeable:** {tradeable}")
    else:
        st.info("Run entity_extractor.py to populate the news feed.")

with right_col:
    st.subheader("📈 Strategy Equity Curve")

    if equity is not None and len(equity) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        
        ax.plot(equity.index, equity.values, color="#81c784", lw=1.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.tick_params(colors="#aaa")
        ax.spines[:].set_color("#21262d")
        ax.yaxis.grid(True, color="#21262d", lw=0.4)
        ax.set_title("NLP Signal Strategy", color="#ccc")
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Display Quick Metrics
        eq_vals = equity.values.flatten()
        total_ret = (eq_vals[-1] / eq_vals[0] - 1) * 100
        st.metric("Total Return", f"{total_ret:.1f}%")
    else:
        st.info("Run event_backtest.py to generate equity curve.")

    # IC by Event Type Chart
    st.subheader("🎯 IC by Event Type")
    ic_path = "results/ic_by_event.csv"
    
    if os.path.exists(ic_path):
        ic_df = pd.read_csv(ic_path)
        if len(ic_df) > 0:
            fig2, ax2 = plt.subplots(figsize=(7, 4))
            fig2.patch.set_facecolor("#0d1117")
            ax2.set_facecolor("#161b22")
            
            colors = ["#4caf50" if v > 0 else "#f44336" for v in ic_df["avg_IC"]]
            ax2.barh(ic_df["event_type"], ic_df["avg_IC"], color=colors, alpha=0.8)
            ax2.axvline(0, color="#555", lw=0.8)
            ax2.tick_params(colors="#aaa", labelsize=8)
            ax2.spines[:].set_color("#21262d")
            ax2.set_title("Information Coefficient by Event", color="#ccc")
            
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()
    else:
        st.info("Run event_backtest.py to generate IC analysis.")