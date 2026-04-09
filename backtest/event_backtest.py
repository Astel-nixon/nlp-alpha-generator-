# backtest/event_backtest.py
# Tests whether the NLP signal predicts stock returns.
#
# Standard quant metrics for evaluating alpha signals:
#   Information Coefficient (IC): Spearman rank correlation between signal and forward return.
#   Hit Rate: % of times signal direction was correct.
#   Signal Decay: IC at 1d, 2d, 5d, 10d horizons to determine holding period.
#   t-statistic: Is the IC significantly different from zero?

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from utils import (fetch_prices, get_forward_returns,
                   information_coefficient, rolling_ic,
                   hit_rate, signal_decay, compute_metrics)

os.makedirs("results", exist_ok=True)


# --- Data Ingestion 

def load_data(signals_path="data/daily_signals.csv", start_date="2022-01-01", end_date="2024-06-01"):
    """Loads cached signals and fetches corresponding price data."""
    if not os.path.exists(signals_path):
        raise FileNotFoundError(
            f"{signals_path} not found. Run the full pipeline first:\n"
            "  python scraper/news_scraper.py\n"
            "  python signals/entity_extractor.py\n"
            "  python signals/signal_builder.py"
        )

    signals = pd.read_csv(signals_path, parse_dates=["date"])
    tickers = signals["ticker"].dropna().unique().tolist()

    print(f"Loading prices for {len(tickers)} tickers...")
    prices = fetch_prices(tickers, start_date=start_date, end_date=end_date)

    return signals, prices


# - IC Analysis ---

def run_ic_analysis(signals: pd.DataFrame, prices: pd.DataFrame, horizons=[1, 2, 3, 5, 10]) -> dict:
    """
    Computes IC at multiple forward return horizons for each ticker
    and overall (pooled across all tickers).
    """
    results = {}

    # 1. Build forward returns
    fwd_returns = {}
    for h in horizons:
        fwd_returns[h] = prices.pct_change(h).shift(-h)

    # 2. Per-ticker IC
    ticker_ics = {}
    for ticker in prices.columns:
        ticker_sigs = signals[signals["ticker"] == ticker].copy()
        if len(ticker_sigs) < 10:
            continue

        ticker_sigs = ticker_sigs.set_index("date")["signal"]
        ics = {}
        for h in horizons:
            if ticker not in fwd_returns[h].columns:
                continue
            fwd = fwd_returns[h][ticker]
            ic = information_coefficient(ticker_sigs, fwd)
            ics[f"IC_h{h}d"] = round(ic, 4) if not np.isnan(ic) else 0
            
        ticker_ics[ticker] = ics

    results["per_ticker"] = pd.DataFrame(ticker_ics).T

    # 3. Pooled IC: Stack all tickers together for statistical power
    all_signals_list = []
    all_returns_list = []

    for ticker in prices.columns:
        ticker_sigs = signals[signals["ticker"] == ticker].copy()
        if len(ticker_sigs) < 5:
            continue
        ticker_sigs = ticker_sigs.set_index("date")["signal"]

        if ticker in fwd_returns[1].columns:
            fwd1 = fwd_returns[1][ticker]
            # Drop missing data to ensure perfectly aligned arrays
            combined = pd.concat([ticker_sigs, fwd1], axis=1).dropna()
            combined.columns = ["signal", "fwd_ret"]
            all_signals_list.append(combined["signal"])
            all_returns_list.append(combined["fwd_ret"])

    if all_signals_list:
        pooled_sig = pd.concat(all_signals_list)
        pooled_ret = pd.concat(all_returns_list)
        pooled_ic = information_coefficient(pooled_sig, pooled_ret)
        
        n = len(pooled_sig.dropna())
        
        # Calculate t-statistic
        t_stat = 0
        if abs(pooled_ic) < 1:
            t_stat = pooled_ic * np.sqrt(n - 2) / np.sqrt(1 - pooled_ic**2)
            
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-2))

        results["pooled"] = {
            "IC_1d": round(pooled_ic, 4),
            "n_obs": n,
            "t_stat": round(t_stat, 3),
            "p_value": round(p_val, 4),
            "significant": p_val < 0.05
        }

    return results


# --- Event-Type Breakdown 

def ic_by_event_type(signals: pd.DataFrame, prices: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """
    Calculates IC separated by event type to determine where the alpha originates.
    """
    fwd = prices.pct_change(horizon).shift(-horizon)
    results = []

    for event_type in signals["dominant_event"].unique():
        subset = signals[signals["dominant_event"] == event_type].copy()
        if len(subset) < 5:
            continue

        ics_for_event = []
        for ticker in subset["ticker"].unique():
            t_sub = subset[subset["ticker"] == ticker].set_index("date")["signal"]
            if ticker not in fwd.columns:
                continue
            t_fwd = fwd[ticker]
            ic = information_coefficient(t_sub, t_fwd)
            if not np.isnan(ic):
                ics_for_event.append(ic)

        if ics_for_event:
            avg_ic = np.mean(ics_for_event)
            hr = hit_rate(
                subset.set_index("date")["signal"].reindex(fwd.index, fill_value=0),
                fwd.mean(axis=1)
            )
            results.append({
                "event_type": event_type,
                "avg_IC": round(avg_ic, 4),
                "n_signals": len(subset),
                "hit_rate": round(hr * 100, 1) if hr else None
            })

    return pd.DataFrame(results).sort_values("avg_IC", ascending=False)


# --- Portfolio Simulation

def simulate_pnl(signals: pd.DataFrame, prices: pd.DataFrame, capital: float = 100_000, hold_days: int = 1, fee: float = 0.001) -> pd.DataFrame:
    """
    Simulates a simple equal-weight PnL.
    On each signal day, allocates equal capital to all signaled tickers.
    """
    # Pivot to Date (rows) x Ticker (columns) matrix
    pivot = signals.pivot_table(
        index="date", columns="ticker",
        values="signal", aggfunc="first"
    ).reindex(prices.index).fillna(0)

    # Forward returns matrix over hold period
    fwd = prices.pct_change(hold_days).shift(-hold_days)

    # Calculateing active positions to scale weights
    n_positions = (pivot.abs() > 0).sum(axis=1).replace(0, np.nan)
    
    # Vectorized the portfolio return: mean of (signal * return) across active positions
    port_ret = (pivot * fwd).sum(axis=1) / n_positions

    # Calculating daily turnover for transaction costs
    turnover = pivot.diff().abs().sum(axis=1) / n_positions.fillna(1)
    port_ret = port_ret - (turnover * fee)

    # Generate compounding equity curve
    equity = capital * (1 + port_ret.fillna(0)).cumprod()
    
    return equity


# --- Plotting Engine 

def plot_results(signals, prices, ic_results, event_ic, equity):
    """Generates a comprehensive performance tear sheet."""
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#0d1117")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    def _ax(pos):
        ax = fig.add_subplot(pos)
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#aaa", labelsize=8)
        ax.spines[:].set_color("#21262d")
        ax.yaxis.grid(True, color="#21262d", lw=0.4)
        return ax

    # 1. Equity curve
    ax1 = _ax(gs[0, :])
    ax1.plot(equity.index, equity, color="#81c784", lw=1.5)
    ax1.set_title("NLP Alpha Strategy — Equity Curve", color="#ccc", fontsize=11)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # 2. IC by event type
    ax2 = _ax(gs[1, 0])
    if len(event_ic) > 0:
        colors = ["#4caf50" if v > 0 else "#f44336" for v in event_ic["avg_IC"]]
        ax2.barh(event_ic["event_type"], event_ic["avg_IC"], color=colors, alpha=0.8)
        ax2.axvline(0, color="#555", lw=0.8)
        ax2.set_title("IC by Event Type (1-day)", color="#ccc", fontsize=9)
        ax2.set_xlabel("Information Coefficient", color="#aaa", fontsize=8)

    # 3. Signal count over time
    ax3 = _ax(gs[1, 1])
    daily_counts = signals[signals["signal"] != 0].groupby("date").size()
    ax3.bar(daily_counts.index, daily_counts.values, color="#7986cb", alpha=0.7, width=1)
    ax3.set_title("Daily Signal Count", color="#ccc", fontsize=9)
    ax3.set_ylabel("# Signals", color="#aaa", fontsize=8)

    # 4. Per-ticker IC heatmap
    ax4 = _ax(gs[2, 0])
    if "per_ticker" in ic_results and len(ic_results["per_ticker"]) > 0:
        pt = ic_results["per_ticker"].fillna(0)
        if len(pt) > 0:
            im = ax4.imshow(pt.values, cmap="RdYlGn", aspect="auto", vmin=-0.2, vmax=0.2)
            ax4.set_xticks(range(len(pt.columns)))
            ax4.set_yticks(range(len(pt.index)))
            ax4.set_xticklabels(pt.columns, fontsize=7, color="#aaa")
            ax4.set_yticklabels(pt.index, fontsize=7, color="#aaa")
            ax4.set_title("IC by Ticker × Horizon", color="#ccc", fontsize=9)
            plt.colorbar(im, ax=ax4, shrink=0.8)

    # 5. Signal decay
    ax5 = _ax(gs[2, 1])
    if "pooled" in ic_results:
        ic_val = ic_results["pooled"]["IC_1d"]
        t_stat = ic_results["pooled"]["t_stat"]
        sig = ic_results["pooled"]["significant"]
        label = f"IC={ic_val:.4f}  t={t_stat:.2f}  {'✓ sig' if sig else '✗ not sig'}"
        
        ax5.bar(["Pooled IC (1d)"], [ic_val], color="#4caf50" if ic_val > 0 else "#f44336", alpha=0.8)
        ax5.axhline(0, color="#555", lw=0.8)
        ax5.set_title(f"Pooled Signal IC\n{label}", color="#ccc", fontsize=9)
        ax5.set_ylabel("IC", color="#aaa", fontsize=8)

    plt.savefig("results/nlp_alpha_backtest.png", dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print("Saved: results/nlp_alpha_backtest.png")


# --- Main Execution

def main():
    print("Loading data...")
    try:
        signals, prices = load_data()
    except FileNotFoundError as e:
        print(f"\n{e}")
        return

    print(f"\n{len(signals)} signals | {len(prices.columns)} tickers | {len(prices)} trading days")

    print("\nComputing IC...")
    ic_results = run_ic_analysis(signals, prices)

    if "pooled" in ic_results:
        p = ic_results["pooled"]
        print(f"\n{'-'*45}")
        print("  Pooled IC (1-day forward return)")
        print(f"{'-'*45}")
        print(f"  IC:          {p['IC_1d']:>8.4f}")
        print(f"  t-statistic: {p['t_stat']:>8.3f}")
        print(f"  p-value:     {p['p_value']:>8.4f}")
        print(f"  significant: {'YES ✓' if p['significant'] else 'NO ✗':>8}")
        print(f"  n obs:       {p['n_obs']:>8}")
        print(f"{'-'*45}")

    if "per_ticker" in ic_results and len(ic_results["per_ticker"]) > 0:
        print("\nIC by ticker:")
        print(ic_results["per_ticker"].to_string())

    print("\nIC by event type...")
    event_ic = ic_by_event_type(signals, prices)
    if len(event_ic) > 0:
        print(event_ic.to_string(index=False))

    # Hit Rate Analysis
    fwd1 = prices.pct_change(1).shift(-1)
    pivot = signals.pivot_table(index="date", columns="ticker", values="signal", aggfunc="first").reindex(prices.index).fillna(0)
    
    pool_sig = pivot.stack()
    pool_ret = fwd1.stack()
    pool_sig, pool_ret = pool_sig.align(pool_ret, join="inner")
    
    hr = hit_rate(pool_sig, pool_ret)
    print(f"\nHit rate (1-day): {hr*100:.1f}%  (random = 50%)")

    print("\nSimulating PnL...")
    equity = simulate_pnl(signals, prices)
    m = compute_metrics(equity)
    
    print("\nStrategy performance:")
    for k, v in m.items():
        print(f"  {k:<22} {v}")

    # Output generation
    equity.to_csv("results/nlp_equity.csv", header=True)
    if "per_ticker" in ic_results:
        ic_results["per_ticker"].to_csv("results/ic_by_ticker.csv")
    event_ic.to_csv("results/ic_by_event.csv", index=False)

    plot_results(signals, prices, ic_results, event_ic, equity)
    print("\nDone. Results saved in results/")

if __name__ == "__main__":
    main()