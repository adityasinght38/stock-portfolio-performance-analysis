"""
Stock Portfolio Performance Analysis
Author: Aditya Thakur
Description: Analyses historical performance of a multi-stock portfolio.
             Computes daily/cumulative returns, risk metrics, Sharpe ratio,
             max drawdown, and sector-level comparisons.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    USE_LIVE = True
except ImportError:
    USE_LIVE = False

# ── Portfolio Configuration ────────────────────────────────────────────────────
PORTFOLIO = {
    # ticker: weight (must sum to 1.0)
    "AAPL":  0.25,   # Technology
    "MSFT":  0.20,   # Technology
    "GOOGL": 0.15,   # Technology
    "JPM":   0.15,   # Financials
    "JNJ":   0.10,   # Healthcare
    "XOM":   0.10,   # Energy
    "AMZN":  0.05,   # Consumer Discretionary
}

SECTOR_MAP = {
    "AAPL":  "Technology",
    "MSFT":  "Technology",
    "GOOGL": "Technology",
    "JPM":   "Financials",
    "JNJ":   "Healthcare",
    "XOM":   "Energy",
    "AMZN":  "Consumer Disc.",
}

BENCHMARK     = "SPY"          # S&P 500 ETF as benchmark
START_DATE    = "2022-01-01"
END_DATE      = "2024-12-31"
RISK_FREE     = 0.05           # Annual risk-free rate (5%)
TRADING_DAYS  = 252


# ── Data Fetching ──────────────────────────────────────────────────────────────
def fetch_prices(tickers: list) -> pd.DataFrame:
    """Return a DataFrame of adjusted Close prices for the given tickers."""
    if USE_LIVE:
        print("  Fetching live data ...")
        raw = yf.download(tickers, start=START_DATE, end=END_DATE,
                          progress=False, auto_adjust=True)
        prices = raw["Close"] if "Close" in raw else raw
    else:
        print("  Generating synthetic price data (yfinance not installed) ...")
        dates = pd.date_range(START_DATE, END_DATE, freq="B")
        data = {}
        for t in tickers:
            np.random.seed(hash(t) % 2**31)
            ret = np.random.randn(len(dates)) * 0.012
            data[t] = 100 * np.exp(ret.cumsum())
        prices = pd.DataFrame(data, index=dates)

    prices.index.name = "Date"
    return prices.dropna(how="all")


# ── Return Calculations ────────────────────────────────────────────────────────
def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def compute_portfolio_returns(daily_returns: pd.DataFrame,
                               weights: dict) -> pd.Series:
    """Weighted daily portfolio return."""
    w = pd.Series(weights)
    common = daily_returns.columns.intersection(w.index)
    w = w[common] / w[common].sum()          # re-normalise if tickers missing
    port_ret = (daily_returns[common] * w).sum(axis=1)
    port_ret.name = "Portfolio"
    return port_ret


def compute_cumulative(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


# ── Risk & Performance Metrics ─────────────────────────────────────────────────
def sharpe_ratio(returns: pd.Series) -> float:
    excess = returns.mean() - RISK_FREE / TRADING_DAYS
    return (excess / returns.std()) * np.sqrt(TRADING_DAYS)


def max_drawdown(cum_returns: pd.Series) -> float:
    peak = cum_returns.cummax()
    dd   = (cum_returns - peak) / peak
    return dd.min()


def calmar_ratio(returns: pd.Series, cum_returns: pd.Series) -> float:
    annual_ret = (cum_returns.iloc[-1] ** (TRADING_DAYS / len(returns))) - 1
    mdd = abs(max_drawdown(cum_returns))
    return annual_ret / mdd if mdd != 0 else np.nan


def var_95(returns: pd.Series) -> float:
    """Historical 95% 1-day Value-at-Risk."""
    return returns.quantile(0.05)


def beta(port_ret: pd.Series, bench_ret: pd.Series) -> float:
    common = port_ret.index.intersection(bench_ret.index)
    cov = np.cov(port_ret[common], bench_ret[common])
    return cov[0, 1] / cov[1, 1]


def rolling_sharpe(returns: pd.Series, window: int = 63) -> pd.Series:
    """63-trading-day (≈3 month) rolling Sharpe ratio."""
    daily_rf = RISK_FREE / TRADING_DAYS
    roll_mean = (returns - daily_rf).rolling(window).mean()
    roll_std  = returns.rolling(window).std()
    return (roll_mean / roll_std) * np.sqrt(TRADING_DAYS)


# ── Reporting ──────────────────────────────────────────────────────────────────
def print_metrics_table(port_ret, bench_ret, port_cum, bench_cum,
                         individual_returns, individual_cum) -> None:

    print("\n" + "=" * 60)
    print("   PORTFOLIO PERFORMANCE REPORT")
    print("=" * 60)

    # Individual stock metrics
    print(f"\n{'Ticker':<8} {'Total Ret':>10} {'Ann. Vol':>10} "
          f"{'Sharpe':>8} {'Max DD':>9}")
    print("-" * 50)
    for tkr in individual_returns.columns:
        r   = individual_returns[tkr]
        c   = individual_cum[tkr]
        tot = (c.iloc[-1] - 1) * 100
        vol = r.std() * np.sqrt(TRADING_DAYS) * 100
        sh  = sharpe_ratio(r)
        mdd = max_drawdown(c) * 100
        print(f"{tkr:<8} {tot:>+9.1f}%  {vol:>8.1f}%  {sh:>7.2f}  {mdd:>8.1f}%")

    # Portfolio vs Benchmark
    port_total = (port_cum.iloc[-1] - 1) * 100
    bench_total = (bench_cum.iloc[-1] - 1) * 100

    print("\n" + "-" * 50)
    print(f"{'Metric':<30} {'Portfolio':>10}  {'Benchmark':>10}")
    print("-" * 50)
    metrics = [
        ("Total Return",    f"{port_total:+.1f}%",          f"{bench_total:+.1f}%"),
        ("Annual Return",   f"{((port_cum.iloc[-1]**(TRADING_DAYS/len(port_ret)))-1)*100:+.1f}%",
                            f"{((bench_cum.iloc[-1]**(TRADING_DAYS/len(bench_ret)))-1)*100:+.1f}%"),
        ("Annual Volatility", f"{port_ret.std()*np.sqrt(TRADING_DAYS)*100:.1f}%",
                              f"{bench_ret.std()*np.sqrt(TRADING_DAYS)*100:.1f}%"),
        ("Sharpe Ratio",    f"{sharpe_ratio(port_ret):.2f}",
                            f"{sharpe_ratio(bench_ret):.2f}"),
        ("Max Drawdown",    f"{max_drawdown(port_cum)*100:.1f}%",
                            f"{max_drawdown(bench_cum)*100:.1f}%"),
        ("95% 1-day VaR",  f"{var_95(port_ret)*100:.2f}%",  "—"),
        ("Beta (vs Bench)", f"{beta(port_ret, bench_ret):.2f}", "1.00"),
    ]
    for label, pv, bv in metrics:
        print(f"  {label:<28} {pv:>10}  {bv:>10}")
    print("=" * 60)


# ── Visualisation ──────────────────────────────────────────────────────────────
def plot_dashboard(port_ret, bench_ret, port_cum, bench_cum,
                   individual_cum, prices, weights) -> None:

    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.40, wspace=0.30)
    fig.suptitle("Stock Portfolio Performance Dashboard",
                 fontsize=17, fontweight="bold", y=0.98)

    # 1) Cumulative returns ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(port_cum.index, (port_cum - 1) * 100,
             label="Portfolio", color="#2196F3", linewidth=2)
    ax1.plot(bench_cum.index, (bench_cum - 1) * 100,
             label="Benchmark (SPY)", color="#FF9800", linewidth=1.8, linestyle="--")
    for tkr, cum in individual_cum.items():
        ax1.plot(cum.index, (cum - 1) * 100,
                 linewidth=0.8, alpha=0.5, linestyle=":")
        ax1.annotate(tkr, xy=(cum.index[-1], (cum.iloc[-1] - 1) * 100),
                     fontsize=7, alpha=0.7)
    ax1.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.set_title("Cumulative Returns: Portfolio vs Benchmark vs Individual Stocks")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)

    # 2) Portfolio weight allocation ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    w_series = pd.Series(weights)
    colours  = plt.cm.Set3(np.linspace(0, 1, len(w_series)))
    wedges, texts, autotexts = ax2.pie(
        w_series, labels=w_series.index, autopct="%1.1f%%",
        colors=colours, startangle=90, pctdistance=0.82
    )
    for at in autotexts:
        at.set_fontsize(8)
    ax2.set_title("Portfolio Allocation")

    # 3) Sector allocation ──────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    sector_w = {}
    for tkr, wt in weights.items():
        sec = SECTOR_MAP.get(tkr, "Other")
        sector_w[sec] = sector_w.get(sec, 0) + wt
    sec_s = pd.Series(sector_w).sort_values(ascending=True)
    bars = ax3.barh(sec_s.index, sec_s.values * 100,
                    color=plt.cm.Pastel1(np.linspace(0, 1, len(sec_s))))
    ax3.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax3.set_xlabel("Weight (%)")
    ax3.set_title("Sector Allocation")
    ax3.grid(axis="x", alpha=0.3)

    # 4) Daily return distribution ──────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.hist(port_ret * 100, bins=60, color="#2196F3", alpha=0.7,
             edgecolor="white", linewidth=0.3, label="Portfolio")
    ax4.axvline(var_95(port_ret) * 100, color="red", linestyle="--",
                label=f"95% VaR: {var_95(port_ret)*100:.2f}%")
    ax4.axvline(port_ret.mean() * 100, color="green", linestyle="--",
                label=f"Mean: {port_ret.mean()*100:.3f}%")
    ax4.set_xlabel("Daily Return (%)")
    ax4.set_ylabel("Frequency")
    ax4.set_title("Daily Return Distribution")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.25)

    # 5) Rolling Sharpe ratio ───────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    rs = rolling_sharpe(port_ret)
    ax5.plot(rs.index, rs, color="#9C27B0", linewidth=1.2, label="63-day Sharpe")
    ax5.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax5.axhline(1, color="green", linestyle="--", linewidth=0.8, alpha=0.6, label="Sharpe = 1")
    ax5.fill_between(rs.index, rs, 0, where=(rs >= 0), alpha=0.15, color="green")
    ax5.fill_between(rs.index, rs, 0, where=(rs < 0),  alpha=0.15, color="red")
    ax5.set_ylabel("Sharpe Ratio")
    ax5.set_title("Rolling 63-day Sharpe Ratio")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.25)

    plt.savefig("portfolio_dashboard.png", dpi=150, bbox_inches="tight")
    print("  Dashboard saved → portfolio_dashboard.png")
    plt.close()


# ── Correlation Heatmap ────────────────────────────────────────────────────────
def plot_correlation(daily_returns: pd.DataFrame) -> None:
    corr = daily_returns.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Correlation")
    tickers = corr.columns.tolist()
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.set_yticklabels(tickers)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="black" if abs(corr.iloc[i, j]) < 0.7 else "white")
    ax.set_title("Asset Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("correlation_matrix.png", dpi=150, bbox_inches="tight")
    print("  Correlation matrix saved → correlation_matrix.png")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("   Stock Portfolio Performance Analysis")
    print("=" * 55)

    tickers_all = list(PORTFOLIO.keys()) + [BENCHMARK]

    # Data
    prices = fetch_prices(tickers_all)
    prices = prices.ffill().dropna()

    # Split portfolio vs benchmark
    port_prices  = prices[[t for t in PORTFOLIO if t in prices.columns]]
    bench_prices = prices[[BENCHMARK]] if BENCHMARK in prices.columns else None

    daily_returns  = compute_daily_returns(port_prices)
    port_ret       = compute_portfolio_returns(daily_returns, PORTFOLIO)
    port_cum       = compute_cumulative(port_ret)

    if bench_prices is not None:
        bench_ret = compute_daily_returns(bench_prices)[BENCHMARK]
        bench_cum = compute_cumulative(bench_ret)
    else:
        bench_ret = port_ret * 0
        bench_cum = port_cum * 0 + 1

    individual_cum = {t: compute_cumulative(daily_returns[t]) for t in daily_returns.columns}

    # Report
    print_metrics_table(port_ret, bench_ret, port_cum, bench_cum,
                        daily_returns, individual_cum)

    # Visualisations
    plot_dashboard(port_ret, bench_ret, port_cum, bench_cum,
                   individual_cum, prices, PORTFOLIO)
    plot_correlation(daily_returns)

    # Save data
    port_ret.to_csv("portfolio_daily_returns.csv", header=True)
    port_cum.to_csv("portfolio_cumulative_returns.csv", header=True)
    print("\n  Data exported → portfolio_daily_returns.csv")
    print("  Data exported → portfolio_cumulative_returns.csv")
    print("\n✅  Analysis complete!")


if __name__ == "__main__":
    main()
