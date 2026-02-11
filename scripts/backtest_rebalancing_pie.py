#!/usr/bin/env python3
"""Backtest a weekly-contribution rebalancing pie portfolio in EUR."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class Asset:
    name: str
    ticker: str
    weight: float


ASSETS = [
    Asset("S&P 500", "SPY", 0.25),
    Asset("Europe", "VGK", 0.25),
    Asset("Bitcoin", "GBTC", 0.20),
    Asset("Energy", "XLE", 0.15),
    Asset("Emerging markets", "EEM", 0.15),
]

WEEKLY_CONTRIBUTION_EUR = 50.0
PERIODS_YEARS = [1, 5, 10]
FX_TICKER = "EURUSD=X"


def load_data(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    tickers = [a.ticker for a in ASSETS] + [FX_TICKER]
    raw = yf.download(
        tickers=tickers,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("No market data downloaded from Yahoo Finance.")

    adj_close = raw["Adj Close"].copy()
    adj_close = adj_close.ffill().dropna(how="all")

    missing = [ticker for ticker in tickers if ticker not in adj_close.columns]
    if missing:
        raise RuntimeError(f"Missing data for tickers: {missing}")

    return adj_close


def to_eur_prices(adj_close: pd.DataFrame) -> pd.DataFrame:
    fx = adj_close[FX_TICKER]
    prices = pd.DataFrame(index=adj_close.index)
    for asset in ASSETS:
        prices[asset.ticker] = adj_close[asset.ticker] / fx

    return prices.dropna(how="any")


def run_backtest(prices: pd.DataFrame, years: int) -> dict[str, float]:
    end_date = prices.index[-1]
    start_date = end_date - pd.DateOffset(years=years)
    subset = prices.loc[prices.index >= start_date].copy()

    if subset.empty:
        raise RuntimeError(f"Not enough data for {years}Y window.")

    weekly = subset.resample("W-FRI").last().dropna(how="any")

    if len(weekly) < 2:
        raise RuntimeError(f"Too few weekly points for {years}Y window.")

    shares = pd.Series(0.0, index=[a.ticker for a in ASSETS])
    invested = 0.0

    for _, row in weekly.iterrows():
        invested += WEEKLY_CONTRIBUTION_EUR

        portfolio_value = float((shares * row).sum())
        total_value = portfolio_value + WEEKLY_CONTRIBUTION_EUR

        target_values = pd.Series(
            {a.ticker: total_value * a.weight for a in ASSETS},
            dtype=float,
        )

        shares = target_values / row

    final_prices = weekly.iloc[-1]
    final_value = float((shares * final_prices).sum())

    total_return_pct = (final_value / invested - 1.0) * 100.0

    num_years = (weekly.index[-1] - weekly.index[0]).days / 365.25
    cagr = ((final_value / invested) ** (1 / num_years) - 1.0) * 100.0 if num_years > 0 else 0.0

    return {
        "years": years,
        "weeks": len(weekly),
        "invested_eur": invested,
        "final_value_eur": final_value,
        "profit_eur": final_value - invested,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr,
    }


def main() -> None:
    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=365 * 11)

    adj_close = load_data(start_date=start_date, end_date=end_date)
    eur_prices = to_eur_prices(adj_close)

    results = [run_backtest(eur_prices, years) for years in PERIODS_YEARS]
    table = pd.DataFrame(results).sort_values("years")

    print("Weekly rebalanced pie backtest (EUR base, 50 EUR/week)")
    print(table.to_string(index=False, formatters={
        "invested_eur": "{:,.2f}".format,
        "final_value_eur": "{:,.2f}".format,
        "profit_eur": "{:,.2f}".format,
        "total_return_pct": "{:,.2f}".format,
        "cagr_pct": "{:,.2f}".format,
    }))


if __name__ == "__main__":
    main()
