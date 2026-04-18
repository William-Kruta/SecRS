"""Candles — thin adapter over yahoors.Candles.

Extends yahoors.Candles with two methods secrs needs that yahoors does not
provide: get_period_prices and get_risk_free_rate.

The constructor silently accepts (and ignores) a `conn` keyword argument so
existing call-sites like Candles(conn=conn) continue to work unchanged.
"""

import datetime as dt
import logging

import polars as pl
from yahoors import Candles as _YahooCandles
from yahoors.periphery.utils import clean_tickers

logger = logging.getLogger(__name__)

# yfinance-style period → approximate number of calendar days
_PERIOD_DAYS: dict[str, int] = {
    "1d": 1, "5d": 5,
    "1mo": 30, "3mo": 90, "6mo": 180,
    "1y": 365, "2y": 730, "5y": 1825, "10y": 3650,
}


def _period_required_start(period: str) -> dt.date | None:
    """Return the earliest date that should be in the cache for *period*.
    Returns None for 'max' (unlimited)."""
    days = _PERIOD_DAYS.get(period)
    if days is None:
        return None
    return dt.date.today() - dt.timedelta(days=days)


class Candles(_YahooCandles):
    def __init__(self, debug: bool = True, conn=None):  # conn ignored — yahoors owns its DuckDB
        super().__init__(debug=debug)

    # ── Public overrides ───────────────────────────────────────────────────

    def get_candles(
        self,
        tickers,
        interval: str = "1d",
        period: str = "max",
        start=None,
        end=None,
        stale_threshold: dt.timedelta = None,
    ) -> pl.DataFrame:
        """Fetch candles via yahoors, backfilling history if the cache is too short.

        yahoors' staleness logic only checks the *latest* date, so a cache
        initially populated with period='1y' will never grow backwards on its
        own.  We detect that case and download the missing earlier rows before
        returning.
        """
        if isinstance(tickers, str):
            tickers = [tickers]
        tickers = clean_tickers(tickers)

        kwargs = {"interval": interval, "period": period}
        if stale_threshold is not None:
            kwargs["stale_threshold"] = stale_threshold

        df = super().get_candles(tickers, **kwargs)

        if not df.is_empty():
            # Normalise date column to plain "YYYY-MM-DD" strings once.
            df = df.with_columns(
                pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date")
            )

            required_start = _period_required_start(period)
            # For "max", backfill if cache has less than ~10 years of history
            if required_start is None and period == "max":
                ten_years_ago = dt.date.today() - dt.timedelta(days=365 * 10)
                earliest_str = df["date"].min()
                earliest = dt.date.fromisoformat(earliest_str[:10])
                if earliest > ten_years_ago:
                    required_start = dt.date(2000, 1, 1)

            if required_start is not None:
                earliest_str = df["date"].min()
                earliest = dt.date.fromisoformat(earliest_str[:10])

                # If the cache doesn't reach back far enough (allow 5-day slop
                # for weekends / holidays around the boundary), backfill.
                if earliest > required_start + dt.timedelta(days=5):
                    fetch_end = (earliest - dt.timedelta(days=1)).isoformat()
                    fetch_start = required_start.isoformat()
                    logger.debug(
                        "Backfilling %s %s from %s to %s",
                        tickers, interval, fetch_start, fetch_end,
                    )
                    for ticker in tickers:
                        extra = self._download_candles(
                            [ticker], interval,
                            start=fetch_start, end=fetch_end,
                        )
                        if not extra.is_empty():
                            self._insert_candles(extra)
                    # Re-read the now-extended cache
                    df = self._read_candles(tickers, interval).sort("date")
                    df = df.with_columns(
                        pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date")
                    )

        # Apply optional explicit [start, end] trim
        if not df.is_empty():
            if start is not None:
                start_str = start[:10] if isinstance(start, str) else self._parse_date(start).strftime("%Y-%m-%d")
                df = df.filter(pl.col("date") >= start_str)
            if end is not None:
                end_str = end[:10] if isinstance(end, str) else self._parse_date(end).strftime("%Y-%m-%d")
                df = df.filter(pl.col("date") <= end_str)

        return df

    # ── Methods not present in yahoors ────────────────────────────────────

    def get_period_prices(
        self,
        df: pl.DataFrame,
        ticker_col: str = "ticker",
        start_col: str = "period_start",
        end_col: str = "period_end",
    ) -> pl.DataFrame:
        """Aggregate daily close prices over arbitrary fiscal periods.

        For each unique (ticker, period_start, period_end) row in *df*, returns
        the low, high, and average (mean close) price over that window.

        Balance-sheet rows have a null period_start (point-in-time); those are
        assigned a synthetic start of period_end − 7 days so at least one
        trading day is captured even when period_end falls on a weekend.

        Returns a DataFrame with columns:
            ticker, period_start, period_end, low, high, average
        """
        _empty = pl.DataFrame(
            schema={
                ticker_col: pl.String,
                start_col: pl.String,
                end_col: pl.String,
                "low": pl.Float64,
                "high": pl.Float64,
                "average": pl.Float64,
            }
        )

        if df.is_empty():
            return _empty

        if ticker_col not in df.columns or end_col not in df.columns:
            raise ValueError(f"DataFrame must have columns: {ticker_col}, {end_col}")

        periods = (
            df.select([ticker_col, start_col, end_col])
            .unique()
            .drop_nulls(subset=[ticker_col, end_col])
            .with_columns(
                pl.when(pl.col(start_col).is_null())
                .then(
                    (pl.col(end_col).str.to_date() - pl.duration(days=7))
                    .dt.to_string("%Y-%m-%d")
                )
                .otherwise(pl.col(start_col).cast(pl.Utf8))
                .alias(start_col)
            )
        )
        if periods.is_empty():
            return _empty

        tickers = periods[ticker_col].unique().to_list()
        min_start = periods[start_col].min()
        max_end = periods[end_col].max()

        daily = self.get_candles(tickers, start=min_start, end=max_end)
        if daily.is_empty():
            return _empty

        joined = periods.join(
            daily, left_on=ticker_col, right_on="ticker", how="inner"
        ).filter(
            (pl.col("date") >= pl.col(start_col)) & (pl.col("date") <= pl.col(end_col))
        )

        return (
            joined.group_by([ticker_col, start_col, end_col])
            .agg(
                pl.col("low").min().alias("low"),
                pl.col("high").max().alias("high"),
                pl.col("close").mean().alias("average"),
            )
            .sort([ticker_col, end_col])
        )

    def get_risk_free_rate(self, ticker: str = "^TNX") -> float:
        """Return the latest annualised risk-free rate from the 10-year Treasury yield."""
        df = self.get_candles(tickers=ticker)
        if df.is_empty():
            return 0.0
        return float(df["close"].item(-1)) / 100
