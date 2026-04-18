"""
Screener: filter a universe of tickers by fundamental metrics.

Usage
-----
    from secrs.screener import Screener

    sc = Screener(["AAPL", "MSFT", "GOOG"], quarterly=False)
    results = sc.screen(
        pe_ratio=("<", 30),
        gross_margin=(">", 0.4),
        revenue_growth=(">", 0.10),
        debt_to_equity=("<", 1.5),
    )
    # results is a Polars DataFrame, one row per ticker that passes all filters.
    # Columns: ticker + every metric that was either filtered on or requested via
    # include_metrics=[...].

Supported metrics
-----------------
Ratios       : pe_ratio, ps_ratio, pb_ratio, pfcf_ratio
Margins      : gross_margin, operating_margin, net_margin, fcf_margin, roa, roe, roic
Leverage     : debt_to_equity, debt_to_assets, net_debt_to_ebitda, interest_coverage
Liquidity    : current_ratio, quick_ratio, cash_ratio, net_cash, net_cash_per_share
Valuation    : market_cap, enterprise_value, ev_sales_ratio, ev_ebitda_ratio, ev_fcf_ratio
Growth (YoY) : revenue_growth, gross_profit_growth, operating_income_growth,
               net_income_growth, eps_growth, fcf_growth

Filter operators: "<", "<=", ">", ">=", "==", "!="
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl

from .data.db import init_tables
from .modules.balance_sheet import BalanceSheet
from .modules.cash_flow import CashFlow
from .modules.income_statement import IncomeStatement
from .modules.leverage import _calculate_leverage_table
from .modules.liquidity import _calculate_liquidity_table
from .modules.margins import _calculate_margin_table
from .modules.ratios import (
    _apply_ttm,
    _calculate_ratio_table,
    _select_flow_periods,
)
from .modules.valuation import (
    _calculate_valuation_table,
    _empty_labeled,
)
from .utils.formatting import pivot_statement

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Metric registry
# ---------------------------------------------------------------------------

# Maps each metric name to the group that computes it.
_METRIC_GROUP: dict[str, str] = {
    # ratios
    "pe_ratio": "ratios",
    "ps_ratio": "ratios",
    "pb_ratio": "ratios",
    "pfcf_ratio": "ratios",
    # margins
    "gross_margin": "margins",
    "operating_margin": "margins",
    "net_margin": "margins",
    "fcf_margin": "margins",
    "roa": "margins",
    "roe": "margins",
    "roic": "margins",
    # leverage
    "debt_to_equity": "leverage",
    "debt_to_assets": "leverage",
    "net_debt_to_ebitda": "leverage",
    "interest_coverage": "leverage",
    # liquidity
    "current_ratio": "liquidity",
    "quick_ratio": "liquidity",
    "cash_ratio": "liquidity",
    "net_cash": "liquidity",
    "net_cash_per_share": "liquidity",
    # valuation
    "market_cap": "valuation",
    "enterprise_value": "valuation",
    "ev_sales_ratio": "valuation",
    "ev_ebitda_ratio": "valuation",
    "ev_fcf_ratio": "valuation",
    # growth
    "revenue_growth": "growth",
    "gross_profit_growth": "growth",
    "operating_income_growth": "growth",
    "net_income_growth": "growth",
    "eps_growth": "growth",
    "fcf_growth": "growth",
}

# Label column name used inside each group's long-format DataFrame.
_LABEL_COL: dict[str, str] = {
    "ratios": "ratio_label",
    "margins": "margin_label",
    "leverage": "leverage_label",
    "liquidity": "liquidity_label",
    "valuation": "valuation_label",
    "growth": "growth_label",
}

_VALID_OPS = {"<", "<=", ">", ">=", "==", "!="}


# ---------------------------------------------------------------------------
# Growth calculation
# ---------------------------------------------------------------------------


def _yoy_growth(df: pl.DataFrame, label: str, shift_periods: int) -> pl.DataFrame:
    """Compute YoY growth rate for a flow metric DataFrame.

    Returns long-format rows with columns [growth_label, period_end, value]
    where value = (current − prior) / |prior|, or null when prior is missing /
    near-zero.
    """
    if df.is_empty():
        return pl.DataFrame(
            {
                "growth_label": pl.Series([], dtype=pl.String),
                "period_end": pl.Series([], dtype=pl.String),
                "value": pl.Series([], dtype=pl.Float64),
            }
        )

    return (
        df.with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).alias("period_end")
        )
        .sort(["ticker", "period_end"])
        .with_columns(
            pl.col("value").shift(shift_periods).over("ticker").alias("prior_value")
        )
        .with_columns(
            pl.when(
                pl.col("prior_value").is_null() | (pl.col("prior_value").abs() <= 1.0)
            )
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(
                (pl.col("value") - pl.col("prior_value")) / pl.col("prior_value").abs()
            )
            .alias("value")
        )
        .drop("prior_value")
        .select(["period_end", "value"])
        .with_columns(pl.lit(label).alias("growth_label"))
    )


def _calculate_growth_table(
    income_statement: IncomeStatement,
    cash_flow: CashFlow,
    quarterly: bool = False,
    pivot: bool = False,
) -> pl.DataFrame:
    """Compute YoY growth rates for key flow metrics.

    For annual mode: compares period N to period N-1 (shift=1).
    For quarterly mode: computes TTM first, then compares the same TTM
    quarter one year ago (shift=4).

    Returns long-format [growth_label, period_end, value] when pivot=False.
    """

    def _prep(df: pl.DataFrame) -> pl.DataFrame:
        """Select one row per period_end, optionally roll into TTM."""
        selected = _select_flow_periods(df)
        if quarterly:
            selected = _apply_ttm(selected)
        return selected

    shift_n = 4 if quarterly else 1

    frames = [
        _yoy_growth(_prep(income_statement.revenue), "revenue_growth", shift_n),
        _yoy_growth(
            _prep(income_statement.gross_profit), "gross_profit_growth", shift_n
        ),
        _yoy_growth(
            _prep(income_statement.operating_income), "operating_income_growth", shift_n
        ),
        _yoy_growth(_prep(income_statement.net_income), "net_income_growth", shift_n),
        _yoy_growth(_prep(income_statement.eps), "eps_growth", shift_n),
        _yoy_growth(_prep(cash_flow.free_cash_flow), "fcf_growth", shift_n),
    ]

    rows = pl.concat(frames, how="diagonal_relaxed").select(
        ["growth_label", "period_end", "value"]
    )

    if not pivot:
        return rows.sort(["growth_label", "period_end"])

    return pivot_statement(rows, date_col="period_end", label_col="growth_label")


# ---------------------------------------------------------------------------
# Per-ticker computation
# ---------------------------------------------------------------------------


def _latest_value(long_df: pl.DataFrame, label_col: str) -> dict[str, float | None]:
    """Extract the most recent non-null value per metric label."""
    if long_df.is_empty():
        return {}

    result: dict[str, float | None] = {}
    latest = (
        long_df.with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).alias("period_end")
        )
        .sort(["period_end", pl.col("value").is_null()])
        .unique(subset=[label_col], keep="last", maintain_order=True)
    )
    for row in latest.iter_rows(named=True):
        result[row[label_col]] = row["value"]
    return result


def _compute_ticker_metrics(
    ticker: str,
    quarterly: bool,
    groups_needed: set[str],
) -> tuple[str, dict[str, float | None]]:
    """Fetch and compute all required metric groups for one ticker.

    Each call creates its own SQLite connection so this function is safe to
    run inside a ThreadPoolExecutor (SQLite connections cannot be shared
    across threads).

    Returns (ticker, {metric_name: latest_value}).
    """
    logger.info("Computing metrics for %s (groups: %s)", ticker, sorted(groups_needed))

    # Thread-local connection — never share across threads.
    conn = init_tables()
    stmt_kwargs = dict(
        ticker=ticker, quarterly=quarterly, accession_numbers=None, conn=conn
    )
    income_statement = IncomeStatement(**stmt_kwargs)
    balance_sheet = BalanceSheet(**stmt_kwargs)
    cash_flow = CashFlow(**stmt_kwargs)

    shared = dict(
        ticker=ticker,
        quarterly=quarterly,
        accession_numbers=None,
        conn=conn,
        income_statement=income_statement,
        balance_sheet=balance_sheet,
        cash_flow=cash_flow,
    )

    metrics: dict[str, float | None] = {}

    if "ratios" in groups_needed:
        df = _calculate_ratio_table(**shared, pivot=False)
        metrics.update(_latest_value(df, "ratio_label"))

    if "margins" in groups_needed:
        df = _calculate_margin_table(**shared, pivot=False)
        metrics.update(_latest_value(df, "margin_label"))

    if "leverage" in groups_needed:
        df = _calculate_leverage_table(**shared, pivot=False)
        metrics.update(_latest_value(df, "leverage_label"))

    if "liquidity" in groups_needed:
        df = _calculate_liquidity_table(
            ticker=ticker,
            quarterly=quarterly,
            accession_numbers=None,
            conn=conn,
            income_statement=income_statement,
            balance_sheet=balance_sheet,
            pivot=False,
        )
        metrics.update(_latest_value(df, "liquidity_label"))

    if "valuation" in groups_needed:
        df = _calculate_valuation_table(**shared, pivot=False)
        metrics.update(_latest_value(df, "valuation_label"))

    if "growth" in groups_needed:
        df = _calculate_growth_table(
            income_statement=income_statement,
            cash_flow=cash_flow,
            quarterly=quarterly,
            pivot=False,
        )
        metrics.update(_latest_value(df, "growth_label"))

    logger.debug("%s metrics computed: %s", ticker, list(metrics.keys()))
    return ticker, metrics


# ---------------------------------------------------------------------------
# Filter application
# ---------------------------------------------------------------------------


def _passes(value: float | None, op: str, threshold: float) -> bool:
    if value is None:
        return False
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "==":
        return value == threshold
    if op == "!=":
        return value != threshold
    raise ValueError(f"Unknown operator: {op!r}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class Screener:
    """Filter a universe of tickers by fundamental metrics.

    Parameters
    ----------
    tickers:
        List of ticker symbols (or a single string).
    quarterly:
        If True, use the most recent TTM quarterly values instead of annual.
    conn:
        Optional existing SQLite connection (shared across threads if provided).
    max_workers:
        Thread-pool size for parallel per-ticker computation.
    """

    def __init__(
        self,
        tickers: list[str] | str,
        quarterly: bool = False,
        conn=None,
        max_workers: int = 4,
    ):
        if isinstance(tickers, str):
            tickers = [tickers]
        self.tickers = [t.upper() for t in tickers]
        self.quarterly = quarterly
        self.conn = init_tables() if conn is None else conn
        self.max_workers = max_workers

    def screen(
        self,
        filters: dict[str, tuple[str, float]] | None = None,
        include_metrics: list[str] | None = None,
        **filter_kwargs: tuple[str, float],
    ) -> pl.DataFrame:
        """Apply filters and return tickers that pass all conditions.

        Parameters
        ----------
        filters:
            Dict mapping metric name → (operator, threshold).
            E.g. ``{"pe_ratio": ("<", 30), "gross_margin": (">", 0.4)}``.
        include_metrics:
            Extra metric names to include in the output even if not filtered on.
        **filter_kwargs:
            Filters may also be passed as keyword arguments.
            E.g. ``screen(pe_ratio=("<", 30), gross_margin=(">", 0.4))``.

        Returns
        -------
        pl.DataFrame
            One row per ticker that passes all filters. Columns are ``ticker``
            followed by every requested/filtered metric. Null means the metric
            could not be computed for that ticker.
        """
        # Merge all filter sources.
        combined: dict[str, tuple[str, float]] = {}
        if filters:
            combined.update(filters)
        combined.update(filter_kwargs)

        # Validate.
        unknown_metrics = [m for m in combined if m not in _METRIC_GROUP]
        if unknown_metrics:
            raise ValueError(
                f"Unknown metric(s): {unknown_metrics}. "
                f"Supported: {sorted(_METRIC_GROUP)}"
            )
        for metric, (op, _) in combined.items():
            if op not in _VALID_OPS:
                raise ValueError(
                    f"Invalid operator {op!r} for {metric!r}. "
                    f"Valid: {sorted(_VALID_OPS)}"
                )

        # Determine which metric groups must be computed.
        all_requested = set(combined.keys()) | set(include_metrics or [])
        groups_needed: set[str] = {
            _METRIC_GROUP[m] for m in all_requested if m in _METRIC_GROUP
        }

        if not groups_needed:
            logger.warning(
                "No metrics requested — returning all tickers with no columns."
            )
            return pl.DataFrame({"ticker": self.tickers})

        # Compute metrics in parallel.
        ticker_metrics: dict[str, dict[str, float | None]] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(
                    _compute_ticker_metrics,
                    ticker,
                    self.quarterly,
                    groups_needed,
                ): ticker
                for ticker in self.tickers
            }
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    _, metrics = future.result()
                    ticker_metrics[ticker] = metrics
                except Exception:
                    logger.warning(
                        "Failed to compute metrics for %s", ticker, exc_info=True
                    )
                    ticker_metrics[ticker] = {}

        # Apply filters and build output.
        output_metrics = sorted(all_requested)
        rows = []
        for ticker in self.tickers:
            metrics = ticker_metrics.get(ticker, {})

            # Check all filter conditions.
            passed = all(
                _passes(metrics.get(metric), op, threshold)
                for metric, (op, threshold) in combined.items()
            )
            if not passed:
                continue

            row: dict[str, object] = {"ticker": ticker}
            for m in output_metrics:
                row[m] = metrics.get(m)
            rows.append(row)

        if not rows:
            schema = {"ticker": pl.String} | {m: pl.Float64 for m in output_metrics}
            return pl.DataFrame(schema=schema)

        return pl.DataFrame(rows)


def screen_tickers(
    tickers: list[str] | str,
    filters: dict[str, tuple[str, float]] | None = None,
    quarterly: bool = False,
    include_metrics: list[str] | None = None,
    conn=None,
    max_workers: int = 4,
    **filter_kwargs: tuple[str, float],
) -> pl.DataFrame:
    """Convenience function wrapping :class:`Screener`.

    Parameters
    ----------
    tickers:
        List of ticker symbols to evaluate.
    filters:
        Dict of ``{metric: (op, threshold)}`` filter conditions.
    quarterly:
        Use TTM quarterly values instead of annual.
    include_metrics:
        Additional metrics to include in the output (not used for filtering).
    conn:
        Optional shared SQLite connection.
    max_workers:
        Thread-pool size.
    **filter_kwargs:
        Filters as keyword arguments, e.g. ``pe_ratio=("<", 30)``.

    Returns
    -------
    pl.DataFrame
        Tickers that pass all filters, with metric values as columns.

    Example
    -------
    >>> screen_tickers(
    ...     ["AAPL", "MSFT", "GOOG"],
    ...     pe_ratio=("<", 30),
    ...     gross_margin=(">", 0.4),
    ...     revenue_growth=(">", 0.05),
    ...     include_metrics=["market_cap", "enterprise_value"],
    ... )
    """
    sc = Screener(
        tickers=tickers, quarterly=quarterly, conn=conn, max_workers=max_workers
    )
    return sc.screen(filters=filters, include_metrics=include_metrics, **filter_kwargs)


def view_screener_options() -> list:
    return list(_METRIC_GROUP.keys())


__all__ = ["Screener", "screen_tickers", "_METRIC_GROUP"]
