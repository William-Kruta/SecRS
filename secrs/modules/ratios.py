import polars as pl
from .income_statement import (
    IncomeStatement,
    SHARES_DILUTED_CONCEPTS,
    get_income_statement,
)
from .balance_sheet import BalanceSheet
from .cash_flow import CashFlow
from ..periphery.candles import Candles
from ..utils.formatting import pivot_statement
from ..utils.metrics import get_metric


def _apply_ttm(df: pl.DataFrame) -> pl.DataFrame:
    """Replace value with the trailing-twelve-month sum (last 4 quarters).

    Sorts by period_end within each ticker, computes a rolling 4-period sum,
    then keeps only the most recent row per period_end so the result can be
    joined on period_end like any other metric DataFrame.
    """
    df = _select_flow_periods(df)
    return (
        df.sort(["ticker", "period_end"])
        .with_columns(
            pl.col("value")
            .rolling_sum(window_size=4, min_periods=4)
            .over("ticker")
            .alias("value")
        )
        .drop_nulls("value")
    )


def _calculate_ratio(
    metric_df: pl.DataFrame,
    candle_df: pl.DataFrame,
    alias: str,
    adjust_ttm: bool = False,
) -> pl.DataFrame:
    if metric_df.is_empty() or "period_end" not in metric_df.columns:
        return pl.DataFrame(schema={"ticker": pl.String, "period_end": pl.String, "value": pl.Float64, alias: pl.Float64})

    # Mirrors get_period_prices: null period_start → period_end - 7 days so keys match
    # even when period_end falls on a weekend/holiday (e.g. AAPL fiscal year-end Saturdays).
    if adjust_ttm:
        metric_df = _apply_ttm(metric_df)

    # Ensure period_start exists; derived columns from joins may have dropped it.
    if "period_start" not in metric_df.columns:
        metric_df = metric_df.with_columns(pl.lit(None, dtype=pl.String).alias("period_start"))

    metric_df = metric_df.with_columns(
        pl.when(pl.col("period_start").is_null())
        .then(
            (pl.col("period_end").str.to_date() - pl.duration(days=7)).dt.to_string(
                "%Y-%m-%d"
            )
        )
        .otherwise(pl.col("period_start").cast(pl.Utf8))
        .alias("period_start")
    )
    result = metric_df.join(
        candle_df, on=["ticker", "period_start", "period_end"], how="left"
    )
    return result.with_columns((pl.col("average") / pl.col("value")).alias(alias))


def _select_flow_periods(df: pl.DataFrame) -> pl.DataFrame:
    """Return one flow row per ticker/period_end, preferring quarterly rows."""
    if df.is_empty() or "period_start" not in df.columns:
        return df

    return (
        df.with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).alias("period_end"),
            pl.col("period_start").cast(pl.Utf8).str.slice(0, 10).alias("period_start"),
        )
        .with_columns(
            (
                pl.col("period_end").str.to_date()
                - pl.col("period_start").str.to_date()
            )
            .dt.total_days()
            .alias("_period_days")
        )
        .sort(["ticker", "period_end", "_period_days"])
        .unique(subset=["ticker", "period_end"], keep="first")
        .drop("_period_days")
    )


def _select_period_shares(shares: pl.DataFrame) -> pl.DataFrame:
    """Return one diluted-share value per period_end.

    Quarterly filings often include both quarter and year-to-date weighted
    average share rows for the same period_end. Prefer the shortest covered
    period, and prefer annual rows when a real FY value exists for year-end.
    """
    if shares.is_empty():
        return pl.DataFrame({"period_end": [], "shares": []})

    return (
        shares.with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).alias("period_end"),
            pl.col("period_start").cast(pl.Utf8).str.slice(0, 10).alias("period_start"),
            pl.when(pl.col("fiscal_period") == "FY")
            .then(2)
            .otherwise(1)
            .alias("_priority"),
        )
        .with_columns(
            (
                pl.col("period_end").str.to_date()
                - pl.col("period_start").str.to_date()
            )
            .dt.total_days()
            .alias("_period_days")
        )
        .sort(
            ["period_end", "_priority", "_period_days"],
            descending=[False, True, False],
        )
        .unique(subset=["period_end"], maintain_order=True, keep="first")
        .select(["period_end", pl.col("value").alias("shares")])
    )


def _get_ratio_shares(
    ticker: str,
    quarterly: bool,
    income_statement: IncomeStatement,
    conn=None,
) -> pl.DataFrame:
    shares = income_statement.shares_diluted
    if quarterly:
        shares = shares.filter(pl.col("fiscal_period") != "Q4")
        annual_data = get_income_statement(ticker=ticker, quarterly=False, conn=conn)
        annual_shares = get_metric(annual_data, SHARES_DILUTED_CONCEPTS)
        if not annual_shares.is_empty():
            shares = pl.concat([shares, annual_shares], how="diagonal_relaxed")

    return _select_period_shares(shares)


def _calculate_ratio_table(
    ticker: str,
    quarterly: bool = False,
    accession_numbers: list = None,
    conn=None,
    income_statement=None,
    balance_sheet=None,
    cash_flow=None,
    pivot: bool = True,
):
    kwargs = {
        "ticker": ticker,
        "quarterly": quarterly,
        "accession_numbers": accession_numbers,
        "conn": conn,
    }
    # Income statement values
    if income_statement is None:
        income_statement = IncomeStatement(**kwargs)

    # Balance Sheet
    if balance_sheet is None:
        balance_sheet = BalanceSheet(**kwargs)
    if cash_flow is None:
        cash_flow = CashFlow(**kwargs)
    candles = Candles(conn=conn)
    use_ttm = quarterly

    # Shares are not additive, so use reported share rows only. In quarterly
    # mode, fill_q4() creates synthetic flow rows; those are invalid for shares.
    shares = _get_ratio_shares(
        ticker=ticker,
        quarterly=quarterly,
        income_statement=income_statement,
        conn=conn,
    )

    # Income statement ratios: prices averaged over the full fiscal period
    is_prices = candles.get_period_prices(income_statement.eps)
    pe = _calculate_ratio(
        income_statement.eps, is_prices, "ratio_value", adjust_ttm=use_ttm
    ).with_columns(pl.lit("pe_ratio").alias("ratio_label"))

    # P/S = price / (revenue / shares) = price per revenue-per-share
    _revenue = income_statement.revenue
    if not _revenue.is_empty() and "period_end" in _revenue.columns:
        revenue_per_share = (
            _revenue.join(shares, on="period_end", how="left")
            .with_columns((pl.col("value") / pl.col("shares")).alias("value"))
            .drop("shares")
        )
    else:
        revenue_per_share = pl.DataFrame(schema={"ticker": pl.String, "period_end": pl.String, "value": pl.Float64})
    ps = _calculate_ratio(
        revenue_per_share, is_prices, "ratio_value", adjust_ttm=use_ttm
    ).with_columns(pl.lit("ps_ratio").alias("ratio_label"))

    # P/FCF = price / (free cash flow / shares)
    _fcf = cash_flow.free_cash_flow
    cash_flow_prices = candles.get_period_prices(_fcf)
    if not _fcf.is_empty() and "period_end" in _fcf.columns:
        free_cash_flow_per_share = (
            _fcf.join(shares, on="period_end", how="left")
            .with_columns((pl.col("value") / pl.col("shares")).alias("value"))
            .drop("shares")
        )
    else:
        free_cash_flow_per_share = pl.DataFrame(schema={"ticker": pl.String, "period_end": pl.String, "value": pl.Float64})
    pfcf = _calculate_ratio(
        free_cash_flow_per_share,
        cash_flow_prices,
        "ratio_value",
        adjust_ttm=use_ttm,
    ).with_columns(pl.lit("pfcf_ratio").alias("ratio_label"))

    # P/B = price / (equity / shares) — balance sheet is point-in-time, never TTM.
    # Use join_asof so fiscal year-ends (e.g. 12/31/2025) that have no exact
    # quarterly shares row still get the most recent shares on or before that date.
    _equity = balance_sheet.total_equity
    bs_prices = candles.get_period_prices(_equity)
    if not _equity.is_empty() and "period_end" in _equity.columns:
        book_value_per_share = (
            _equity.sort("period_end")
            .join_asof(shares, on="period_end", strategy="backward")
            .with_columns((pl.col("value") / pl.col("shares")).alias("value"))
            .drop("shares")
        )
    else:
        book_value_per_share = pl.DataFrame(schema={"ticker": pl.String, "period_end": pl.String, "value": pl.Float64})
    pb = _calculate_ratio(
        book_value_per_share, bs_prices, "ratio_value", adjust_ttm=False
    ).with_columns(pl.lit("pb_ratio").alias("ratio_label"))

    # Keep only the columns needed for pivoting, rename ratio_value → value,
    # and deduplicate so each (ratio_label, period_end) has exactly one row
    # (multiple accession numbers can cover the same fiscal year-end date).
    # Sort nulls last so unique(keep="first") prefers non-null values.
    df = (
        pl.concat([pe, ps, pb, pfcf], how="diagonal_relaxed")
        .select(["ratio_label", "period_end", "ratio_value"])
        .rename({"ratio_value": "value"})
        .sort(["ratio_label", "period_end", pl.col("value").is_null()])
        .unique(subset=["ratio_label", "period_end"], maintain_order=True, keep="first")
    )
    if not pivot:
        return df.sort(["ratio_label", "period_end"])

    return pivot_statement(df, date_col="period_end", label_col="ratio_label")
