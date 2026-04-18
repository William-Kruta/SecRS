import polars as pl

from .balance_sheet import BalanceSheet
from .income_statement import IncomeStatement
from .ratios import _get_ratio_shares
from .valuation import _empty_labeled, _empty_metric, _first_available_component, _ratio, _total_cash, _total_debt
from ..utils.formatting import pivot_statement


def _point_metric(df: pl.DataFrame, alias: str) -> pl.DataFrame:
    if df.is_empty():
        return _empty_metric(alias)

    return (
        df.with_columns(pl.col("period_end").cast(pl.Utf8).str.slice(0, 10))
        .sort(["ticker", "period_end"])
        .unique(subset=["ticker", "period_end"], keep="last")
        .select(["ticker", "period_end", pl.col("value").alias(alias)])
    )


def _cash_only(balance_sheet: BalanceSheet) -> pl.DataFrame:
    # Prefer pure cash/equivalents for cash ratio. If unavailable, fall back to
    # the broader cash + short-term investments concept rather than returning no data.
    return _first_available_component(
        balance_sheet.data,
        [
            ["CashAndCashEquivalentsAtCarryingValue"],
            ["CashCashEquivalentsAndShortTermInvestments"],
        ],
        "value",
    )


def _quick_assets(balance_sheet: BalanceSheet) -> pl.DataFrame:
    cash = _total_cash(balance_sheet).rename({"cash": "cash"})
    receivables = _point_metric(balance_sheet.accounts_receivable, "receivables")

    if cash.is_empty():
        return _empty_metric("value")

    return (
        cash.join(receivables, on=["ticker", "period_end"], how="left")
        .with_columns(
            (pl.col("cash") + pl.col("receivables").fill_null(0)).alias("value")
        )
        .select(["ticker", "period_end", "value"])
    )


def _net_cash(balance_sheet: BalanceSheet) -> pl.DataFrame:
    cash = _total_cash(balance_sheet)
    debt = _total_debt(balance_sheet)

    if cash.is_empty():
        return _empty_metric("value")

    return (
        cash.join(debt, on=["ticker", "period_end"], how="left")
        .with_columns((pl.col("cash") - pl.col("debt").fill_null(0)).alias("value"))
        .select(["ticker", "period_end", "value"])
    )


def _net_cash_per_share(net_cash: pl.DataFrame, shares: pl.DataFrame) -> pl.DataFrame:
    if net_cash.is_empty() or shares.is_empty():
        return _empty_labeled("net_cash_per_share", "liquidity_label")

    shares_sorted = shares.sort("period_end")
    return (
        net_cash.sort("period_end")
        .join_asof(shares_sorted, on="period_end", strategy="backward")
        .with_columns(
            pl.when(pl.col("shares").is_null() | (pl.col("shares").abs() <= 1))
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col("value") / pl.col("shares"))
            .alias("value")
        )
        .select(["ticker", "period_end", "value"])
        .with_columns(pl.lit("net_cash_per_share").alias("liquidity_label"))
    )


def _as_labeled(df: pl.DataFrame, label: str) -> pl.DataFrame:
    return df.with_columns(pl.lit(label).alias("liquidity_label")).select(
        ["liquidity_label", "period_end", "value"]
    )


def _calculate_liquidity_table(
    ticker: str,
    quarterly: bool = False,
    accession_numbers: list = None,
    conn=None,
    income_statement=None,
    balance_sheet=None,
    pivot: bool = True,
) -> pl.DataFrame:
    kwargs = {
        "ticker": ticker,
        "quarterly": quarterly,
        "accession_numbers": accession_numbers,
        "conn": conn,
    }
    if income_statement is None:
        income_statement = IncomeStatement(**kwargs)
    if balance_sheet is None:
        balance_sheet = BalanceSheet(**kwargs)

    current_assets = _point_metric(balance_sheet.current_assets, "value")
    current_liabilities = _point_metric(balance_sheet.current_liabilities, "value")
    quick_assets = _quick_assets(balance_sheet)
    cash = _cash_only(balance_sheet)
    net_cash = _net_cash(balance_sheet)
    shares = _get_ratio_shares(
        ticker=ticker,
        quarterly=quarterly,
        income_statement=income_statement,
        conn=conn,
    )

    rows = pl.concat(
        [
            _ratio(current_assets, current_liabilities, "current_ratio", "liquidity_label"),
            _ratio(quick_assets, current_liabilities, "quick_ratio", "liquidity_label"),
            _ratio(cash, current_liabilities, "cash_ratio", "liquidity_label"),
            _as_labeled(net_cash, "net_cash"),
            _net_cash_per_share(net_cash, shares),
        ],
        how="diagonal_relaxed",
    ).select(["liquidity_label", "period_end", "value"])

    if not pivot:
        return rows.sort(["liquidity_label", "period_end"])

    return pivot_statement(rows, date_col="period_end", label_col="liquidity_label")


__all__ = ["_calculate_liquidity_table"]
