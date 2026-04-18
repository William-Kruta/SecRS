import polars as pl

from .balance_sheet import BalanceSheet
from .cash_flow import CashFlow
from .income_statement import IncomeStatement
from .valuation import _empty_labeled, _empty_metric, _ratio, _total_cash, _total_debt, _ttm_flow_value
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


def _invested_capital(balance_sheet: BalanceSheet) -> pl.DataFrame:
    debt = _total_debt(balance_sheet)
    cash = _total_cash(balance_sheet)
    equity = _point_metric(balance_sheet.total_equity, "equity")

    return (
        equity.join(debt, on=["ticker", "period_end"], how="left")
        .join(cash, on=["ticker", "period_end"], how="left")
        .with_columns(
            (
                pl.col("equity")
                + pl.col("debt").fill_null(0)
                - pl.col("cash").fill_null(0)
            ).alias("value")
        )
        .select(["ticker", "period_end", "value"])
    )


def _effective_tax_rate(
    income_statement: IncomeStatement,
    quarterly: bool,
) -> pl.DataFrame:
    pretax_income = _ttm_flow_value(
        income_statement.pretax_income, "pretax_income", quarterly
    )
    income_tax = _ttm_flow_value(income_statement.income_tax, "income_tax", quarterly)

    if pretax_income.is_empty() or income_tax.is_empty():
        return _empty_metric("tax_rate")

    return (
        pretax_income.join(income_tax, on=["ticker", "period_end"], how="left")
        .with_columns(
            pl.when(
                pl.col("pretax_income").is_null()
                | (pl.col("pretax_income") <= 0)
                | pl.col("income_tax").is_null()
            )
            .then(0.0)
            .otherwise((pl.col("income_tax") / pl.col("pretax_income")).clip(0.0, 1.0))
            .alias("tax_rate")
        )
        .select(["ticker", "period_end", "tax_rate"])
    )


def _nopat(
    income_statement: IncomeStatement,
    quarterly: bool,
) -> pl.DataFrame:
    operating_income = _ttm_flow_value(
        income_statement.operating_income, "operating_income", quarterly
    )
    tax_rate = _effective_tax_rate(income_statement, quarterly)

    if operating_income.is_empty():
        return _empty_metric("value")
    if tax_rate.is_empty():
        return operating_income.rename({"operating_income": "value"})

    return (
        operating_income.join(tax_rate, on=["ticker", "period_end"], how="left")
        .with_columns(
            (pl.col("operating_income") * (1 - pl.col("tax_rate").fill_null(0))).alias(
                "value"
            )
        )
        .select(["ticker", "period_end", "value"])
    )


def _calculate_margin_table(
    ticker: str,
    quarterly: bool = False,
    accession_numbers: list = None,
    conn=None,
    income_statement=None,
    balance_sheet=None,
    cash_flow=None,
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
    if cash_flow is None:
        cash_flow = CashFlow(**kwargs)

    revenue = _ttm_flow_value(income_statement.revenue, "value", quarterly)
    gross_profit = _ttm_flow_value(income_statement.gross_profit, "value", quarterly)
    operating_income = _ttm_flow_value(
        income_statement.operating_income, "value", quarterly
    )
    net_income = _ttm_flow_value(income_statement.net_income, "value", quarterly)
    free_cash_flow = _ttm_flow_value(cash_flow.free_cash_flow, "value", quarterly)

    total_assets = _point_metric(balance_sheet.total_assets, "value")
    total_equity = _point_metric(balance_sheet.total_equity, "value")
    invested_capital = _invested_capital(balance_sheet)
    nopat = _nopat(income_statement, quarterly)

    rows = pl.concat(
        [
            _ratio(gross_profit, revenue, "gross_margin", "margin_label"),
            _ratio(operating_income, revenue, "operating_margin", "margin_label"),
            _ratio(net_income, revenue, "net_margin", "margin_label"),
            _ratio(free_cash_flow, revenue, "fcf_margin", "margin_label"),
            _ratio(net_income, total_assets, "roa", "margin_label"),
            _ratio(
                net_income,
                total_equity,
                "roe",
                "margin_label",
                null_when_nonpositive_denominator=True,
            ),
            _ratio(
                nopat,
                invested_capital,
                "roic",
                "margin_label",
                null_when_nonpositive_denominator=True,
            ),
        ],
        how="diagonal_relaxed",
    ).select(["margin_label", "period_end", "value"])

    if not pivot:
        return rows.sort(["margin_label", "period_end"])

    return pivot_statement(rows, date_col="period_end", label_col="margin_label")


__all__ = ["_calculate_margin_table"]
