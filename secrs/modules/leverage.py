import polars as pl

from .balance_sheet import BalanceSheet
from .cash_flow import CashFlow
from .income_statement import IncomeStatement
from .liquidity import _point_metric
from .valuation import _ebitda, _empty_labeled, _empty_metric, _ratio, _total_cash, _total_debt, _ttm_flow_value
from ..utils.formatting import pivot_statement


def _net_debt(balance_sheet: BalanceSheet) -> pl.DataFrame:
    debt = _total_debt(balance_sheet)
    cash = _total_cash(balance_sheet)

    if debt.is_empty():
        return _empty_metric("value")

    return (
        debt.join(cash, on=["ticker", "period_end"], how="left")
        .with_columns((pl.col("debt") - pl.col("cash").fill_null(0)).alias("value"))
        .select(["ticker", "period_end", "value"])
    )


def _interest_coverage(
    income_statement: IncomeStatement,
    quarterly: bool,
) -> pl.DataFrame:
    operating_income = _ttm_flow_value(
        income_statement.operating_income, "value", quarterly
    )
    interest_expense = _ttm_flow_value(
        income_statement.interest_expense, "value", quarterly
    )
    return _ratio(operating_income, interest_expense, "interest_coverage", "leverage_label")


def _calculate_leverage_table(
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

    debt = _total_debt(balance_sheet).rename({"debt": "value"})
    equity = _point_metric(balance_sheet.total_equity, "value")
    assets = _point_metric(balance_sheet.total_assets, "value")
    net_debt = _net_debt(balance_sheet)
    ebitda = _ttm_flow_value(_ebitda(income_statement, cash_flow), "value", quarterly)

    rows = pl.concat(
        [
            _ratio(
                debt,
                equity,
                "debt_to_equity",
                "leverage_label",
                null_when_nonpositive_denominator=True,
            ),
            _ratio(
                debt,
                assets,
                "debt_to_assets",
                "leverage_label",
                null_when_nonpositive_denominator=True,
            ),
            _ratio(
                net_debt,
                ebitda,
                "net_debt_to_ebitda",
                "leverage_label",
                null_when_nonpositive_denominator=True,
            ),
            _interest_coverage(income_statement, quarterly),
        ],
        how="diagonal_relaxed",
    ).select(["leverage_label", "period_end", "value"])

    if not pivot:
        return rows.sort(["leverage_label", "period_end"])

    return pivot_statement(rows, date_col="period_end", label_col="leverage_label")


__all__ = ["_calculate_leverage_table"]
