import polars as pl

from .balance_sheet import BalanceSheet
from .cash_flow import CashFlow
from .income_statement import IncomeStatement
from .ratios import _apply_ttm, _get_ratio_shares, _select_flow_periods
from ..periphery.candles import Candles
from ..utils.formatting import pivot_statement


DEBT_COMPONENT_CONCEPTS = [
    "LongTermDebtNoncurrent",
    "LongTermDebt",
    "LongTermDebtCurrent",
    "ShortTermBorrowings",
]

CASH_COMPONENT_CONCEPTS = [
    "CashCashEquivalentsAndShortTermInvestments",
    "CashAndCashEquivalentsAtCarryingValue",
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
]


DENOMINATOR_EPSILON = 1.0


def _empty_metric(value_col: str = "value") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": pl.Series([], dtype=pl.String),
            "period_end": pl.Series([], dtype=pl.String),
            value_col: pl.Series([], dtype=pl.Float64),
        }
    )


def _empty_labeled(label: str, label_col: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": pl.Series([], dtype=pl.String),
            "period_end": pl.Series([], dtype=pl.String),
            "value": pl.Series([], dtype=pl.Float64),
            label_col: pl.Series([], dtype=pl.String),
        }
    ).with_columns(pl.lit(label).alias(label_col))


def _ratio(
    numerator: pl.DataFrame,
    denominator: pl.DataFrame,
    label: str,
    label_col: str,
    *,
    denominator_col: str = "value",
    null_when_nonpositive_denominator: bool = False,
) -> pl.DataFrame:
    if numerator.is_empty() or denominator.is_empty():
        return _empty_labeled(label, label_col)

    invalid_denominator = pl.col("denominator").is_null() | (
        pl.col("denominator").abs() <= DENOMINATOR_EPSILON
    )
    if null_when_nonpositive_denominator:
        invalid_denominator = invalid_denominator | (pl.col("denominator") <= 0)

    return (
        numerator.rename({"value": "numerator"})
        .join(
            denominator.rename({denominator_col: "denominator"}),
            on=["ticker", "period_end"],
            how="left",
        )
        .with_columns(
            pl.when(invalid_denominator)
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col("numerator") / pl.col("denominator"))
            .alias("value")
        )
        .select(["ticker", "period_end", "value"])
        .with_columns(pl.lit(label).alias(label_col))
    )


def _one_row_per_period(df: pl.DataFrame) -> pl.DataFrame:
    if df.is_empty():
        return df

    sort_cols = ["ticker", "concept", "period_end"]
    if "accession_number" in df.columns:
        sort_cols.append("accession_number")

    return (
        df.with_columns(pl.col("period_end").cast(pl.Utf8).str.slice(0, 10))
        .sort(sort_cols)
        .unique(subset=["ticker", "concept", "period_end"], keep="last")
    )


def _first_available_component(
    df: pl.DataFrame,
    concept_groups: list[list[str]],
    alias: str,
) -> pl.DataFrame:
    if df.is_empty():
        return _empty_metric(alias)

    rows = []
    cleaned = _one_row_per_period(df)
    periods = (
        cleaned.select(["ticker", "period_end"])
        .unique()
        .sort(["ticker", "period_end"])
        .iter_rows(named=True)
    )

    for period in periods:
        period_df = cleaned.filter(
            (pl.col("ticker") == period["ticker"])
            & (pl.col("period_end") == period["period_end"])
        )
        value = None
        for concepts in concept_groups:
            component = period_df.filter(pl.col("concept").is_in(concepts))
            if not component.is_empty():
                value = component["value"].sum()
                break

        if value is not None:
            rows.append(
                {
                    "ticker": period["ticker"],
                    "period_end": period["period_end"],
                    alias: value,
                }
            )

    return pl.DataFrame(rows) if rows else _empty_metric(alias)


def _balance_sheet_prices(balance_sheet: BalanceSheet, candles: Candles) -> pl.DataFrame:
    price_source = balance_sheet.data.select(["ticker", "period_start", "period_end"]).unique()
    return candles.get_period_prices(price_source).rename({"average": "price"})


def _market_cap(
    balance_sheet: BalanceSheet,
    shares: pl.DataFrame,
    candles: Candles,
) -> pl.DataFrame:
    prices = _balance_sheet_prices(balance_sheet, candles)
    shares_sorted = shares.sort("period_end")

    return (
        prices.sort("period_end")
        .join_asof(shares_sorted, on="period_end", strategy="backward")
        .with_columns((pl.col("price") * pl.col("shares")).alias("value"))
        .select(["ticker", "period_end", "value"])
    )


def _total_cash(balance_sheet: BalanceSheet) -> pl.DataFrame:
    # Prefer the inclusive cash + short-term investments concept. If absent,
    # fall back to summing cash equivalents and short-term investment concepts.
    return _first_available_component(
        balance_sheet.data,
        [
            ["CashCashEquivalentsAndShortTermInvestments"],
            [
                "CashAndCashEquivalentsAtCarryingValue",
                "ShortTermInvestments",
                "MarketableSecuritiesCurrent",
            ],
        ],
        "cash",
    )


def _total_debt(balance_sheet: BalanceSheet) -> pl.DataFrame:
    # Prefer non-current + current debt components. If the filer only reports
    # aggregate long-term debt, use that plus short-term borrowings.
    return _first_available_component(
        balance_sheet.data,
        [
            ["LongTermDebtNoncurrent", "LongTermDebtCurrent", "ShortTermBorrowings"],
            ["LongTermDebt", "LongTermDebtCurrent", "ShortTermBorrowings"],
        ],
        "debt",
    )


def _enterprise_value(
    market_cap: pl.DataFrame,
    balance_sheet: BalanceSheet,
) -> pl.DataFrame:
    cash = _total_cash(balance_sheet)
    debt = _total_debt(balance_sheet)

    return (
        market_cap.rename({"value": "market_cap"})
        .join(cash, on=["ticker", "period_end"], how="left")
        .join(debt, on=["ticker", "period_end"], how="left")
        .with_columns(
            (
                pl.col("market_cap")
                + pl.col("debt").fill_null(0)
                - pl.col("cash").fill_null(0)
            ).alias("value")
        )
        .select(["ticker", "period_end", "value"])
    )


def _ttm_flow_value(flow_df: pl.DataFrame, alias: str, quarterly: bool) -> pl.DataFrame:
    if flow_df.is_empty():
        return _empty_metric(alias)

    selected = _select_flow_periods(flow_df)
    if quarterly:
        selected = _apply_ttm(selected)

    return selected.select(["ticker", "period_end", pl.col("value").alias(alias)])


def _ebitda(income_statement: IncomeStatement, cash_flow: CashFlow) -> pl.DataFrame:
    operating_income = _select_flow_periods(income_statement.operating_income).select(
        ["ticker", "period_end", "period_start", "value"]
    )
    depreciation = _select_flow_periods(cash_flow.depreciation_amortization).select(
        ["ticker", "period_end", "period_start", "value"]
    )

    if operating_income.is_empty():
        return operating_income
    if depreciation.is_empty():
        return operating_income

    return (
        operating_income.rename({"value": "operating_income"})
        .join(
            depreciation.rename({"value": "depreciation_amortization"}),
            on=["ticker", "period_end", "period_start"],
            how="left",
        )
        .with_columns(
            (
                pl.col("operating_income")
                + pl.col("depreciation_amortization").fill_null(0)
            ).alias("value")
        )
        .select(["ticker", "period_end", "period_start", "value"])
    )


def _ev_ratio(
    enterprise_value: pl.DataFrame,
    denominator: pl.DataFrame,
    alias: str,
) -> pl.DataFrame:
    return (
        enterprise_value.rename({"value": "enterprise_value"})
        .join(denominator, on=["ticker", "period_end"], how="left")
        .with_columns((pl.col("enterprise_value") / pl.col("value")).alias("value"))
        .select(["ticker", "period_end", "value"])
        .with_columns(pl.lit(alias).alias("valuation_label"))
    )


def _as_labeled(df: pl.DataFrame, label: str) -> pl.DataFrame:
    return df.with_columns(pl.lit(label).alias("valuation_label")).select(
        ["valuation_label", "period_end", "value"]
    )


def _calculate_valuation_table(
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

    candles = Candles(conn=conn)
    shares = _get_ratio_shares(
        ticker=ticker,
        quarterly=quarterly,
        income_statement=income_statement,
        conn=conn,
    )

    market_cap = _market_cap(balance_sheet, shares, candles)
    enterprise_value = _enterprise_value(market_cap, balance_sheet)

    revenue = _ttm_flow_value(income_statement.revenue, "value", quarterly)
    ebitda = _ttm_flow_value(_ebitda(income_statement, cash_flow), "value", quarterly)
    free_cash_flow = _ttm_flow_value(cash_flow.free_cash_flow, "value", quarterly)

    rows = pl.concat(
        [
            _as_labeled(market_cap, "market_cap"),
            _as_labeled(enterprise_value, "enterprise_value"),
            _ev_ratio(enterprise_value, revenue, "ev_sales_ratio"),
            _ev_ratio(enterprise_value, ebitda, "ev_ebitda_ratio"),
            _ev_ratio(enterprise_value, free_cash_flow, "ev_fcf_ratio"),
        ],
        how="diagonal_relaxed",
    ).select(["valuation_label", "period_end", "value"])

    if not pivot:
        return rows.sort(["valuation_label", "period_end"])

    return pivot_statement(rows, date_col="period_end", label_col="valuation_label")


__all__ = ["_calculate_valuation_table"]
