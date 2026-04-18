from __future__ import annotations

import polars as pl

from ..data.db import init_tables, insert_data, STATEMENT_COLUMNS, STATEMENT_PK_COLUMNS
from ..periphery.cik import get_cik
from ..utils.fetch import fetch_xbrl_statement
from ..utils.formatting import pivot_statement
from ..utils.metrics import get_metric, fill_q4
from ..periphery.statement_loader import batch_get_statements, get_statements


STATEMENT_NAME = "cash_flow"

# us-gaap XBRL concepts for the cash flow statement, in standard order.
# Cash flow items are duration concepts: entries have both `start` and `end`.
CF_CONCEPTS: list[str] = [
    # ── Operating activities ─────────────────────────────────────────────────
    "NetIncomeLoss",
    "DepreciationDepletionAndAmortization",
    "DepreciationAndAmortization",
    "Depreciation",
    "AmortizationOfIntangibleAssets",
    "ShareBasedCompensation",
    "DeferredIncomeTaxExpenseBenefit",
    "GainLossOnSaleOfPropertyPlantEquipment",
    "ImpairmentOfLongLivedAssetsHeldForUse",
    "IncreaseDecreaseInAccountsReceivable",
    "IncreaseDecreaseInInventories",
    "IncreaseDecreaseInPrepaidDeferredExpenseAndOtherAssets",
    "IncreaseDecreaseInAccountsPayable",
    "IncreaseDecreaseInAccruedLiabilities",
    "IncreaseDecreaseInDeferredRevenue",
    "IncreaseDecreaseInContractWithCustomerLiability",
    "OtherOperatingActivitiesCashFlowStatement",
    "NetCashProvidedByUsedInOperatingActivities",
    # ── Investing activities ──────────────────────────────────────────────────
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "ProceedsFromSaleOfPropertyPlantAndEquipment",
    "PaymentsToAcquireBusinessesNetOfCashAcquired",
    "ProceedsFromDivestitureOfBusinesses",
    "PaymentsToAcquireInvestments",
    "PaymentsToAcquireMarketableSecurities",
    "ProceedsFromSaleAndMaturityOfMarketableSecurities",
    "ProceedsFromSaleOfInvestments",
    "PaymentsForProceedsFromOtherInvestingActivities",
    "NetCashProvidedByUsedInInvestingActivities",
    # ── Financing activities ──────────────────────────────────────────────────
    "ProceedsFromIssuanceOfCommonStock",
    "ProceedsFromIssuanceOfLongTermDebt",
    "ProceedsFromIssuanceOfDebt",
    "RepaymentsOfLongTermDebt",
    "RepaymentsOfDebt",
    "PaymentsOfDividends",
    "PaymentsForRepurchaseOfCommonStock",
    "ProceedsFromRepaymentsOfShortTermDebt",
    "PaymentsOfFinancingCosts",
    "NetCashProvidedByUsedInFinancingActivities",
    # ── Net change & ending balance ───────────────────────────────────────────
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
    "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
]


OPERATING_CASH_FLOW_CONCEPTS = [
    "NetCashProvidedByUsedInOperatingActivities",
]

CAPITAL_EXPENDITURE_CONCEPTS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
]

FREE_CASH_FLOW_CONCEPTS = [
    # Some companies report FCF directly; most require OCF - capex
    "NetCashProvidedByUsedInOperatingActivities",
]

STOCK_BASED_COMPENSATION_CONCEPTS = [
    "ShareBasedCompensation",
    "AllocatedShareBasedCompensationExpense",
    "EmployeeBenefitsAndShareBasedCompensation",
]

STOCK_ISSUANCE_CONCEPTS = [
    "ProceedsFromIssuanceOfCommonStock",
    "ProceedsFromIssuanceOfCommonStockNet",
    "ProceedsFromStockOptionsExercised",
]

STOCK_BUYBACK_CONCEPTS = [
    "PaymentsForRepurchaseOfCommonStock",
    "PaymentsForRepurchaseOfEquity",
]

DIVIDENDS_CONCEPTS = [
    "PaymentsOfDividends",
    "PaymentsOfDividendsCommonStock",
    "PaymentsOfDividendsPreferredStockAndPreferenceStock",
]

DEPRECIATION_AMORTIZATION_CONCEPTS = [
    "DepreciationDepletionAndAmortization",
    "DepreciationAndAmortization",
    "Depreciation",
]

DEBT_ISSUANCE_CONCEPTS = [
    "ProceedsFromIssuanceOfLongTermDebt",
    "ProceedsFromIssuanceOfDebt",
    "ProceedsFromLongTermLinesOfCredit",
]

DEBT_REPAYMENT_CONCEPTS = [
    "RepaymentsOfLongTermDebt",
    "RepaymentsOfDebt",
    "RepaymentsOfLinesOfCredit",
]


def _quarterize_ytd_cash_flow(df: pl.DataFrame) -> pl.DataFrame:
    """Convert YTD 10-Q cash-flow rows into isolated quarterly rows.

    Cash-flow statements in 10-Q filings are often cumulative from fiscal-year
    start. Q1 is already an isolated quarter; Q2 and Q3 need to subtract the
    prior cumulative value when their period_start matches the same fiscal-year
    start.

    Uses vectorised Polars window expressions instead of a Python-level loop:
    within each (ticker, concept, fiscal-year-start) group sorted by period_end,
    the previous row's YTD value is subtracted to isolate the quarter, and
    period_start is updated to previous_period_end + 1 day.
    """
    if df.is_empty():
        return df

    # Normalise date strings and pick the shortest-period row per
    # (ticker, concept, period_end) to avoid duplicate YTD entries.
    normalized = (
        df.with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).alias("period_end"),
            pl.col("period_start").cast(pl.Utf8).str.slice(0, 10).alias("period_start"),
        )
        .with_columns(
            (pl.col("period_end").str.to_date() - pl.col("period_start").str.to_date())
            .dt.total_days()
            .alias("_period_days")
        )
        .sort(["ticker", "concept", "period_end", "_period_days"])
        .unique(subset=["ticker", "concept", "period_end"], keep="first")
    )

    # Group by (ticker, concept, fiscal-year-start = original period_start).
    # Within each group, shift(1) gives the previous row's cumulative YTD value
    # and period_end — exactly what the Python loop was tracking in its dict.
    group_keys = ["ticker", "concept", "period_start"]
    is_q2_or_q3 = (
        pl.col("fiscal_period").is_in(["Q2", "Q3"])
        & pl.col("period_start").is_not_null()
    )
    prev_value = pl.col("value").shift(1).over(group_keys)
    prev_end = pl.col("period_end").shift(1).over(group_keys)
    isolated_value = pl.col("value") - prev_value
    new_period_start = (
        prev_end.str.to_date() + pl.duration(days=1)
    ).dt.to_string("%Y-%m-%d")

    return (
        normalized.sort(["ticker", "concept", "period_start", "period_end"])
        .with_columns(
            pl.when(is_q2_or_q3 & isolated_value.is_not_null())
            .then(isolated_value)
            .otherwise(pl.col("value"))
            .alias("value"),
            pl.when(is_q2_or_q3 & new_period_start.is_not_null())
            .then(new_period_start)
            .otherwise(pl.col("period_start"))
            .alias("period_start"),
        )
        .drop("_period_days")
        .select(df.columns)
    )


def get_cash_flow(
    ticker: str,
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    force_refresh: bool = False,
) -> pl.DataFrame:
    df = get_statements(
        tickers=ticker,
        statement_name=STATEMENT_NAME,
        statement_columns=STATEMENT_COLUMNS,
        pk_cols=STATEMENT_PK_COLUMNS,
        concepts=CF_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=False,
        force_refresh=force_refresh,
    )
    if quarterly:
        df = _quarterize_ytd_cash_flow(df)
    if pivot and not df.is_empty():
        df = pivot_statement(df)
    return df


def batch_get_cash_flows(
    tickers: list[str],
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    max_workers: int = 6,
    force_refresh: bool = False,
) -> pl.DataFrame:
    df = batch_get_statements(
        tickers=tickers,
        statement_name=STATEMENT_NAME,
        statement_columns=STATEMENT_COLUMNS,
        pk_cols=STATEMENT_PK_COLUMNS,
        concepts=CF_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=False,
        max_workers=max_workers,
        force_refresh=force_refresh,
    )
    if quarterly:
        df = _quarterize_ytd_cash_flow(df)
    if pivot and not df.is_empty():
        frames = []
        for ticker in df["ticker"].unique().sort().to_list():
            wide = pivot_statement(df.filter(pl.col("ticker") == ticker))
            wide = wide.with_columns(pl.lit(ticker).alias("ticker"))
            frames.append(
                wide.select(
                    ["ticker"] + [col for col in wide.columns if col != "ticker"]
                )
            )
        return pl.concat(frames, how="diagonal_relaxed")
    return df


def _ensure_annual_for_fill_q4(
    ticker: str,
    quarterly_data: pl.DataFrame,
    conn,
    force_refresh: bool = False,
) -> pl.DataFrame:
    """Fetch annual 10-K cash-flow data for fill_q4 synthesis."""
    annual_data = get_cash_flow(
        ticker=ticker,
        quarterly=False,
        accession_numbers=[],
        conn=conn,
        force_refresh=force_refresh,
    )

    if quarterly_data.is_empty():
        return annual_data

    q_latest = quarterly_data["period_end"].cast(pl.Utf8).str.slice(0, 10).max()
    a_latest = (
        annual_data["period_end"].cast(pl.Utf8).str.slice(0, 10).max()
        if not annual_data.is_empty()
        else ""
    )

    if a_latest <= q_latest:
        fresh = fetch_xbrl_statement(
            ticker=ticker,
            concepts=CF_CONCEPTS,
            cik=get_cik(ticker=ticker, conn=conn),
            filing_type="10-K",
            statement_name=STATEMENT_NAME,
        )
        if not fresh.is_empty():
            insert_data(
                fresh,
                db_cols=fresh.columns,
                table_name="statements",
                conn=conn,
                pk_cols=STATEMENT_PK_COLUMNS,
                upsert=True,
            )
            annual_data = get_cash_flow(
                ticker=ticker,
                quarterly=False,
                accession_numbers=[],
                conn=conn,
                force_refresh=False,
            )

    return annual_data


class CashFlow:
    def __init__(
        self,
        ticker: str,
        quarterly: bool = False,
        accession_numbers: list = None,
        conn=None,
        force_refresh: bool = False,
    ):
        self.ticker = ticker.upper()
        self.conn = init_tables() if conn is None else conn

        self.data = get_cash_flow(
            ticker=self.ticker,
            quarterly=quarterly,
            accession_numbers=accession_numbers or [],
            conn=self.conn,
            force_refresh=force_refresh,
        )
        if quarterly:
            annual_data = _ensure_annual_for_fill_q4(
                ticker=self.ticker,
                quarterly_data=self.data,
                conn=self.conn,
                force_refresh=force_refresh,
            )
            if not self.data.is_empty():
                self.data = fill_q4(self.data, annual_data)
        self._operating_cash_flow = None
        self._capital_expenditures = None
        self._free_cash_flow = None
        self._stock_based_compensation = None
        self._stock_issuance = None
        self._stock_buybacks = None
        self._dividends = None
        self._depreciation_amortization = None
        self._debt_issuance = None
        self._debt_repayment = None

    @property
    def operating_cash_flow(self) -> pl.DataFrame:
        if self._operating_cash_flow is None:
            self._operating_cash_flow = get_metric(
                self.data, OPERATING_CASH_FLOW_CONCEPTS
            )
        return self._operating_cash_flow

    @property
    def capital_expenditures(self) -> pl.DataFrame:
        if self._capital_expenditures is None:
            self._capital_expenditures = get_metric(
                self.data, CAPITAL_EXPENDITURE_CONCEPTS
            )
        return self._capital_expenditures

    @property
    def free_cash_flow(self) -> pl.DataFrame:
        """Operating cash flow minus capital expenditures."""
        if self._free_cash_flow is None:
            ocf = self.operating_cash_flow
            capex = self.capital_expenditures
            if ocf.is_empty() or capex.is_empty():
                self._free_cash_flow = ocf
            else:
                ocf_vals = ocf.select(["period_end", "period_start", "value"]).rename(
                    {"value": "ocf"}
                )
                capex_vals = capex.select(
                    ["period_end", "period_start", "value"]
                ).rename({"value": "capex"})
                joined = ocf_vals.join(
                    capex_vals, on=["period_end", "period_start"], how="left"
                )
                self._free_cash_flow = (
                    ocf.join(
                        joined.select(["period_end", "period_start", "ocf", "capex"]),
                        on=["period_end", "period_start"],
                        how="left",
                    )
                    .with_columns(
                        (pl.col("ocf") - pl.col("capex").fill_null(0)).alias("value")
                    )
                    .drop(["ocf", "capex"])
                )
        return self._free_cash_flow

    @property
    def stock_based_compensation(self) -> pl.DataFrame:
        if self._stock_based_compensation is None:
            self._stock_based_compensation = get_metric(
                self.data, STOCK_BASED_COMPENSATION_CONCEPTS
            )
        return self._stock_based_compensation

    @property
    def stock_issuance(self) -> pl.DataFrame:
        if self._stock_issuance is None:
            self._stock_issuance = get_metric(self.data, STOCK_ISSUANCE_CONCEPTS)
        return self._stock_issuance

    @property
    def stock_buybacks(self) -> pl.DataFrame:
        if self._stock_buybacks is None:
            self._stock_buybacks = get_metric(self.data, STOCK_BUYBACK_CONCEPTS)
        return self._stock_buybacks

    @property
    def dividends(self) -> pl.DataFrame:
        if self._dividends is None:
            self._dividends = get_metric(self.data, DIVIDENDS_CONCEPTS)
        return self._dividends

    @property
    def depreciation_amortization(self) -> pl.DataFrame:
        if self._depreciation_amortization is None:
            self._depreciation_amortization = get_metric(
                self.data, DEPRECIATION_AMORTIZATION_CONCEPTS
            )
        return self._depreciation_amortization

    @property
    def debt_issuance(self) -> pl.DataFrame:
        if self._debt_issuance is None:
            self._debt_issuance = get_metric(self.data, DEBT_ISSUANCE_CONCEPTS)
        return self._debt_issuance

    @property
    def debt_repayment(self) -> pl.DataFrame:
        if self._debt_repayment is None:
            self._debt_repayment = get_metric(self.data, DEBT_REPAYMENT_CONCEPTS)
        return self._debt_repayment


__all__ = [
    "get_cash_flow",
    "batch_get_cash_flows",
    "CF_CONCEPTS",
    "OPERATING_CASH_FLOW_CONCEPTS",
    "CAPITAL_EXPENDITURE_CONCEPTS",
    "FREE_CASH_FLOW_CONCEPTS",
    "STOCK_BASED_COMPENSATION_CONCEPTS",
    "STOCK_ISSUANCE_CONCEPTS",
    "STOCK_BUYBACK_CONCEPTS",
    "DIVIDENDS_CONCEPTS",
    "DEPRECIATION_AMORTIZATION_CONCEPTS",
    "DEBT_ISSUANCE_CONCEPTS",
    "DEBT_REPAYMENT_CONCEPTS",
    "CashFlow",
]
