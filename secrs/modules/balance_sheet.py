from __future__ import annotations

import polars as pl

from ..data.db import init_tables, insert_data, STATEMENT_COLUMNS, STATEMENT_PK_COLUMNS
from ..periphery.cik import get_cik
from ..utils.fetch import fetch_xbrl_statement
from ..utils.metrics import get_metric
from ..periphery.statement_loader import batch_get_statements, get_statements


STATEMENT_NAME = "balance_sheet"

# us-gaap XBRL concepts for the balance sheet, in standard presentation order.
# Balance sheet items are point-in-time: entries have `end` but no `start`.
BS_CONCEPTS: list[str] = [
    # ── Current assets ──────────────────────────────────────────────────────
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsAndShortTermInvestments",
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
    "AccountsReceivableNetCurrent",
    "InventoryNet",
    "PrepaidExpenseAndOtherAssetsCurrent",
    "OtherAssetsCurrent",
    "AssetsCurrent",
    # ── Non-current assets ───────────────────────────────────────────────────
    "PropertyPlantAndEquipmentNet",
    "Goodwill",
    "IntangibleAssetsNetExcludingGoodwill",
    "FiniteLivedIntangibleAssetsNet",
    "LongTermInvestments",
    "MarketableSecuritiesNoncurrent",
    "OperatingLeaseRightOfUseAsset",
    "OtherAssetsNoncurrent",
    "AssetsNoncurrent",
    # ── Total assets ─────────────────────────────────────────────────────────
    "Assets",
    # ── Current liabilities ──────────────────────────────────────────────────
    "AccountsPayableCurrent",
    "AccruedLiabilitiesCurrent",
    "EmployeeRelatedLiabilitiesCurrent",
    "ShortTermBorrowings",
    "LongTermDebtCurrent",
    "DeferredRevenueCurrent",
    "ContractWithCustomerLiabilityCurrent",
    "OperatingLeaseLiabilityCurrent",
    "OtherLiabilitiesCurrent",
    "LiabilitiesCurrent",
    # ── Non-current liabilities ──────────────────────────────────────────────
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "DeferredIncomeTaxLiabilitiesNet",
    "OperatingLeaseLiabilityNoncurrent",
    "OtherLiabilitiesNoncurrent",
    "LiabilitiesNoncurrent",
    # ── Total liabilities ────────────────────────────────────────────────────
    "Liabilities",
    # ── Stockholders' equity ─────────────────────────────────────────────────
    "CommonStockValue",
    "AdditionalPaidInCapital",
    "RetainedEarningsAccumulatedDeficit",
    "AccumulatedOtherComprehensiveIncomeLossNetOfTax",
    "TreasuryStockValue",
    "StockholdersEquity",
    "StockholdersEquityAttributableToParent",
    # ── Total liabilities + equity ───────────────────────────────────────────
    "LiabilitiesAndStockholdersEquity",
]


TOTAL_CASH_CONCEPTS = [
    "CashCashEquivalentsAndShortTermInvestments",
    "CashAndCashEquivalentsAtCarryingValue",
    "ShortTermInvestments",
]

TOTAL_DEBT_CONCEPTS = [
    "LongTermDebtNoncurrent",
    "LongTermDebt",
    "ShortTermBorrowings",
    "LongTermDebtCurrent",
]

TOTAL_EQUITY_CONCEPTS = [
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "StockholdersEquityAttributableToParent",
    "StockholdersEquity",
]

TOTAL_ASSETS_CONCEPTS = [
    "Assets",
]

TOTAL_LIABILITIES_CONCEPTS = [
    "Liabilities",
]

CURRENT_ASSETS_CONCEPTS = [
    "AssetsCurrent",
]

CURRENT_LIABILITIES_CONCEPTS = [
    "LiabilitiesCurrent",
]

ACCOUNTS_RECEIVABLE_CONCEPTS = [
    "AccountsReceivableNetCurrent",
    "ReceivablesNetCurrent",
]

INVENTORY_CONCEPTS = [
    "InventoryNet",
    "InventoryFinishedGoodsNetOfReserves",
]

PROPERTY_PLANT_EQUIPMENT_CONCEPTS = [
    "PropertyPlantAndEquipmentNet",
    "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
]

GOODWILL_CONCEPTS = [
    "Goodwill",
]

INTANGIBLE_ASSETS_CONCEPTS = [
    "IntangibleAssetsNetExcludingGoodwill",
    "FiniteLivedIntangibleAssetsNet",
]

LONG_TERM_INVESTMENTS_CONCEPTS = [
    "LongTermInvestments",
    "MarketableSecuritiesNoncurrent",
]

RETAINED_EARNINGS_CONCEPTS = [
    "RetainedEarningsAccumulatedDeficit",
]


def _merge_annual_into_quarterly(
    ticker: str,
    quarterly_data: pl.DataFrame,
    annual_data: pl.DataFrame | None = None,
    conn=None,
) -> pl.DataFrame:
    """
    Merge annual 10-K balance sheet data into quarterly data.

    The 10-K balance sheet contains the fiscal year-end snapshot (e.g.
    12/31/2025) which is never filed as a 10-Q. This function fetches annual
    data and merges those rows in so P/B and other balance-sheet ratios are
    available for Q4 as well.

    Args:
        ticker: Stock ticker symbol
        quarterly_data: DataFrame containing quarterly balance sheet data
        annual_data: DataFrame containing annual balance sheet data
        conn: Deprecated; kept only for backwards-compatible signature tests.

    Returns:
        Merged DataFrame with annual period_ends added if not already present.
    """
    _ = ticker, conn
    if quarterly_data.is_empty() or annual_data is None or annual_data.is_empty():
        return quarterly_data

    existing_ends = set(
        quarterly_data["period_end"].cast(pl.Utf8).str.slice(0, 10).to_list()
    )
    new_rows = annual_data.filter(
        ~pl.col("period_end")
        .cast(pl.Utf8)
        .str.slice(0, 10)
        .is_in(existing_ends)
    )
    if new_rows.is_empty():
        return quarterly_data
    return pl.concat([quarterly_data, new_rows]).sort(["concept", "period_end"])


def get_balance_sheet(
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
        concepts=BS_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=pivot,
        force_refresh=force_refresh,
    )
    return df


def batch_get_balance_sheets(
    tickers: list[str],
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    max_workers: int = 6,
    force_refresh: bool = False,
) -> pl.DataFrame:
    return batch_get_statements(
        tickers=tickers,
        statement_name=STATEMENT_NAME,
        statement_columns=STATEMENT_COLUMNS,
        pk_cols=STATEMENT_PK_COLUMNS,
        concepts=BS_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=pivot,
        max_workers=max_workers,
        force_refresh=force_refresh,
    )


class BalanceSheet:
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

        self.data = get_balance_sheet(
            ticker=self.ticker,
            quarterly=quarterly,
            accession_numbers=accession_numbers or [],
            conn=self.conn,
            force_refresh=force_refresh,
        )
        if quarterly and not self.data.is_empty():
            annual_data = get_balance_sheet(
                ticker=self.ticker,
                quarterly=False,
                accession_numbers=[],
                conn=self.conn,
                force_refresh=force_refresh,
            )
            q_latest = self.data["period_end"].cast(pl.Utf8).str.slice(0, 10).max()
            a_latest = (
                annual_data["period_end"].cast(pl.Utf8).str.slice(0, 10).max()
                if not annual_data.is_empty()
                else ""
            )

            if a_latest <= q_latest:
                fresh = fetch_xbrl_statement(
                    ticker=self.ticker,
                    concepts=BS_CONCEPTS,
                    cik=get_cik(ticker=self.ticker, conn=self.conn),
                    filing_type="10-K",
                    statement_name=STATEMENT_NAME,
                )
                if not fresh.is_empty():
                    insert_data(
                        fresh,
                        db_cols=fresh.columns,
                        table_name="statements",
                        conn=self.conn,
                        pk_cols=STATEMENT_PK_COLUMNS,
                        upsert=True,
                    )
                    annual_data = fresh

            self.data = _merge_annual_into_quarterly(
                self.ticker, self.data, annual_data
            )
        self._total_cash = None
        self._total_debt = None
        self._total_equity = None
        self._total_assets = None
        self._total_liabilities = None
        self._current_assets = None
        self._current_liabilities = None
        self._accounts_receivable = None
        self._inventory = None
        self._property_plant_equipment = None
        self._goodwill = None
        self._intangible_assets = None
        self._long_term_investments = None
        self._retained_earnings = None

    @property
    def total_cash(self) -> pl.DataFrame:
        if self._total_cash is None:
            self._total_cash = get_metric(self.data, TOTAL_CASH_CONCEPTS)
        return self._total_cash

    @property
    def total_debt(self) -> pl.DataFrame:
        if self._total_debt is None:
            self._total_debt = get_metric(self.data, TOTAL_DEBT_CONCEPTS)
        return self._total_debt

    @property
    def total_equity(self) -> pl.DataFrame:
        if self._total_equity is None:
            self._total_equity = get_metric(self.data, TOTAL_EQUITY_CONCEPTS)
        return self._total_equity

    @property
    def total_assets(self) -> pl.DataFrame:
        if self._total_assets is None:
            self._total_assets = get_metric(self.data, TOTAL_ASSETS_CONCEPTS)
        return self._total_assets

    @property
    def total_liabilities(self) -> pl.DataFrame:
        if self._total_liabilities is None:
            self._total_liabilities = get_metric(self.data, TOTAL_LIABILITIES_CONCEPTS)
        return self._total_liabilities

    @property
    def current_assets(self) -> pl.DataFrame:
        if self._current_assets is None:
            self._current_assets = get_metric(self.data, CURRENT_ASSETS_CONCEPTS)
        return self._current_assets

    @property
    def current_liabilities(self) -> pl.DataFrame:
        if self._current_liabilities is None:
            self._current_liabilities = get_metric(
                self.data, CURRENT_LIABILITIES_CONCEPTS
            )
        return self._current_liabilities

    @property
    def accounts_receivable(self) -> pl.DataFrame:
        if self._accounts_receivable is None:
            self._accounts_receivable = get_metric(
                self.data, ACCOUNTS_RECEIVABLE_CONCEPTS
            )
        return self._accounts_receivable

    @property
    def inventory(self) -> pl.DataFrame:
        if self._inventory is None:
            self._inventory = get_metric(self.data, INVENTORY_CONCEPTS)
        return self._inventory

    @property
    def property_plant_equipment(self) -> pl.DataFrame:
        if self._property_plant_equipment is None:
            self._property_plant_equipment = get_metric(
                self.data, PROPERTY_PLANT_EQUIPMENT_CONCEPTS
            )
        return self._property_plant_equipment

    @property
    def goodwill(self) -> pl.DataFrame:
        if self._goodwill is None:
            self._goodwill = get_metric(self.data, GOODWILL_CONCEPTS)
        return self._goodwill

    @property
    def intangible_assets(self) -> pl.DataFrame:
        if self._intangible_assets is None:
            self._intangible_assets = get_metric(self.data, INTANGIBLE_ASSETS_CONCEPTS)
        return self._intangible_assets

    @property
    def long_term_investments(self) -> pl.DataFrame:
        if self._long_term_investments is None:
            self._long_term_investments = get_metric(
                self.data, LONG_TERM_INVESTMENTS_CONCEPTS
            )
        return self._long_term_investments

    @property
    def retained_earnings(self) -> pl.DataFrame:
        if self._retained_earnings is None:
            self._retained_earnings = get_metric(self.data, RETAINED_EARNINGS_CONCEPTS)
        return self._retained_earnings


__all__ = [
    "get_balance_sheet",
    "batch_get_balance_sheets",
    "BS_CONCEPTS",
    "TOTAL_ASSETS_CONCEPTS",
    "TOTAL_LIABILITIES_CONCEPTS",
    "TOTAL_CASH_CONCEPTS",
    "TOTAL_DEBT_CONCEPTS",
    "TOTAL_EQUITY_CONCEPTS",
    "CURRENT_ASSETS_CONCEPTS",
    "CURRENT_LIABILITIES_CONCEPTS",
    "ACCOUNTS_RECEIVABLE_CONCEPTS",
    "INVENTORY_CONCEPTS",
    "PROPERTY_PLANT_EQUIPMENT_CONCEPTS",
    "GOODWILL_CONCEPTS",
    "INTANGIBLE_ASSETS_CONCEPTS",
    "LONG_TERM_INVESTMENTS_CONCEPTS",
    "RETAINED_EARNINGS_CONCEPTS",
    "BalanceSheet",
]
