from __future__ import annotations

import logging

import polars as pl

from ..data.db import init_tables, STATEMENT_COLUMNS, STATEMENT_PK_COLUMNS

logger = logging.getLogger(__name__)
from ..utils.metrics import get_metric, fill_q4
from ..periphery.candles import Candles
from ..periphery.statement_loader import batch_get_statements, get_statements

STATEMENT_NAME = "income_statement"

# us-gaap XBRL concepts that appear on income statements, in P&L order.
# Companies use different tags for the same line item, so we pull all common
# variants and let the caller filter/rename as needed.
IS_CONCEPTS: list[str] = [
    # Revenue
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    # Cost of revenue
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
    # Gross profit
    "GrossProfit",
    # Operating expenses
    "ResearchAndDevelopmentExpense",
    "ResearchAndDevelopmentExpenseNet",
    "SellingGeneralAndAdministrativeExpense",
    "SellingAndMarketingExpense",
    "GeneralAndAdministrativeExpense",
    "OperatingExpenses",
    # Operating income
    "OperatingIncomeLoss",
    # Below-the-line
    "InterestExpense",
    "InterestIncomeExpenseNet",
    "InterestIncomeExpenseNonoperatingNet",
    "NonoperatingIncomeExpense",
    "OtherNonoperatingIncomeExpense",
    "ForeignCurrencyTransactionGainLossBeforeTax",
    # Pre-tax income
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    # Tax
    "IncomeTaxExpenseBenefit",
    # Net income
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ComprehensiveIncomeNetOfTax",
    # EPS
    "EarningsPerShareBasic",
    "EarningsPerShareDiluted",
    # Share count
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
]
REVENUE_CONCEPTS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
]

COST_OF_REVENUE_CONCEPTS = [
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
]

GROSS_PROFIT_CONCEPTS = [
    "GrossProfit",
]

OPERATING_INCOME_CONCEPTS = [
    "OperatingIncomeLoss",
]

NET_INCOME_CONCEPTS = [
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "ComprehensiveIncomeNetOfTax",
]

RD_EXPENSE_CONCEPTS = [
    "ResearchAndDevelopmentExpense",
    "ResearchAndDevelopmentExpenseNet",
]

SGA_EXPENSE_CONCEPTS = [
    "SellingGeneralAndAdministrativeExpense",
    "SellingAndMarketingExpense",
    "GeneralAndAdministrativeExpense",
]

INTEREST_EXPENSE_CONCEPTS = [
    "InterestExpense",
    "InterestIncomeExpenseNet",
    "InterestIncomeExpenseNonoperatingNet",
]

INCOME_TAX_CONCEPTS = [
    "IncomeTaxExpenseBenefit",
]

EPS_DILUTED_CONCEPTS = [
    "EarningsPerShareDiluted",
]

EPS_BASIC_CONCEPTS = [
    "EarningsPerShareBasic",
]

SHARES_DILUTED_CONCEPTS = [
    "WeightedAverageNumberOfDilutedSharesOutstanding",
]

SHARES_BASIC_CONCEPTS = [
    "WeightedAverageNumberOfSharesOutstandingBasic",
]

PRETAX_INCOME_CONCEPTS = [
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
]


def get_income_statement(
    ticker: str,
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    force_refresh: bool = False,
):
    df = get_statements(
        tickers=ticker,
        statement_name=STATEMENT_NAME,
        statement_columns=STATEMENT_COLUMNS,
        pk_cols=STATEMENT_PK_COLUMNS,
        concepts=IS_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=pivot,
        force_refresh=force_refresh,
    )
    return df


def batch_get_income_statements(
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
        concepts=IS_CONCEPTS,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=pivot,
        max_workers=max_workers,
        force_refresh=force_refresh,
    )


########################################### Income Statement ###########################################


class IncomeStatement:
    def __init__(
        self,
        ticker: str,
        quarterly: bool = False,
        accession_numbers: list = None,
        conn=None,
        force_refresh: bool = False,
    ):
        self.ticker = ticker.upper()
        if conn is None:
            self.conn = init_tables()
        else:
            self.conn = conn

        logger.info("%s: loading income statement (quarterly=%s)", self.ticker, quarterly)
        self.data = get_income_statement(
            ticker=self.ticker,
            quarterly=quarterly,
            accession_numbers=accession_numbers or [],
            conn=self.conn,
            force_refresh=force_refresh,
        )
        logger.debug("%s: income statement loaded — %d row(s)", self.ticker, len(self.data))
        if quarterly:
            logger.debug("%s: fetching annual data for Q4 synthesis", self.ticker)
            annual_data = get_income_statement(
                ticker=self.ticker,
                quarterly=False,
                accession_numbers=[],
                conn=self.conn,
                force_refresh=force_refresh,
            )
            self.data = fill_q4(self.data, annual_data)
            logger.debug("%s: after fill_q4 — %d row(s)", self.ticker, len(self.data))
        self.candles = Candles(conn=conn)
        self._revenue = None
        self._cost_of_revenue = None
        self._gross_profit = None
        self._operating_income = None
        self._net_income = None
        self._pretax_income = None
        self._rd_expense = None
        self._sga_expense = None
        self._interest_expense = None
        self._income_tax = None
        self._eps_diluted = None
        self._eps_basic = None
        self._shares_diluted = None
        self._shares_basic = None

    @property
    def revenue(self) -> pl.DataFrame:
        if self._revenue is None:
            self._revenue = get_metric(self.data, REVENUE_CONCEPTS)
        return self._revenue

    @property
    def cost_of_revenue(self) -> pl.DataFrame:
        if self._cost_of_revenue is None:
            self._cost_of_revenue = get_metric(self.data, COST_OF_REVENUE_CONCEPTS)
        return self._cost_of_revenue

    @property
    def gross_profit(self) -> pl.DataFrame:
        if self._gross_profit is None:
            self._gross_profit = get_metric(self.data, GROSS_PROFIT_CONCEPTS)
        return self._gross_profit

    @property
    def operating_income(self) -> pl.DataFrame:
        if self._operating_income is None:
            self._operating_income = get_metric(self.data, OPERATING_INCOME_CONCEPTS)
        return self._operating_income

    @property
    def net_income(self) -> pl.DataFrame:
        if self._net_income is None:
            self._net_income = get_metric(self.data, NET_INCOME_CONCEPTS)
        return self._net_income

    @property
    def pretax_income(self) -> pl.DataFrame:
        if self._pretax_income is None:
            self._pretax_income = get_metric(self.data, PRETAX_INCOME_CONCEPTS)
        return self._pretax_income

    @property
    def rd_expense(self) -> pl.DataFrame:
        if self._rd_expense is None:
            self._rd_expense = get_metric(self.data, RD_EXPENSE_CONCEPTS)
        return self._rd_expense

    @property
    def sga_expense(self) -> pl.DataFrame:
        if self._sga_expense is None:
            self._sga_expense = get_metric(self.data, SGA_EXPENSE_CONCEPTS)
        return self._sga_expense

    @property
    def interest_expense(self) -> pl.DataFrame:
        if self._interest_expense is None:
            self._interest_expense = get_metric(self.data, INTEREST_EXPENSE_CONCEPTS)
        return self._interest_expense

    @property
    def income_tax(self) -> pl.DataFrame:
        if self._income_tax is None:
            self._income_tax = get_metric(self.data, INCOME_TAX_CONCEPTS)
        return self._income_tax

    @property
    def eps(self) -> pl.DataFrame:
        if self._eps_diluted is None:
            self._eps_diluted = get_metric(self.data, EPS_DILUTED_CONCEPTS)
        return self._eps_diluted

    @property
    def eps_basic(self) -> pl.DataFrame:
        if self._eps_basic is None:
            self._eps_basic = get_metric(self.data, EPS_BASIC_CONCEPTS)
        return self._eps_basic

    @property
    def shares_diluted(self) -> pl.DataFrame:
        if self._shares_diluted is None:
            self._shares_diluted = get_metric(self.data, SHARES_DILUTED_CONCEPTS)
        return self._shares_diluted

    @property
    def shares_basic(self) -> pl.DataFrame:
        if self._shares_basic is None:
            self._shares_basic = get_metric(self.data, SHARES_BASIC_CONCEPTS)
        return self._shares_basic


__all__ = ["batch_get_income_statements", "get_income_statement", "IS_CONCEPTS"]
