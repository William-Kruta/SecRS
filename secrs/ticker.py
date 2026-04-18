from .data.db import init_tables
from .modules.income_statement import IncomeStatement, batch_get_income_statements
from .modules.balance_sheet import BalanceSheet, batch_get_balance_sheets
from .modules.cash_flow import CashFlow, batch_get_cash_flows
from .modules.info import get_info
from .modules.ratios import _calculate_ratio_table
from .modules.margins import _calculate_margin_table
from .modules.leverage import _calculate_leverage_table
from .modules.liquidity import _calculate_liquidity_table
from .modules.valuation import _calculate_valuation_table
from .periphery.spreadsheet import SpreadSheet
from .periphery.revenues import get_revenue_by_region, get_revenue_by_segment
from .utils.formatting import (
    _align_annual_pivot_columns_by_year,
    _align_quarterly_pivot_columns_by_quarter,
)


class Ticker:
    def __init__(
        self,
        ticker: str,
        quarterly: bool = False,
        conn=None,
        force_refresh: bool = False,
    ):
        self.ticker = ticker.upper()
        self.quarterly = quarterly
        self.conn = init_tables() if conn is None else conn
        self._stmt_kwargs = {
            "ticker": self.ticker,
            "quarterly": self.quarterly,
            "accession_numbers": None,
            "conn": self.conn,
            "force_refresh": force_refresh,
        }
        self._income_statement = None
        self._balance_sheet = None
        self._cash_flow = None
        self._info = None
        self._margins = None
        self._ratios = None

    @property
    def income_statement(self):
        if self._income_statement is None:
            self._income_statement = IncomeStatement(**self._stmt_kwargs)
        return self._income_statement

    @property
    def balance_sheet(self):
        if self._balance_sheet is None:
            self._balance_sheet = BalanceSheet(**self._stmt_kwargs)
        return self._balance_sheet

    @property
    def cash_flow(self):
        if self._cash_flow is None:
            self._cash_flow = CashFlow(**self._stmt_kwargs)
        return self._cash_flow

    @property
    def info(self):
        if self._info is None:
            self._info = get_info(self.ticker, conn=self.conn)
        return self._info

    @property
    def margins(self):
        if self._margins is None:
            self._margins = _calculate_margin_table(
                self.ticker,
                quarterly=self.quarterly,
                accession_numbers=None,
                conn=self.conn,
                income_statement=self.income_statement,
                balance_sheet=self.balance_sheet,
                cash_flow=self.cash_flow,
            )
        return self._margins

    @property
    def ratios(self):
        if self._ratios is None:
            self._ratios = _calculate_ratio_table(
                self.ticker,
                quarterly=self.quarterly,
                accession_numbers=None,
                conn=self.conn,
                income_statement=self.income_statement,
                balance_sheet=self.balance_sheet,
                cash_flow=self.cash_flow,
            )
        return self._ratios

    def segments(self, start_date: str = None, end_date: str = None):
        return get_revenue_by_segment(
            self.ticker,
            quarterly=self.quarterly,
            start_date=start_date,
            end_date=end_date,
            conn=self.conn,
        )

    def export_to_spreadsheet(self, path: str):
        common_kwargs = {
            "ticker": self.ticker,
            "quarterly": self.quarterly,
            "accession_numbers": None,
            "conn": self.conn,
            "income_statement": self.income_statement,
            "balance_sheet": self.balance_sheet,
            "cash_flow": self.cash_flow,
        }
        spreadsheet = SpreadSheet(
            ticker=self.ticker,
            quarterly=self.quarterly,
            info=self.info,
            income_statement=self.income_statement.data,
            balance_sheet=self.balance_sheet.data,
            cash_flow=self.cash_flow.data,
            margins=self.margins,
            ratios=self.ratios,
            leverage=_calculate_leverage_table(**common_kwargs),
            liquidity=_calculate_liquidity_table(
                ticker=self.ticker,
                quarterly=self.quarterly,
                accession_numbers=None,
                conn=self.conn,
                income_statement=self.income_statement,
                balance_sheet=self.balance_sheet,
            ),
            valuation=_calculate_valuation_table(**common_kwargs),
        )
        return spreadsheet.export(path)


class Tickers:
    def __init__(self, conn=None):

        if conn is None:
            self.conn = init_tables()
        else:
            self.conn = conn

    def get_info(self, tickers: list):
        if isinstance(tickers, str):
            tickers = [tickers]
        info = get_info(tickers=tickers, conn=self.conn)
        return info

    def get_income_statements(
        self,
        tickers: list[str],
        quarterly: bool = False,
        accession_numbers=None,
        pivot: bool = True,
    ):
        df = batch_get_income_statements(
            tickers,
            quarterly=quarterly,
            accession_numbers=accession_numbers,
            conn=self.conn,
            pivot=pivot,
        )
        if pivot and not quarterly:
            df = _align_annual_pivot_columns_by_year(df)
        if pivot and quarterly:
            df = _align_quarterly_pivot_columns_by_quarter(df)
        return df

    def get_balance_sheets(
        self,
        tickers: list[str],
        quarterly: bool = False,
        accession_numbers=None,
        pivot: bool = True,
    ):
        df = batch_get_balance_sheets(
            tickers,
            quarterly=quarterly,
            accession_numbers=accession_numbers,
            conn=self.conn,
            pivot=pivot,
        )
        if pivot and not quarterly:
            df = _align_annual_pivot_columns_by_year(df)
        if pivot and quarterly:
            df = _align_quarterly_pivot_columns_by_quarter(df)
        return df

    def get_cash_flows(
        self,
        tickers: list[str],
        quarterly: bool = False,
        accession_numbers=None,
        pivot: bool = True,
    ):
        df = batch_get_cash_flows(
            tickers,
            quarterly=quarterly,
            accession_numbers=accession_numbers,
            conn=self.conn,
            pivot=pivot,
        )
        if pivot and not quarterly:
            df = _align_annual_pivot_columns_by_year(df)
        if pivot and quarterly:
            df = _align_quarterly_pivot_columns_by_quarter(df)
        return df
