"""
Discounted Cash Flow (DCF) valuation.

Usage
-----
    from secrs.dcf import dcf

    # Manual assumptions
    result = dcf("AAPL", discount_rate=0.10, terminal_growth_rate=0.03)

    # Let the library derive assumptions from fundamentals
    result = dcf("AAPL", auto=True)

    print(result.intrinsic_value_per_share)
    print(result.projections)
    print(result.assumptions)   # full audit trail including auto-derived values
    print(result.warnings)

Model
-----
1. Pull historical annual FCF from SEC EDGAR (via cached SQLite).
2. Estimate a base FCF and a forward growth rate from history (CAGR of
   positive-FCF years, capped at ``max_growth_rate``).
3. Project FCF over ``forecast_years``.  Growth tapers linearly from the
   Stage-1 rate down to ``terminal_growth_rate`` in the final year.
4. Terminal value (Gordon Growth Model):
       TV = FCF_final * (1 + terminal_growth_rate)
            / (discount_rate - terminal_growth_rate)
5. Discount all cash flows to present at ``discount_rate``.
6. Enterprise Value = sum of discounted FCFs + PV of terminal value.
7. Equity Value = EV + net_cash  (net_cash = cash − debt; negative = net debt).
8. Intrinsic value per share = Equity Value / diluted shares outstanding.

Auto mode (``auto=True``)
-------------------------
Derives three assumptions from available fundamental data:

discount_rate (WACC)
  • Cost of equity  = EPS / current_price  (earnings yield — CAPM proxy)
  • Cost of debt    = |interest_expense| / total_debt × (1 − effective_tax_rate)
  • Weights         = market_cap and total_debt from balance sheet / candles
  • WACC            = Wₑ × Kₑ + W_d × K_d, clamped to [6 %, 20 %]

terminal_growth_rate
  • Long-run revenue CAGR × 0.30, clamped to [2 %, 4 %]

max_growth_rate
  • min(historical_fcf_cagr, revenue_cagr × 1.5)

Any parameter passed explicitly always overrides auto-derived values.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import polars as pl

from .data.db import init_tables
from .modules.balance_sheet import BalanceSheet
from .modules.cash_flow import CashFlow
from .modules.income_statement import IncomeStatement
from .modules.ratios import _select_flow_periods
from .modules.valuation import _total_cash, _total_debt
from .periphery.candles import Candles

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults used when auto=False and the caller does not supply a value.
# ---------------------------------------------------------------------------
_DEFAULT_DISCOUNT_RATE = 0.10
_DEFAULT_TERMINAL_GROWTH_RATE = 0.03
_DEFAULT_MAX_GROWTH_RATE = 0.30


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class DCFResult:
    """Output of a DCF valuation.

    All currency values are in the same units as the underlying XBRL data
    (typically USD, unscaled — billions for large-caps).

    Attributes
    ----------
    ticker : str
    intrinsic_value_per_share : float | None
        Equity value divided by diluted shares.  None when FCF is negative
        or essential inputs are missing.
    enterprise_value : float | None
        Sum of discounted projected FCFs plus PV of terminal value.
    equity_value : float | None
        enterprise_value + net_cash (i.e. after subtracting net debt).
    net_cash : float | None
        Cash & equivalents minus total debt.  Negative means net debt.
    shares : float | None
        Diluted shares outstanding used in the per-share calculation.
    base_fcf : float | None
        Most recent annual FCF used as the starting point for projections.
    inferred_growth_rate : float | None
        Historical FCF CAGR (before any override or cap).
    projections : pl.DataFrame
        Columns: year, growth_rate, fcf, pv_fcf, cumulative_pv.
    assumptions : dict
        All model inputs for auditability, including auto-derived values and
        their data sources.
    warnings : list[str]
        Non-fatal issues encountered during valuation.
    """

    ticker: str
    intrinsic_value_per_share: float | None
    enterprise_value: float | None
    equity_value: float | None
    net_cash: float | None
    shares: float | None
    base_fcf: float | None
    inferred_growth_rate: float | None
    projections: pl.DataFrame
    assumptions: dict
    warnings: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        iv = (
            f"${self.intrinsic_value_per_share:.2f}"
            if self.intrinsic_value_per_share is not None
            else "N/A"
        )
        ev = (
            f"${self.enterprise_value:,.0f}"
            if self.enterprise_value is not None
            else "N/A"
        )
        return (
            f"DCFResult(ticker={self.ticker!r}, "
            f"intrinsic_value_per_share={iv}, "
            f"enterprise_value={ev})"
        )


# ---------------------------------------------------------------------------
# Series helpers
# ---------------------------------------------------------------------------

def _extract_annual_series(df: pl.DataFrame) -> list[tuple[str, float]]:
    """Return [(period_end, value), ...] sorted ascending, one row per year."""
    if df.is_empty():
        return []

    selected = _select_flow_periods(df)
    rows = (
        selected.filter(pl.col("value").is_not_null())
        .sort("period_end")
        .select(["period_end", "value"])
        .iter_rows()
    )
    return [(str(pe)[:10], float(v)) for pe, v in rows]


def _latest_scalar(df: pl.DataFrame, col: str = "value") -> float | None:
    """Return the most recent non-null value in ``col``."""
    if df.is_empty() or col not in df.columns:
        return None
    latest = df.sort("period_end").filter(pl.col(col).is_not_null()).tail(1)
    if latest.is_empty():
        return None
    val = latest[col][0]
    return float(val) if val is not None else None


# ---------------------------------------------------------------------------
# Growth rate helpers
# ---------------------------------------------------------------------------

def _cagr(start: float, end: float, periods: int) -> float | None:
    if periods <= 0 or start <= 0 or end <= 0:
        return None
    return (end / start) ** (1.0 / periods) - 1.0


def _series_cagr(series: list[tuple[str, float]]) -> float | None:
    """CAGR from oldest to most recent positive-FCF bookends."""
    positive = [(i, v) for i, (_, v) in enumerate(series) if v > 0]
    if len(positive) < 2:
        return None
    first_idx, first_val = positive[0]
    last_idx, last_val = positive[-1]
    return _cagr(first_val, last_val, last_idx - first_idx)


def _median_yoy_growth(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    rates = [
        (current - prior) / prior
        for prior, current in zip(values, values[1:])
        if prior > 0
    ]
    if not rates:
        return None
    rates.sort()
    mid = len(rates) // 2
    return rates[mid] if len(rates) % 2 else (rates[mid - 1] + rates[mid]) / 2.0


def _infer_growth_rate(fcf_series: list[tuple[str, float]]) -> float | None:
    """Estimate forward FCF growth rate from history (CAGR preferred)."""
    if len(fcf_series) < 2:
        return None
    cagr = _series_cagr(fcf_series)
    if cagr is not None:
        return cagr
    return _median_yoy_growth([v for _, v in fcf_series])


def _taper_growth(
    stage1_rate: float,
    terminal_rate: float,
    forecast_years: int,
) -> list[float]:
    """Per-year growth rates tapering linearly from stage1 to terminal."""
    if forecast_years == 1:
        return [terminal_rate]
    return [
        stage1_rate + (year - 1) / (forecast_years - 1) * (terminal_rate - stage1_rate)
        for year in range(1, forecast_years + 1)
    ]


# ---------------------------------------------------------------------------
# Auto-parameter derivation
# ---------------------------------------------------------------------------

def _auto_discount_rate(
    ticker: str,
    income_statement: IncomeStatement,
    balance_sheet: BalanceSheet,
    shares: float | None,
    conn,
) -> tuple[float, dict, list[str]]:
    """Derive WACC from fundamentals.

    Returns (wacc, detail_dict, warnings).
    """
    warnings: list[str] = []
    detail: dict = {}

    candles = Candles(conn=conn)
    price_map = candles.get_last_price([ticker])
    current_price = price_map.get(ticker.upper())
    detail["current_price"] = current_price

    # ── Risk-free rate (10-yr Treasury via ^TNX) ──────────────────────────────
    try:
        risk_free_rate = candles.get_risk_free_rate()
    except Exception:
        risk_free_rate = 0.045  # fallback if Treasury data unavailable
        warnings.append("Risk-free rate unavailable; defaulting to 4.5%.")
    detail["risk_free_rate"] = risk_free_rate

    # Minimum required return = risk-free rate + 4% equity risk premium.
    # This prevents earnings yield from producing an unrealistically low cost
    # of equity for high-P/E growth stocks (e.g. META at 25x PE → 4% yield,
    # which collapses the terminal value denominator).
    min_cost_of_equity = risk_free_rate + 0.04
    detail["min_cost_of_equity"] = min_cost_of_equity

    # ── Cost of equity (earnings yield floored at risk-free + ERP) ───────────
    eps_series = _extract_annual_series(income_statement.eps)
    current_eps = eps_series[-1][1] if eps_series else None
    detail["eps"] = current_eps

    if current_eps and current_eps > 0 and current_price and current_price > 0:
        earnings_yield = current_eps / current_price
        cost_of_equity = max(earnings_yield, min_cost_of_equity)
        detail["earnings_yield"] = earnings_yield
        detail["cost_of_equity_method"] = (
            "earnings_yield"
            if earnings_yield >= min_cost_of_equity
            else "floored_at_rfr_plus_erp"
        )
    else:
        cost_of_equity = max(_DEFAULT_DISCOUNT_RATE, min_cost_of_equity)
        detail["cost_of_equity_method"] = "default_fallback"
        warnings.append(
            "Cost of equity: EPS or price unavailable / non-positive; "
            f"defaulting to {cost_of_equity:.1%}."
        )
    detail["cost_of_equity"] = cost_of_equity

    # ── Effective tax rate ────────────────────────────────────────────────────
    pretax_series = _extract_annual_series(income_statement.pretax_income)
    tax_series = _extract_annual_series(income_statement.income_tax)
    tax_rate = 0.21  # US statutory default
    if pretax_series and tax_series:
        pretax = pretax_series[-1][1]
        tax = tax_series[-1][1]
        if pretax > 0 and tax >= 0:
            tax_rate = min(tax / pretax, 0.50)  # cap at 50%
            detail["tax_rate_method"] = "computed"
        else:
            detail["tax_rate_method"] = "statutory_fallback"
    else:
        detail["tax_rate_method"] = "statutory_fallback"
    detail["tax_rate"] = tax_rate

    # ── Cost of debt ──────────────────────────────────────────────────────────
    interest_series = _extract_annual_series(income_statement.interest_expense)
    debt_df = _total_debt(balance_sheet)
    debt_val = _latest_scalar(
        debt_df.rename({"debt": "value"}) if "debt" in debt_df.columns else debt_df
    )
    detail["total_debt"] = debt_val

    after_tax_cost_of_debt = 0.05 * (1 - tax_rate)  # default pre-tax 5%
    if interest_series and debt_val and debt_val > 0:
        pretax_cost_of_debt = abs(interest_series[-1][1]) / debt_val
        # Sanity-clamp: interest expense shouldn't exceed 30% of debt
        pretax_cost_of_debt = min(pretax_cost_of_debt, 0.30)
        after_tax_cost_of_debt = pretax_cost_of_debt * (1 - tax_rate)
        detail["cost_of_debt_pretax"] = pretax_cost_of_debt
        detail["cost_of_debt_method"] = "computed"
    else:
        detail["cost_of_debt_method"] = "default_fallback"
        warnings.append(
            "Cost of debt: interest expense or total debt unavailable; "
            "assuming 5% pre-tax cost of debt."
        )
    detail["cost_of_debt_after_tax"] = after_tax_cost_of_debt

    # ── Capital structure weights ─────────────────────────────────────────────
    market_cap = (current_price * shares) if (current_price and shares) else None
    detail["market_cap"] = market_cap

    if market_cap and debt_val and debt_val > 0:
        total_capital = market_cap + debt_val
        equity_weight = market_cap / total_capital
        debt_weight = debt_val / total_capital
        detail["capital_structure_method"] = "computed"
    elif market_cap:
        equity_weight, debt_weight = 1.0, 0.0
        detail["capital_structure_method"] = "equity_only"
    else:
        equity_weight, debt_weight = 0.7, 0.3
        detail["capital_structure_method"] = "default_70_30"
        warnings.append(
            "Capital structure: market cap unavailable; assuming 70% equity / 30% debt."
        )
    detail["equity_weight"] = equity_weight
    detail["debt_weight"] = debt_weight

    # ── WACC ──────────────────────────────────────────────────────────────────
    wacc = equity_weight * cost_of_equity + debt_weight * after_tax_cost_of_debt
    wacc = max(0.06, min(0.20, wacc))  # clamp to [6%, 20%]
    detail["wacc_pre_clamp"] = equity_weight * cost_of_equity + debt_weight * after_tax_cost_of_debt
    detail["wacc"] = wacc

    return wacc, detail, warnings


def _auto_terminal_growth_rate(
    revenue_series: list[tuple[str, float]],
) -> tuple[float, dict]:
    """Derive terminal growth rate from long-run revenue CAGR.

    Uses 30% of the full-history revenue CAGR, clamped to [2%, 4%].
    """
    detail: dict = {}
    rev_cagr = _series_cagr(revenue_series)
    detail["revenue_cagr"] = rev_cagr

    if rev_cagr is not None and rev_cagr > 0:
        tgr = max(0.02, min(rev_cagr * 0.30, 0.04))
        detail["terminal_growth_rate_method"] = "revenue_cagr_x_0.30"
    else:
        tgr = _DEFAULT_TERMINAL_GROWTH_RATE
        detail["terminal_growth_rate_method"] = "default_fallback"

    detail["terminal_growth_rate"] = tgr
    return tgr, detail


def _auto_max_growth_rate(
    fcf_series: list[tuple[str, float]],
    revenue_series: list[tuple[str, float]],
) -> tuple[float, dict]:
    """Derive max growth rate cap: min(fcf_cagr, revenue_cagr × 1.5)."""
    detail: dict = {}

    fcf_cagr = _series_cagr(fcf_series)
    rev_cagr = _series_cagr(revenue_series)
    detail["fcf_cagr"] = fcf_cagr
    detail["revenue_cagr"] = rev_cagr

    candidates: list[float] = []
    if fcf_cagr is not None:
        candidates.append(fcf_cagr)
    if rev_cagr is not None:
        candidates.append(rev_cagr * 1.5)

    if candidates:
        mgr = min(candidates)
        # Keep it positive and reasonable; a negative CAGR cap would collapse stage1 growth
        mgr = max(mgr, _DEFAULT_TERMINAL_GROWTH_RATE)
        detail["max_growth_rate_method"] = "min(fcf_cagr, revenue_cagr × 1.5)"
    else:
        mgr = _DEFAULT_MAX_GROWTH_RATE
        detail["max_growth_rate_method"] = "default_fallback"

    detail["max_growth_rate"] = mgr
    return mgr, detail


# ---------------------------------------------------------------------------
# Main DCF function
# ---------------------------------------------------------------------------

def dcf(
    ticker: str,
    discount_rate: float | None = None,
    terminal_growth_rate: float | None = None,
    forecast_years: int = 5,
    growth_rate: float | None = None,
    max_growth_rate: float | None = None,
    auto: bool = False,
    conn=None,
) -> DCFResult:
    """Compute a DCF valuation for ``ticker``.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    discount_rate : float | None
        WACC / required rate of return.  Defaults to 10% when ``auto=False``,
        or is derived from fundamentals when ``auto=True``.
    terminal_growth_rate : float | None
        Perpetuity growth rate for the Gordon Growth Model terminal value.
        Must be strictly less than ``discount_rate``.  Defaults to 3% when
        ``auto=False``, or derived from revenue CAGR when ``auto=True``.
    forecast_years : int
        Number of years to explicitly project FCF. Default 5.
    growth_rate : float | None
        Override the inferred FCF growth rate for Stage-1 projections.
        When None, the rate is estimated from historical FCF CAGR (capped by
        ``max_growth_rate``).
    max_growth_rate : float | None
        Hard cap on the inferred Stage-1 growth rate.  Defaults to 30% when
        ``auto=False``, or ``min(fcf_cagr, revenue_cagr × 1.5)`` when
        ``auto=True``.  Ignored when ``growth_rate`` is supplied explicitly.
    auto : bool
        When True, derive ``discount_rate``, ``terminal_growth_rate``, and
        ``max_growth_rate`` from fundamental data in the package.  Any of
        those three parameters passed explicitly will still override the
        auto-derived value.
    conn :
        Optional existing SQLite connection (single-thread use only).

    Returns
    -------
    DCFResult
    """
    ticker = ticker.upper()
    logger.info("Running DCF for %s (auto=%s)", ticker, auto)

    if conn is None:
        conn = init_tables()

    warnings: list[str] = []
    assumptions: dict = {"auto": auto}

    # ── Load statements ───────────────────────────────────────────────────────
    stmt_kwargs = dict(ticker=ticker, quarterly=False, accession_numbers=None, conn=conn)
    income_statement = IncomeStatement(**stmt_kwargs)
    balance_sheet = BalanceSheet(**stmt_kwargs)
    cash_flow = CashFlow(**stmt_kwargs)

    # ── Historical FCF series (needed early for auto max_growth_rate) ─────────
    fcf_series = _extract_annual_series(cash_flow.free_cash_flow)
    revenue_series = _extract_annual_series(income_statement.revenue)
    logger.debug("%s: %d FCF years, %d revenue years", ticker, len(fcf_series), len(revenue_series))

    # ── Shares (needed early for auto WACC market cap) ────────────────────────
    shares_series = _extract_annual_series(income_statement.shares_diluted)
    shares: float | None = shares_series[-1][1] if shares_series else None
    if shares is None:
        warnings.append("Shares outstanding unavailable; per-share value cannot be computed.")
    elif shares <= 0:
        warnings.append(f"Shares outstanding is non-positive ({shares}); skipping per-share.")
        shares = None

    # ── Resolve parameters (auto → fallback → hardcoded default) ─────────────
    auto_detail: dict = {}

    if auto:
        # --- discount_rate ---
        if discount_rate is None:
            _dr, _dr_detail, _dr_warns = _auto_discount_rate(
                ticker, income_statement, balance_sheet, shares, conn
            )
            discount_rate = _dr
            auto_detail["wacc_derivation"] = _dr_detail
            warnings.extend(_dr_warns)
        else:
            auto_detail["wacc_derivation"] = {"note": "overridden by caller"}

        # --- terminal_growth_rate ---
        if terminal_growth_rate is None:
            _tgr, _tgr_detail = _auto_terminal_growth_rate(revenue_series)
            terminal_growth_rate = _tgr
            auto_detail["terminal_growth_rate_derivation"] = _tgr_detail
        else:
            auto_detail["terminal_growth_rate_derivation"] = {"note": "overridden by caller"}

        # --- max_growth_rate ---
        if max_growth_rate is None:
            _mgr, _mgr_detail = _auto_max_growth_rate(fcf_series, revenue_series)
            max_growth_rate = _mgr
            auto_detail["max_growth_rate_derivation"] = _mgr_detail
        else:
            auto_detail["max_growth_rate_derivation"] = {"note": "overridden by caller"}
    else:
        discount_rate = discount_rate if discount_rate is not None else _DEFAULT_DISCOUNT_RATE
        terminal_growth_rate = (
            terminal_growth_rate
            if terminal_growth_rate is not None
            else _DEFAULT_TERMINAL_GROWTH_RATE
        )
        max_growth_rate = (
            max_growth_rate if max_growth_rate is not None else _DEFAULT_MAX_GROWTH_RATE
        )

    assumptions.update(
        {
            "discount_rate": discount_rate,
            "terminal_growth_rate": terminal_growth_rate,
            "max_growth_rate": max_growth_rate,
            "forecast_years": forecast_years,
            "growth_rate_override": growth_rate,
        }
    )
    if auto_detail:
        assumptions["auto_derivation"] = auto_detail

    if discount_rate <= terminal_growth_rate:
        warnings.append(
            f"discount_rate ({discount_rate:.1%}) must exceed "
            f"terminal_growth_rate ({terminal_growth_rate:.1%}); "
            "terminal value will be negative or undefined."
        )

    # ── Guard: no FCF data ────────────────────────────────────────────────────
    if not fcf_series:
        warnings.append("No FCF data available; cannot compute DCF.")
        return DCFResult(
            ticker=ticker,
            intrinsic_value_per_share=None,
            enterprise_value=None,
            equity_value=None,
            net_cash=None,
            shares=shares,
            base_fcf=None,
            inferred_growth_rate=None,
            projections=pl.DataFrame(),
            assumptions=assumptions,
            warnings=warnings,
        )

    base_fcf = fcf_series[-1][1]
    if base_fcf <= 0:
        warnings.append(
            f"Most recent FCF is negative (${base_fcf:,.0f}); "
            "standard DCF is not meaningful for negative-FCF companies."
        )

    # ── Stage-1 growth rate ───────────────────────────────────────────────────
    inferred = _infer_growth_rate(fcf_series)

    if growth_rate is not None:
        stage1_growth = growth_rate
    elif inferred is not None:
        stage1_growth = min(inferred, max_growth_rate)
        if inferred > max_growth_rate:
            warnings.append(
                f"Inferred FCF CAGR ({inferred:.1%}) exceeds cap "
                f"({max_growth_rate:.1%}); using cap."
            )
    else:
        stage1_growth = terminal_growth_rate
        warnings.append(
            "Could not infer growth rate from history; "
            f"defaulting to terminal_growth_rate ({terminal_growth_rate:.1%})."
        )

    assumptions["stage1_growth_rate"] = stage1_growth
    assumptions["inferred_fcf_cagr"] = inferred
    assumptions["base_fcf"] = base_fcf
    assumptions["base_fcf_year"] = fcf_series[-1][0]
    assumptions["fcf_years_available"] = len(fcf_series)

    # ── Net cash / debt ───────────────────────────────────────────────────────
    cash_df = _total_cash(balance_sheet)
    debt_df = _total_debt(balance_sheet)
    cash_val = _latest_scalar(
        cash_df.rename({"cash": "value"}) if "cash" in cash_df.columns else cash_df
    )
    debt_val = _latest_scalar(
        debt_df.rename({"debt": "value"}) if "debt" in debt_df.columns else debt_df
    )

    net_cash: float | None = None
    if cash_val is not None:
        net_cash = cash_val - (debt_val or 0.0)
    elif debt_val is not None:
        net_cash = -debt_val

    if net_cash is None:
        warnings.append("Could not determine net cash/debt; equity value will equal EV.")

    # ── DCF projection ────────────────────────────────────────────────────────
    year_rates = _taper_growth(stage1_growth, terminal_growth_rate, forecast_years)

    projection_rows: list[dict] = []
    fcf = base_fcf
    pv_sum = 0.0

    for year, rate in enumerate(year_rates, start=1):
        fcf = fcf * (1.0 + rate)
        pv = fcf / (1.0 + discount_rate) ** year
        pv_sum += pv
        projection_rows.append(
            {
                "year": year,
                "growth_rate": round(rate, 6),
                "fcf": fcf,
                "pv_fcf": pv,
                "cumulative_pv": pv_sum,
            }
        )

    projections = pl.DataFrame(projection_rows)

    # ── Terminal value ────────────────────────────────────────────────────────
    terminal_fcf = fcf * (1.0 + terminal_growth_rate)
    if discount_rate > terminal_growth_rate:
        tv = terminal_fcf / (discount_rate - terminal_growth_rate)
    else:
        tv = float("inf")
        warnings.append("discount_rate <= terminal_growth_rate; terminal value is undefined.")

    pv_tv = tv / (1.0 + discount_rate) ** forecast_years if math.isfinite(tv) else None

    enterprise_value: float | None = pv_sum + pv_tv if pv_tv is not None else None
    equity_value: float | None = (
        enterprise_value + (net_cash or 0.0) if enterprise_value is not None else None
    )

    intrinsic_value_per_share: float | None = None
    if equity_value is not None and shares and shares > 0:
        intrinsic_value_per_share = equity_value / shares

    if base_fcf <= 0:
        intrinsic_value_per_share = None

    logger.info(
        "%s DCF complete — intrinsic: %s, EV: %s, discount_rate: %.1f%%, tgr: %.1f%%",
        ticker,
        f"${intrinsic_value_per_share:.2f}" if intrinsic_value_per_share else "N/A",
        f"${enterprise_value:,.0f}" if enterprise_value else "N/A",
        discount_rate * 100,
        terminal_growth_rate * 100,
    )

    return DCFResult(
        ticker=ticker,
        intrinsic_value_per_share=intrinsic_value_per_share,
        enterprise_value=enterprise_value,
        equity_value=equity_value,
        net_cash=net_cash,
        shares=shares,
        base_fcf=base_fcf,
        inferred_growth_rate=inferred,
        projections=projections,
        assumptions=assumptions,
        warnings=warnings,
    )


def batch_dcf(
    tickers: list[str] | str,
    auto: bool = False,
    discount_rate: float | None = None,
    terminal_growth_rate: float | None = None,
    forecast_years: int = 5,
    growth_rate: float | None = None,
    max_growth_rate: float | None = None,
    max_workers: int = 4,
    conn=None,
) -> pl.DataFrame:
    """Run DCF for multiple tickers and compare intrinsic value against current price.

    Each ticker gets its own SQLite connection so the function is safe to
    parallelise with ThreadPoolExecutor.

    Parameters
    ----------
    tickers : list[str] | str
        One or more ticker symbols.
    auto : bool
        Pass through to :func:`dcf` — derive assumptions from fundamentals.
    discount_rate, terminal_growth_rate, forecast_years, growth_rate, max_growth_rate :
        Passed through to :func:`dcf` for every ticker.
    max_workers : int
        Thread-pool size. Default 4.
    conn :
        Optional SQLite connection used only to fetch candle prices on the
        main thread after DCFs are computed (not shared with workers).

    Returns
    -------
    pl.DataFrame
        Columns: ticker, dcf, stock_price, spread
        where ``spread = (dcf − stock_price) / stock_price`` (positive =
        undervalued, negative = overvalued).
        Sorted descending by spread (most undervalued first).
        Tickers with missing DCF or price appear at the bottom with null spread.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = [t.upper() for t in tickers]

    dcf_kwargs = dict(
        auto=auto,
        discount_rate=discount_rate,
        terminal_growth_rate=terminal_growth_rate,
        forecast_years=forecast_years,
        growth_rate=growth_rate,
        max_growth_rate=max_growth_rate,
    )

    # ── Compute DCFs in parallel (each worker opens its own DB connection) ────
    intrinsic: dict[str, float | None] = {}

    def _run(ticker: str) -> tuple[str, float | None]:
        try:
            result = dcf(ticker, conn=None, **dcf_kwargs)
            return ticker, result.intrinsic_value_per_share
        except Exception:
            logger.warning("DCF failed for %s", ticker, exc_info=True)
            return ticker, None

    with __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
        max_workers=max_workers
    ) as pool:
        for ticker, value in pool.map(_run, tickers):
            intrinsic[ticker] = value

    # ── Fetch current prices in one batch on the main thread ─────────────────
    if conn is None:
        conn = init_tables()
    candles = Candles(conn=conn)
    prices = candles.get_last_price(tickers)

    # ── Assemble output ───────────────────────────────────────────────────────
    rows = []
    for ticker in tickers:
        iv = intrinsic.get(ticker)
        price = prices.get(ticker)
        spread: float | None = None
        if iv is not None and price and price > 0:
            spread = (iv - price) / price
        rows.append({"ticker": ticker, "dcf": iv, "stock_price": price, "spread": spread})

    df = pl.DataFrame(rows)

    # Sort: non-null spreads descending (most undervalued first), nulls last.
    return df.sort("spread", descending=True, nulls_last=True)


__all__ = ["dcf", "DCFResult", "batch_dcf"]
