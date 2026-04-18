from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from pathlib import Path
from typing import Literal
import datetime as dt

import polars as pl
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

from .cik import get_cik
from ..modules.filings import save_filing
from .metadata import get_filings_metadata
from ..data.db import init_tables, insert_data, REVENUE_COLUMNS, REVENUE_PK_COLUMNS
from ..utils.formatting import pivot_statement


# ── Shared ────────────────────────────────────────────────────────────────────

_REVENUE_CONCEPTS = frozenset(
    [
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        "us-gaap:Revenues",
        "us-gaap:SalesRevenueNet",
        "us-gaap:SalesRevenueGoodsNet",
    ]
)

_OPERATING_INCOME_CONCEPTS = frozenset(
    [
        "us-gaap:OperatingIncomeLoss",
    ]
)

_CONCEPTS_BY_MODE: dict[str, frozenset[str]] = {
    "region": _REVENUE_CONCEPTS,
    "segment": _REVENUE_CONCEPTS,
    "segment_income": _OPERATING_INCOME_CONCEPTS,
}


def _humanize_member(qname: str) -> str:
    """Convert an XBRL member QName to a readable label.

    Examples:
        "aapl:AmericasSegmentMember"  -> "Americas"
        "aapl:IPhoneMember"           -> "IPhone"
        "country:US"                  -> "US"
    """
    local = qname.split(":")[-1]
    local = re.sub(r"SegmentMember$|Member$", "", local)
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", local).strip()


# ── Context axis constants ────────────────────────────────────────────────────

_GEO_AXES = frozenset(
    [
        "srt:StatementGeographicalAxis",
        "us-gaap:StatementGeographicalAxis",
    ]
)

_GEO_MEMBER_KEYWORDS = [
    "america",
    "europe",
    "asia",
    "china",
    "japan",
    "pacific",
    "international",
    "domestic",
    "foreign",
    "north",
    "south",
    "east",
    "west",
    "region",
    "geographic",
    "emea",
    "apac",
    "latam",
    "india",
    "korea",
    "australia",
    "africa",
    "middle",
]

_PRODUCT_AXES = frozenset(
    [
        "srt:ProductOrServiceAxis",
        "us-gaap:ProductOrServiceAxis",
    ]
)

_BUSINESS_SEGMENT_AXES = frozenset(
    [
        "us-gaap:StatementBusinessSegmentsAxis",
    ]
)


def _is_geographic(member_qname: str) -> bool:
    local = member_qname.split(":")[-1].lower()
    return any(kw in local for kw in _GEO_MEMBER_KEYWORDS)


# ── Shared context parsing driver ─────────────────────────────────────────────


def _parse_contexts(
    soup: BeautifulSoup,
    match_fn: Callable[[list], tuple[str | None, str | None]],
) -> dict[str, dict]:
    """Iterate all xbrli:context elements, extract period/segment info, and
    apply *match_fn* to the explicit members to determine (label, axis_type).

    Returns a mapping of context_id -> {period_end, period_start, label, axis_type}
    for every context where match_fn returns a non-None label.
    """
    contexts: dict[str, dict] = {}

    for ctx in soup.find_all("xbrli:context"):
        ctx_id = ctx.get("id", "")
        if not ctx_id:
            continue

        period = ctx.find("xbrli:period")
        if period is None:
            continue

        instant = period.find("xbrli:instant")
        start = period.find("xbrli:startdate")
        end = period.find("xbrli:enddate")
        period_end = (instant or end).get_text(strip=True) if (instant or end) else None
        period_start = start.get_text(strip=True) if start else None

        segment = ctx.find("xbrli:segment")
        if segment is None:
            continue

        members = segment.find_all("xbrldi:explicitmember")
        label, axis_type = match_fn(members)
        if label:
            contexts[ctx_id] = {
                "period_end": period_end,
                "period_start": period_start,
                "label": label,
                "axis_type": axis_type,
            }

    return contexts


# ── Per-mode match functions ──────────────────────────────────────────────────


def _match_region(members) -> tuple[str | None, str | None]:
    # Preferred: explicit geographic axis. Fallback: keyword in member name.
    # Single pass — returns immediately on the higher-priority match; remembers
    # the first keyword match in case no explicit axis is found.
    keyword_match: tuple[str, str] | None = None
    for member in members:
        if member.get("dimension", "") in _GEO_AXES:
            return _humanize_member(member.get_text(strip=True)), "geo"
        if keyword_match is None:
            local = member.get_text(strip=True).split(":")[-1].lower()
            if any(kw in local for kw in _GEO_MEMBER_KEYWORDS):
                keyword_match = (_humanize_member(member.get_text(strip=True)), "segment")
    return keyword_match or (None, None)


def _match_segment(members) -> tuple[str | None, str | None]:
    # Preferred: explicit product/service axis. Fallback: business segment axis
    # (non-geographic only). Single pass — returns immediately on the higher-
    # priority match; remembers the first valid fallback in case none is found.
    segment_fallback: tuple[str, str] | None = None
    for member in members:
        if member.get("dimension", "") in _PRODUCT_AXES:
            return _humanize_member(member.get_text(strip=True)), "product"
        if segment_fallback is None and member.get("dimension", "") in _BUSINESS_SEGMENT_AXES:
            qname = member.get_text(strip=True)
            if not _is_geographic(qname):
                segment_fallback = (_humanize_member(qname), "segment")
    return segment_fallback or (None, None)


def _match_segment_income(members) -> tuple[str | None, str | None]:
    # Business segment axis; geographic members are intentionally included here
    # so companies reporting operating income by geographic segment are covered.
    for member in members:
        if member.get("dimension", "") in _BUSINESS_SEGMENT_AXES:
            return _humanize_member(member.get_text(strip=True)), "business_segment"
    return None, None


def _parse_contexts_region(soup: BeautifulSoup) -> dict[str, dict]:
    return _parse_contexts(soup, _match_region)


def _parse_contexts_segment(soup: BeautifulSoup) -> dict[str, dict]:
    return _parse_contexts(soup, _match_segment)


def _parse_contexts_segment_income(soup: BeautifulSoup) -> dict[str, dict]:
    return _parse_contexts(soup, _match_segment_income)


# ── Shared iXBRL parsing ──────────────────────────────────────────────────────

# When both axis types are present in a filing, which one to prefer.
_PREFERRED_AXIS: dict[str, str] = {
    "region": "segment",  # geo-keyword segments over raw geo axis
    "segment": "product",  # product axis over business-segment axis
    "segment_income": "business_segment",  # business segment axis for op. income
}


def _parse_ixbrl(
    filing_path: Path,
    accession_number: str,
    mode: Literal["region", "segment", "segment_income"],
) -> pl.DataFrame:
    """Parse an inline XBRL filing and return revenue rows for the given mode.

    Returns a long-format DataFrame with columns:
        accession_number, label, period_end, period_start, concept, value, unit
    """
    content = filing_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(content, "html.parser")

    _dispatch = {
        "region": _parse_contexts_region,
        "segment": _parse_contexts_segment,
        "segment_income": _parse_contexts_segment_income,
    }
    all_contexts = _dispatch[mode](soup)
    logger.debug(
        "%s [%s]: found %d raw context(s)",
        accession_number,
        mode,
        len(all_contexts),
    )
    if not all_contexts:
        logger.debug(
            "%s [%s]: no matching contexts — returning empty", accession_number, mode
        )
        return pl.DataFrame()

    preferred = _PREFERRED_AXIS[mode]
    axis_types = {ctx["axis_type"] for ctx in all_contexts.values()}
    fallback = next(iter(axis_types))
    chosen_axis = preferred if preferred in axis_types else fallback
    logger.debug(
        "%s [%s]: axis_types present=%s, preferred=%s, using=%s",
        accession_number,
        mode,
        axis_types,
        preferred,
        chosen_axis,
    )
    active_contexts = {
        cid: ctx for cid, ctx in all_contexts.items() if ctx["axis_type"] == chosen_axis
    }

    rows: list[dict] = []
    seen: set[tuple] = set()

    concepts = _CONCEPTS_BY_MODE[mode]

    for tag in soup.find_all("ix:nonfraction"):
        name = tag.get("name", "")
        if name not in concepts:
            continue

        ctx_id = tag.get("contextref", "")
        ctx = active_contexts.get(ctx_id)
        if ctx is None:
            continue

        label = ctx["label"]
        period_end = ctx["period_end"]
        key = (label, period_end, name)
        if key in seen:
            continue
        seen.add(key)

        raw = tag.get_text(strip=True).replace(",", "").replace(" ", "")
        if not raw:
            continue

        scale = int(tag.get("scale", "0"))
        sign = tag.get("sign", "")
        try:
            value = float(raw) * (10**scale)
            if sign == "-":
                value = -value
        except ValueError:
            continue

        rows.append(
            {
                "accession_number": accession_number,
                "label": label,
                "period_end": period_end,
                "period_start": ctx.get("period_start"),
                "concept": name,
                "value": value,
                "unit": tag.get("unitref", ""),
            }
        )

    if not rows:
        logger.debug(
            "%s [%s]: no value tags matched active contexts", accession_number, mode
        )
        return pl.DataFrame()

    logger.debug(
        "%s [%s]: extracted %d value row(s)", accession_number, mode, len(rows)
    )
    return pl.DataFrame(rows).sort(["period_end", "label"], descending=[True, False])


# ── DB access ─────────────────────────────────────────────────────────────────


def _read_from_db(
    accession_numbers: list[str],
    statement_name: str,
    conn,
) -> pl.DataFrame:
    if not accession_numbers:
        return pl.DataFrame()
    placeholders = ", ".join("?" * len(accession_numbers))
    query = f"""
        SELECT accession_number, label, period_end, period_start, concept, value, unit
        FROM revenues
        WHERE statement_name = ?
          AND accession_number IN ({placeholders})
    """
    cursor = conn.execute(query, [statement_name] + accession_numbers)
    rows = cursor.fetchall()
    if not rows:
        return pl.DataFrame()
    col_names = [desc[0] for desc in cursor.description]
    return pl.DataFrame(rows, schema=col_names, orient="row")


# ── Core fetch/cache logic ────────────────────────────────────────────────────


def _fetch_and_store(
    ticker: str,
    filing_type: str,
    missing_rows: list[dict],
    statement_name: Literal["region", "segment", "segment_income"],
    conn,
) -> list[pl.DataFrame]:
    """Download, parse, and cache filings not yet in the revenues table.

    Returns a list of DataFrames (with a 'label' column) for filings that had data.
    Inserts sentinel rows for filings that parsed empty so they are not retried.
    """

    def _fetch_and_parse(row: dict) -> pl.DataFrame:
        local_path = save_filing(
            url=row["url"],
            ticker=ticker,
            filing_type=filing_type,
            accession_number=row["accession_number"],
            local_path=row.get("local_path"),
        )
        return _parse_ixbrl(
            Path(str(local_path)),
            accession_number=row["accession_number"],
            mode=statement_name,
        )

    max_workers = min(8, len(missing_rows))
    logger.info(
        "%s: downloading %d %s filing(s) with %d worker(s)",
        ticker.upper(),
        len(missing_rows),
        statement_name,
        max_workers,
    )
    fresh: list[pl.DataFrame] = []
    parsed_accns: set[str] = set()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_and_parse, row): row for row in missing_rows}
        with tqdm(
            total=len(futures), desc=f"{ticker} {statement_name}", unit="filing"
        ) as bar:
            for future in as_completed(futures):
                row = futures[future]
                accn = row["accession_number"]
                parsed_accns.add(accn)
                try:
                    df = future.result()
                    if not df.is_empty():
                        logger.debug(
                            "%s: parsed %d row(s) from %s",
                            ticker.upper(),
                            len(df),
                            accn,
                        )
                        fresh.append(df)
                    else:
                        logger.debug(
                            "%s: no %s data found in %s (will insert sentinel)",
                            ticker.upper(),
                            statement_name,
                            accn,
                        )
                except Exception:
                    logger.warning(
                        "%s: failed to fetch/parse %s — will insert sentinel",
                        ticker.upper(),
                        accn,
                        exc_info=True,
                    )
                bar.update(1)

    if fresh:
        fresh_df = pl.concat(fresh)
        to_insert = fresh_df.with_columns(
            [
                pl.lit(ticker.upper()).alias("ticker"),
                pl.lit(filing_type).alias("filing_type"),
                pl.lit(statement_name).alias("statement_name"),
            ]
        )
        logger.info(
            "%s: inserting %d %s row(s) into revenues table",
            ticker.upper(),
            len(fresh_df),
            statement_name,
        )
        insert_data(
            to_insert,
            db_cols=REVENUE_COLUMNS,
            table_name="revenues",
            conn=conn,
            pk_cols=REVENUE_PK_COLUMNS,
        )

    fresh_accns = {
        row["accession_number"] for df in fresh for row in df.iter_rows(named=True)
    }
    empty_accns = parsed_accns - fresh_accns
    if empty_accns:
        logger.info(
            "%s: inserting sentinel rows for %d empty filing(s): %s",
            ticker.upper(),
            len(empty_accns),
            sorted(empty_accns),
        )
        sentinels = pl.DataFrame(
            [
                {
                    "ticker": ticker.upper(),
                    "filing_type": filing_type,
                    "accession_number": accn,
                    "statement_name": statement_name,
                    "concept": "__no_data__",
                    "label": "__no_data__",
                    "value": None,
                    "period_end": None,
                    "period_start": None,
                    "unit": None,
                }
                for accn in empty_accns
            ]
        )
        insert_data(
            sentinels,
            db_cols=REVENUE_COLUMNS,
            table_name="revenues",
            conn=conn,
            pk_cols=REVENUE_PK_COLUMNS,
        )

    return fresh


# ── Shared entry point ────────────────────────────────────────────────────────


def _get_revenue(
    ticker: str,
    quarterly: bool,
    limit: int | None,
    conn,
    pivot: bool,
    statement_name: Literal["region", "segment", "segment_income"],
    label_col: str,
    start_date: dt.datetime = None,
    end_date: dt.datetime = None,
) -> pl.DataFrame:
    if conn is None:
        conn = init_tables()

    filing_type = "10-Q" if quarterly else "10-K"
    logger.info(
        "%s: fetching %s %s (quarterly=%s, limit=%s)",
        ticker.upper(),
        statement_name,
        filing_type,
        quarterly,
        limit,
    )
    filings = get_filings_metadata(ticker=ticker, filing_type=filing_type, conn=conn)
    if filings.is_empty():
        logger.info("%s: no %s filings found in metadata", ticker.upper(), filing_type)
        return pl.DataFrame()

    cik = get_cik(ticker=ticker, conn=conn)
    if cik is None:
        logger.info("%s: could not resolve CIK", ticker.upper())
        return pl.DataFrame()

    if limit is not None:
        filings = filings.head(limit)

    date_col = "period_of_report"

    if start_date is not None:
        if isinstance(start_date, str):
            start_date = dt.datetime.strptime(start_date, "%Y-%m-%d")
        start_date = start_date.date()

    if end_date is not None:
        if isinstance(end_date, str):
            end_date = dt.datetime.strptime(end_date, "%Y-%m-%d")
        end_date = end_date.date()

    filings = filings.with_columns(
        pl.col(date_col).str.strptime(pl.Date, "%Y-%m-%d", strict=False)
    )

    expr = pl.lit(True)

    if start_date is not None:
        expr = expr & (pl.col(date_col) >= pl.lit(start_date))
        logger.debug("%s: filtering filings >= %s", ticker.upper(), start_date)

    if end_date is not None:
        expr = expr & (pl.col(date_col) <= pl.lit(end_date))
        logger.debug("%s: filtering filings <= %s", ticker.upper(), end_date)

    filings = filings.filter(expr)

    accession_numbers = filings["accession_number"].to_list()
    logger.info(
        "%s: %d %s filing(s) in scope: %s",
        ticker.upper(),
        len(accession_numbers),
        filing_type,
        accession_numbers,
    )

    cached_df = _read_from_db(accession_numbers, statement_name, conn)
    cached_accns = (
        set(cached_df["accession_number"].to_list())
        if not cached_df.is_empty()
        else set()
    )
    logger.debug(
        "%s: %d accession(s) already cached for %s",
        ticker.upper(),
        len(cached_accns),
        statement_name,
    )
    if not cached_df.is_empty():
        cached_df = cached_df.filter(pl.col("concept") != "__no_data__")

    missing_rows = [
        row
        for row in filings.iter_rows(named=True)
        if row["accession_number"] not in cached_accns
    ]
    logger.info(
        "%s: %d filing(s) cached, %d filing(s) need fetching",
        ticker.upper(),
        len(cached_accns),
        len(missing_rows),
    )

    def _filter_by_period(df: pl.DataFrame) -> pl.DataFrame:
        """Filter rows by period_end to match the requested date range."""
        if df.is_empty():
            return df
        df = df.with_columns(
            pl.col("period_end").str.strptime(pl.Date, "%Y-%m-%d", strict=False)
        )
        if start_date is not None:
            df = df.filter(pl.col("period_end") >= pl.lit(start_date))
        if end_date is not None:
            df = df.filter(pl.col("period_end") <= pl.lit(end_date))
        return df

    if not missing_rows:
        df = _filter_by_period(cached_df).rename({"label": label_col})
        return (
            pivot_statement(df, date_col="period_end", label_col=label_col)
            if pivot
            else df
        )

    fresh = _fetch_and_store(ticker, filing_type, missing_rows, statement_name, conn)

    all_data = [df for df in [cached_df, *fresh] if not df.is_empty()]
    if not all_data:
        return pl.DataFrame()

    df = _filter_by_period(pl.concat(all_data)).rename({"label": label_col})
    return (
        pivot_statement(df, date_col="period_end", label_col=label_col) if pivot else df
    )


# ── Public API ────────────────────────────────────────────────────────────────


def get_revenue_by_region(
    ticker: str,
    quarterly: bool = False,
    limit: int | None = None,
    conn=None,
    pivot: bool = True,
    start_date: dt.datetime = None,
    end_date: dt.datetime = None,
) -> pl.DataFrame:
    """Fetch revenue disaggregated by geographic region.

    Checks the local SQLite cache first (revenues table). Only downloads and
    parses iXBRL filings for accession numbers not already cached.

    Returns a long-format DataFrame with columns:
        accession_number, region, period_end, period_start, concept, value, unit

    When pivot=True (default), returns a wide-format DataFrame with regions as
    rows and period-end dates as columns.

    Args:
        ticker:    Stock ticker symbol.
        quarterly: Use 10-Q filings instead of 10-K.
        limit:     Maximum number of filings to process (most recent first).
                   None means all available filings.
        conn:      Optional SQLite connection; created automatically if None.
        pivot:     If True, pivot to wide format (default True).
    """
    return _get_revenue(
        ticker=ticker,
        quarterly=quarterly,
        limit=limit,
        conn=conn,
        pivot=pivot,
        statement_name="region",
        label_col="region",
        start_date=start_date,
        end_date=end_date,
    )


def get_revenue_by_segment(
    ticker: str,
    quarterly: bool = False,
    limit: int | None = None,
    conn=None,
    pivot: bool = True,
    start_date: dt.datetime = None,
    end_date: dt.datetime = None,
) -> pl.DataFrame:
    """Fetch revenue disaggregated by product/service segment.

    Checks the local SQLite cache first (revenues table). Only downloads and
    parses iXBRL filings for accession numbers not already cached.

    Returns a long-format DataFrame with columns:
        accession_number, segment, period_end, period_start, concept, value, unit

    When pivot=True (default), returns a wide-format DataFrame with segments as
    rows and period-end dates as columns.

    Args:
        ticker:    Stock ticker symbol.
        quarterly: Use 10-Q filings instead of 10-K.
        limit:     Maximum number of filings to process (most recent first).
                   None means all available filings.
        conn:      Optional SQLite connection; created automatically if None.
        pivot:     If True, pivot to wide format (default True).
    """
    return _get_revenue(
        ticker=ticker,
        quarterly=quarterly,
        limit=limit,
        conn=conn,
        pivot=pivot,
        statement_name="segment",
        label_col="segment",
        start_date=start_date,
        end_date=end_date,
    )


def get_operating_income_by_segment(
    ticker: str,
    quarterly: bool = False,
    limit: int | None = None,
    conn=None,
    pivot: bool = True,
    start_date: dt.datetime = None,
    end_date: dt.datetime = None,
) -> pl.DataFrame:
    """Fetch operating income disaggregated by business segment.

    Parses ``us-gaap:OperatingIncomeLoss`` tagged against
    ``StatementBusinessSegmentsAxis`` in iXBRL filings.

    Returns a long-format DataFrame with columns:
        accession_number, segment, period_end, period_start, concept, value, unit

    When pivot=True (default), returns a wide-format DataFrame with segments as
    rows and period-end dates as columns.

    Args:
        ticker:    Stock ticker symbol.
        quarterly: Use 10-Q filings instead of 10-K.
        limit:     Maximum number of filings to process (most recent first).
                   None means all available filings.
        conn:      Optional SQLite connection; created automatically if None.
        pivot:     If True, pivot to wide format (default True).
    """
    return _get_revenue(
        ticker=ticker,
        quarterly=quarterly,
        limit=limit,
        conn=conn,
        pivot=pivot,
        statement_name="segment_income",
        label_col="segment",
    )


__all__ = [
    "get_revenue_by_region",
    "get_revenue_by_segment",
    "get_operating_income_by_segment",
]
