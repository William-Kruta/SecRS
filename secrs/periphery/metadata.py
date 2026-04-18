import logging

import polars as pl
from pathlib import Path
import datetime as dt

from ..data.db import (
    FILING_URL_COLUMNS,
    FILING_URL_PK_COLUMNS,
    init_tables,
    insert_data,
)
from .cik import get_cik
from ..data.config import get_filing_path, get_filings_dir
from ..utils.static import HEADERS, FILING_STALENESS
from ..utils.dates import calc_date_delta
from ..utils.fetch import _get_with_retry

logger = logging.getLogger(__name__)


def _fetch_json(url: str) -> dict:
    response = _get_with_retry(url, HEADERS)
    return response.json()


def fetch_company_filings(cik: str) -> pl.DataFrame:
    cik = str(cik).zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    logger.info("fetching submissions for CIK %s from SEC EDGAR", cik)
    data = _fetch_json(url)
    return parse_filing_urls(data)


def parse_recent_filings_simple(data: dict) -> list[dict]:
    recent = data["filings"]["recent"]
    rows = []

    for accession, form, filing_date, primary_doc in zip(
        recent["accessionNumber"],
        recent["form"],
        recent["filingDate"],
        recent["primaryDocument"],
    ):
        rows.append(
            {
                "accession_number": accession,
                "form": form,
                "filing_date": filing_date,
                "primary_document": primary_doc,
            }
        )

    return rows


def _build_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    cik_no_zeros = str(int(cik))
    accession_no_dashes = accession_number.replace("-", "")
    return (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik_no_zeros}/{accession_no_dashes}/{primary_document}"
    )


def _empty_filing_urls_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": pl.Series([], dtype=pl.String),
            "filing_type": pl.Series([], dtype=pl.String),
            "accession_number": pl.Series([], dtype=pl.String),
            "url": pl.Series([], dtype=pl.String),
            "filing_date": pl.Series([], dtype=pl.String),
            "period_of_report": pl.Series([], dtype=pl.String),
            "collected_at": pl.Series([], dtype=pl.Datetime(time_zone="UTC")),
        }
    )


def _parse_recent_batch(
    recent: dict,
    *,
    cik: str,
    ticker: str | None,
    collected_at: dt.datetime,
) -> list[dict]:
    def _normalize_date(value):
        if value in (None, ""):
            return None
        return value

    def _value_at(values: list, index: int):
        if index < len(values):
            return values[index]
        return None

    accessions = recent.get("accessionNumber", [])
    forms = recent.get("form", [])
    filing_dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    primary_docs = recent.get("primaryDocument", [])

    rows = []
    for index, accession in enumerate(accessions):
        form = _value_at(forms, index)
        filing_date = _normalize_date(_value_at(filing_dates, index))
        report_date = _normalize_date(_value_at(report_dates, index))
        primary_doc = _value_at(primary_docs, index)

        if accession is None or filing_date is None or primary_doc is None:
            continue

        rows.append(
            {
                "ticker": ticker,
                "filing_type": form,
                "accession_number": accession,
                "filing_date": filing_date,
                "period_of_report": report_date,
                "url": _build_filing_url(cik, accession, primary_doc),
                "collected_at": collected_at,
            }
        )
    return rows


def parse_filing_urls(data: dict) -> pl.DataFrame:
    cik = data["cik"]
    ticker = data["tickers"][0] if data.get("tickers") else None
    collected_at = dt.datetime.now(dt.timezone.utc)
    rows = _parse_recent_batch(
        data["filings"]["recent"],
        cik=cik,
        ticker=ticker,
        collected_at=collected_at,
    )

    for filing_file in data.get("filings", {}).get("files", []):
        filename = filing_file.get("name")
        if not filename:
            continue
        older_data = _fetch_json(f"https://data.sec.gov/submissions/{filename}")
        rows.extend(
            _parse_recent_batch(
                older_data,
                cik=cik,
                ticker=ticker,
                collected_at=collected_at,
            )
        )

    if not rows:
        return _empty_filing_urls_df()

    return pl.DataFrame(rows).unique(
        subset=[
            "ticker",
            "filing_type",
            "accession_number",
            "url",
            "filing_date",
            "period_of_report",
        ],
        maintain_order=True,
    )


def fetch_and_store_company_filings(ticker: str, conn=None) -> pl.DataFrame:
    if conn is None:
        conn = init_tables()
    cik = get_cik(ticker=ticker, conn=conn)
    logger.info("%s: fetching and storing filing URLs (CIK %s)", ticker.upper(), cik)
    df = fetch_company_filings(cik)
    paths = []
    for i in df.iter_rows(named=True):
        path = get_filing_path(
            ticker=ticker,
            filing_type=i["filing_type"],
            accession_number=i["accession_number"],
            extension="htm",
        )
        paths.append(str(path))

    df = df.with_columns(pl.Series("local_path", paths))
    insert_data(
        df=df,
        db_cols=FILING_URL_COLUMNS,
        table_name="filing_urls",
        conn=conn,
        pk_cols=FILING_URL_PK_COLUMNS,
    )
    logger.debug("%s: stored %d filing URL(s) in DB", ticker.upper(), len(df))
    return df


def _read_filings_from_db(
    ticker: str, filing_type: str | list[str] | None, conn
) -> pl.DataFrame:
    query = """SELECT ticker, filing_type, accession_number, url, filing_date, period_of_report, collected_at, local_path
               FROM filing_urls
               WHERE upper(ticker) = ?"""
    params: list = [ticker.upper()]
    if filing_type is not None:
        types = [filing_type] if isinstance(filing_type, str) else filing_type
        placeholders = ", ".join("?" * len(types))
        query += f" AND upper(filing_type) IN ({placeholders})"
        params.extend(t.upper() for t in types)
    query += " ORDER BY filing_date DESC, url"
    cursor = conn.execute(query, tuple(params))
    rows = cursor.fetchall()
    if not rows:
        return _empty_filing_urls_df()

    col_names = [desc[0] for desc in cursor.description]
    return pl.DataFrame(rows, schema=col_names, orient="row").select(FILING_URL_COLUMNS)


def get_filings_metadata(
    ticker: str,
    filing_type: str | list[str] | None = None,
    stale_threshold: dt.timedelta = None,
    conn=None,
) -> pl.DataFrame:
    if conn is None:
        conn = init_tables()

    if stale_threshold is None:
        types = [filing_type] if isinstance(filing_type, str) else (filing_type or [])
        if types:
            thresholds = [
                FILING_STALENESS.get(t.upper(), FILING_STALENESS["default"])
                for t in types
            ]
            stale_threshold = min(thresholds)
        else:
            stale_threshold = FILING_STALENESS["default"]

    filings = _read_filings_from_db(ticker=ticker, filing_type=filing_type, conn=conn)
    if not filings.is_empty():
        last_date = filings["filing_date"][0]
        delta = calc_date_delta(last_date, dt.datetime.now())
        if delta < stale_threshold:
            logger.debug(
                "%s: filing metadata cache hit (last_date=%s, age=%s < threshold=%s)",
                ticker.upper(), last_date, delta, stale_threshold,
            )
            return filings
        logger.info(
            "%s: filing metadata stale (age=%s >= threshold=%s) — refreshing",
            ticker.upper(), delta, stale_threshold,
        )
    else:
        logger.info("%s: no filing metadata in cache — fetching from SEC", ticker.upper())

    cik = get_cik(ticker=ticker, conn=conn)
    if cik is None:
        logger.warning("%s: cannot refresh filings — CIK not found", ticker.upper())
        return _empty_filing_urls_df()

    fetch_and_store_company_filings(ticker=ticker, conn=conn)
    return _read_filings_from_db(ticker=ticker, filing_type=filing_type, conn=conn)


def get_accession_number_by_date(ticker: str, date: str, conn=None):
    if conn is None:
        conn = init_tables()

    query = """
        SELECT accession_number
        FROM filing_urls
        WHERE upper(ticker) = ?
          AND (filing_date = ? OR period_of_report = ?)
    """
    return conn.execute(query, [ticker.upper(), date, date]).fetchall()


def get_accession_numbers_by_ticker(ticker: str, filing_type: str, conn=None):
    if conn is None:
        conn = init_tables()
    query = """
    SELECT accession_number
    FROM filing_urls
    WHERE upper(ticker) = ? 
    AND filing_type = ?
    """
    return conn.execute(query, [ticker.upper(), filing_type]).fetchall()


__all__ = [
    "get_accession_number_by_date",
    "fetch_and_store_company_filings",
    "fetch_company_filings",
    "get_filings_metadata",
    "parse_filing_urls",
]
