import logging

import requests
import polars as pl
from ..data.db import init_tables, insert_data
from ..utils.static import HEADERS

logger = logging.getLogger(__name__)


def _fetch_companies():
    response = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    rows = []
    for k, v in data.items():
        rows.append(v)
    df = pl.DataFrame(rows)
    df = df[["ticker", "title", "cik_str"]].rename(
        mapping={"title": "name", "cik_str": "cik"}
    )
    return df


def _read_cik(ticker: str, conn=None) -> str | None:
    if conn is None:
        conn = init_tables()

    ticker = ticker.upper()
    result = conn.execute(
        """
        SELECT cik
        FROM tickers
        WHERE upper(ticker) = ?
        ORDER BY cik
        LIMIT 1
        """,
        [ticker],
    ).fetchone()
    if result is None:
        return None

    return str(result[0]).zfill(10)


def get_cik(ticker: str = None, conn=None):
    if conn is None:
        conn = init_tables()

    cik = _read_cik(ticker=ticker.upper(), conn=conn)
    if cik is not None:
        logger.debug("%s: CIK resolved from cache — %s", ticker.upper(), cik)
        return cik

    logger.info("%s: CIK not in cache — fetching company_tickers.json from SEC", ticker.upper())
    df = _fetch_companies()
    logger.debug("fetched %d company records from SEC", len(df))
    insert_data(
        df,
        db_cols=["ticker", "name", "cik"],
        table_name="tickers",
        conn=conn,
        pk_cols=["ticker", "cik"],
    )
    cik = _read_cik(ticker=ticker.upper(), conn=conn)
    if cik is None:
        logger.warning("%s: CIK not found even after SEC fetch", ticker.upper())
    else:
        logger.debug("%s: CIK resolved after fetch — %s", ticker.upper(), cik)
    return cik


__all__ = ["get_cik"]
