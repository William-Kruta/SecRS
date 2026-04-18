import datetime as dt
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
from ..utils.fetch import fetch_xbrl_statement

logger = logging.getLogger(__name__)
from ..data.db import init_tables, insert_data
from ..periphery.cik import get_cik
from ..utils.formatting import clean_tickers, pivot_statement
from ..utils.static import FILING_STALENESS


def _empty_statement_frame(statement_columns: list) -> pl.DataFrame:
    return pl.DataFrame(schema={col: pl.String for col in statement_columns})


def _normalize_tickers(tickers: str | list[str]) -> list[str]:
    if isinstance(tickers, str):
        tickers = [tickers]
    return list(dict.fromkeys(ticker.upper() for ticker in clean_tickers(tickers)))


def _pivot_statements_by_ticker(df: pl.DataFrame) -> pl.DataFrame:
    frames = []
    for ticker in df["ticker"].unique().sort().to_list():
        wide = pivot_statement(df.filter(pl.col("ticker") == ticker))
        wide = wide.with_columns(pl.lit(ticker).alias("ticker"))
        frames.append(
            wide.select(["ticker"] + [col for col in wide.columns if col != "ticker"])
        )
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _find_stale_tickers(
    cached: pl.DataFrame,
    filing_type: str,
    force_refresh: bool,
) -> list[str]:
    if cached.is_empty():
        return []
    if force_refresh:
        return cached["ticker"].str.to_uppercase().unique().to_list()
    threshold = FILING_STALENESS.get(filing_type, FILING_STALENESS["default"])
    cutoff_date = dt.date.today() - threshold
    stale = (
        cached
        .with_columns(
            pl.col("period_end").cast(pl.Utf8).str.slice(0, 10).str.to_date().alias("_pe_date")
        )
        .group_by("ticker")
        .agg(pl.col("_pe_date").max().alias("max_pe"))
        .filter(pl.col("max_pe") < pl.lit(cutoff_date))
    )
    return stale["ticker"].to_list()


def read_statements_from_db(
    tickers: str | list[str],
    filing_type: str,
    accession_numbers: str | list[str],
    statement_name: str,
    statement_columns: list,
    conn,
) -> pl.DataFrame:
    if isinstance(accession_numbers, str):
        accession_numbers = [accession_numbers]

    tickers = _normalize_tickers(tickers)
    if not tickers:
        return _empty_statement_frame(statement_columns)

    if len(tickers) == 1:
        where_clause = "WHERE upper(ticker) = ?"
        params: list = [tickers[0], filing_type.upper()]
    else:
        ticker_placeholders = ", ".join("?" * len(tickers))
        where_clause = f"WHERE upper(ticker) in ({ticker_placeholders})"
        params: list = [*tickers, filing_type.upper()]
    query = f"""
        SELECT ticker, filing_type, accession_number, statement_name, concept, label, value,
               period_end, period_start, unit, fiscal_period
        FROM statements
        {where_clause}
          AND upper(filing_type) = ?
    """
    if accession_numbers:
        placeholders = ", ".join("?" * len(accession_numbers))
        query += f"  AND accession_number IN ({placeholders})\n"
        params.extend(accession_numbers)

    query += "  AND statement_name = ?\nORDER BY ticker, period_end, label"
    params.append(statement_name)

    cursor = conn.execute(query, params)
    rows = cursor.fetchall()
    if not rows:
        return _empty_statement_frame(statement_columns)
    col_names = [desc[0] for desc in cursor.description]
    return pl.DataFrame(rows, schema=col_names, orient="row")


def _fetch_statement(
    ticker: str,
    filing_type: str,
    accession_numbers: str | list[str] | None,
    statement_name: str,
    statement_columns: list,
    concepts: list,
    cik: str | None = None,
) -> pl.DataFrame:
    if cik is None:
        cik = get_cik(ticker)
    if cik is None:
        return _empty_statement_frame(statement_columns)

    return fetch_xbrl_statement(
        ticker=ticker,
        concepts=concepts,
        statement_name=statement_name,
        cik=cik,
        accession_numbers=accession_numbers if accession_numbers else None,
        filing_type=filing_type,
    )


def batch_get_statements(
    tickers: str | list[str],
    statement_name: str,
    statement_columns: list,
    pk_cols: list,
    concepts: list,
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    max_workers: int = 6,
    force_refresh: bool = False,
) -> pl.DataFrame:
    filing_type = "10-Q" if quarterly else "10-K"
    conn = init_tables() if conn is None else conn
    accession_numbers = accession_numbers or []
    tickers = _normalize_tickers(tickers)

    logger.info(
        "%s: loading %s (%s, quarterly=%s)",
        tickers, statement_name, filing_type, quarterly,
    )
    cached = read_statements_from_db(
        tickers=tickers,
        filing_type=filing_type,
        accession_numbers=accession_numbers,
        statement_name=statement_name,
        statement_columns=statement_columns,
        conn=conn,
    )
    cached_tickers = (
        set(cached["ticker"].str.to_uppercase().to_list())
        if not cached.is_empty()
        else set()
    )
    missing_tickers = [ticker for ticker in tickers if ticker not in cached_tickers]
    logger.debug(
        "%s: %d ticker(s) cached, %d missing: %s",
        statement_name, len(cached_tickers), len(missing_tickers), missing_tickers,
    )

    stale_tickers = _find_stale_tickers(cached, filing_type, force_refresh)
    # Only stale tickers that are actually cached (not missing)
    stale_tickers = [t for t in stale_tickers if t in cached_tickers]
    logger.debug(
        "%s: %d stale ticker(s): %s",
        statement_name, len(stale_tickers), stale_tickers,
    )

    to_fetch = missing_tickers + stale_tickers

    fresh = _empty_statement_frame(statement_columns)
    if to_fetch:
        cik_by_ticker = {
            ticker: get_cik(ticker=ticker, conn=conn) for ticker in to_fetch
        }
        workers = max(1, min(max_workers, len(to_fetch)))
        logger.info(
            "%s: fetching %d ticker(s) from EDGAR with %d worker(s)",
            statement_name, len(to_fetch), workers,
        )
        fresh_dfs: list[pl.DataFrame] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _fetch_statement,
                    ticker,
                    filing_type,
                    accession_numbers,
                    statement_name,
                    statement_columns,
                    concepts,
                    cik_by_ticker[ticker],
                ): ticker
                for ticker in to_fetch
            }
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    df = future.result()
                    if not df.is_empty():
                        logger.debug("%s: fetched %d row(s) for %s", statement_name, len(df), ticker)
                        fresh_dfs.append(df)
                    else:
                        logger.debug("%s: no data returned for %s", statement_name, ticker)
                except Exception:
                    logger.warning("%s: failed to fetch %s", statement_name, ticker, exc_info=True)

        if fresh_dfs:
            fresh = pl.concat(fresh_dfs, how="vertical_relaxed")
            use_upsert = len(stale_tickers) > 0 or force_refresh
            logger.info(
                "%s: inserting %d row(s) into DB (upsert=%s)",
                statement_name, len(fresh), use_upsert,
            )
            insert_data(
                fresh,
                db_cols=fresh.columns,
                table_name="statements",
                conn=conn,
                pk_cols=pk_cols,
                upsert=use_upsert,
            )

    # Exclude stale tickers from cached — their fresh data is now in `fresh`
    if stale_tickers:
        cached = cached.filter(~pl.col("ticker").is_in(stale_tickers))

    if cached.is_empty():
        result = fresh
    elif fresh.is_empty():
        result = cached
    else:
        result = pl.concat([cached, fresh], how="vertical_relaxed")

    if not result.is_empty():
        result = result.sort(["ticker", "period_end", "label"])
    if pivot and not result.is_empty():
        return _pivot_statements_by_ticker(result)
    return result


def get_statements(
    tickers: str | list[str],
    statement_name: str,
    statement_columns: list,
    pk_cols: list,
    concepts: list,
    quarterly: bool = False,
    accession_numbers: list[str] | None = None,
    conn=None,
    pivot: bool = False,
    max_workers: int = 1,
    force_refresh: bool = False,
) -> pl.DataFrame:
    return batch_get_statements(
        tickers=tickers,
        statement_name=statement_name,
        statement_columns=statement_columns,
        pk_cols=pk_cols,
        concepts=concepts,
        quarterly=quarterly,
        accession_numbers=accession_numbers,
        conn=conn,
        pivot=pivot,
        max_workers=max_workers,
        force_refresh=force_refresh,
    )
