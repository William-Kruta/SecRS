import sqlite3
import polars as pl

from .config import get_db_path

FILING_URL_COLUMNS = [
    "ticker",
    "filing_type",
    "accession_number",
    "url",
    "filing_date",
    "period_of_report",
    "collected_at",
    "local_path",
]

FILING_URL_PK_COLUMNS = ["ticker", "filing_type", "url", "filing_date"]
STATEMENT_COLUMNS = [
    "ticker",
    "filing_type",
    "accession_number",
    "statement_name",
    "concept",
    "label",
    "value",
    "period_end",
    "period_start",
    "unit",
    "fiscal_period",
]
STATEMENT_PK_COLUMNS = [
    "accession_number",
    "statement_name",
    "concept",
    "label",
    "period_end",
    "period_start",
]

REVENUE_COLUMNS = [
    "ticker",
    "filing_type",
    "accession_number",
    "statement_name",
    "concept",
    "label",
    "value",
    "period_end",
    "period_start",
    "unit",
]
REVENUE_PK_COLUMNS = [
    "accession_number",
    "statement_name",
    "concept",
    "label",
    "period_end",
    "period_start",
]

INFO_COLUMNS = [
    "ticker",
    "longName",
    "prevName",
    "nameChangeDate",
    "quoteType",
    "typeDisp",
    "sector",
    "industry",
    "address",
    "city",
    "state",
    "zip",
    "country",
    "phone",
    "website",
    "exchange",
    "fullExchangeName",
    "market",
    "region",
    "currency",
    "financialCurrency",
    "exchangeTimezoneName",
    "exchangeTimezoneShortName",
    "firstTradeDate",
    "fiscal_year_end",
]
INFO_PK_COLUMNS = ["ticker"]


def init_tables(db_path: str | None = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = str(get_db_path())

    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS filing_urls (
            ticker            TEXT NOT NULL,
            filing_type       TEXT NOT NULL,
            accession_number  TEXT NOT NULL,
            url               TEXT NOT NULL,
            filing_date       TEXT NOT NULL,
            period_of_report  TEXT,
            collected_at      TEXT NOT NULL,
            local_path        TEXT,
            PRIMARY KEY (ticker, filing_type, url, filing_date)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS revenues (
        ticker TEXT NOT NULL,
        filing_type TEXT NOT NULL,
        accession_number TEXT NOT NULL,
        statement_name   TEXT NOT NULL,
        concept          TEXT NOT NULL,
        label            TEXT NOT NULL,
        value            REAL, 
        period_end       TEXT,
        period_start     TEXT,
        unit             TEXT,
        PRIMARY KEY (accession_number, statement_name, concept, label, period_end, period_start)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS statements (
            ticker            TEXT NOT NULL,
            filing_type       TEXT NOT NULL,
            accession_number  TEXT NOT NULL,
            statement_name    TEXT NOT NULL,
            concept           TEXT NOT NULL,
            label             TEXT NOT NULL,
            value             REAL,
            period_end        TEXT,
            period_start      TEXT,
            unit              TEXT,
            fiscal_period     TEXT,
            PRIMARY KEY (accession_number, statement_name, concept, label, period_end, period_start)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS company_info (
            ticker                     TEXT NOT NULL,
            longName                   TEXT,
            prevName                   TEXT,
            nameChangeDate             TEXT,
            quoteType                  TEXT,
            typeDisp                   TEXT,
            sector                     TEXT,
            industry                   TEXT,
            address                    TEXT,
            city                       TEXT,
            state                      TEXT,
            zip                        TEXT,
            country                    TEXT,
            phone                      TEXT,
            website                    TEXT,
            exchange                   TEXT,
            fullExchangeName           TEXT,
            market                     TEXT,
            region                     TEXT,
            currency                   TEXT,
            financialCurrency          TEXT,
            exchangeTimezoneName       TEXT,
            exchangeTimezoneShortName  TEXT,
            firstTradeDate             TEXT,
            fiscal_year_end            TEXT,
            PRIMARY KEY (ticker)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tickers (
            ticker  TEXT NOT NULL,
            name    TEXT NOT NULL,
            cik     TEXT NOT NULL,
            PRIMARY KEY (ticker, cik)
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS market_cache (
            sub           TEXT NOT NULL,
            market_date   TEXT NOT NULL,
            fetched_at    TEXT NOT NULL,
            payload_json  TEXT NOT NULL,
            PRIMARY KEY (sub, market_date)
        )
        """
    )
    # Secondary indexes for the most common query filters.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_filing_urls_ticker ON filing_urls (ticker)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_filing_urls_filing_type ON filing_urls (filing_type)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_statements_ticker ON statements (ticker)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_statements_filing_type ON statements (filing_type)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_statements_period_end ON statements (period_end)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_revenues_ticker ON revenues (ticker)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_revenues_period_end ON revenues (period_end)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_market_cache_sub_date ON market_cache (sub, market_date DESC)"
    )
    conn.commit()
    return conn


def insert_data(
    df: pl.DataFrame,
    db_cols: list[str],
    table_name: str,
    conn: sqlite3.Connection,
    pk_cols: list[str] | None = None,
    upsert: bool = False,
) -> None:
    if df.is_empty():
        return

    final_cols = [column for column in db_cols if column in df.columns]
    if not final_cols:
        return

    df = df.select(final_cols)
    col_names = ", ".join(final_cols)
    placeholders = ", ".join(["?"] * len(final_cols))
    rows = df.rows()

    if pk_cols:
        verb = "INSERT OR REPLACE" if upsert else "INSERT OR IGNORE"
        conn.executemany(
            f"{verb} INTO {table_name} ({col_names}) VALUES ({placeholders})",
            rows,
        )
    else:
        conn.executemany(
            f"INSERT INTO {table_name} ({col_names}) VALUES ({placeholders})",
            rows,
        )
    conn.commit()


__all__ = [
    "FILING_URL_COLUMNS",
    "FILING_URL_PK_COLUMNS",
    "INFO_COLUMNS",
    "INFO_PK_COLUMNS",
    "REVENUE_COLUMNS",
    "REVENUE_PK_COLUMNS",
    "STATEMENT_COLUMNS",
    "STATEMENT_PK_COLUMNS",
    "init_tables",
    "insert_data",
]
