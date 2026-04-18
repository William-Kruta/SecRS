import calendar
import datetime as dt
import yfinance as yf
import polars as pl
from ..data.db import INFO_COLUMNS, INFO_PK_COLUMNS, init_tables, insert_data
from ..utils.formatting import clean_tickers


INFO_KEYS = [
    "symbol",
    "longName",
    "prevName",
    "nameChangeDate",
    "quoteType",
    "typeDisp",
    "sector",
    "industry",
    "address1",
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
]
INFO_MAPPING = {
    "symbol": "ticker",
    "address1": "address",
}


def _get_date_from_timestamp(timestamp):
    """Format a Yahoo epoch timestamp as YYYY-MM-DD."""
    if timestamp is None:
        return None

    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return None

    if ts > 10_000_000_000:
        ts = ts // 1000

    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).date().isoformat()


def _get_fiscal_year_end(timestamp):
    """Format Yahoo's fiscal year end timestamp as a normalized MM-DD label."""
    date = _get_date_from_timestamp(timestamp)
    if date is None:
        return None

    d = dt.date.fromisoformat(date)
    last_day = calendar.monthrange(d.year, d.month)[1]
    if last_day - d.day <= 6:
        d = d.replace(day=last_day)

    return d.strftime("%m-%d")


def _download_info(tickers: list):
    if isinstance(tickers, str):
        tickers = [tickers]

    tickers = clean_tickers(tickers)
    all_info = []
    for t in tickers:
        info = yf.Ticker(t).info
        data = {}
        for k in INFO_KEYS:
            data[INFO_MAPPING.get(k, k)] = info.get(k, None)

        if not data.get("ticker"):
            data["ticker"] = t

        data["firstTradeDate"] = _get_date_from_timestamp(
            info.get("firstTradeDateMilliseconds")
        )

        fiscal_year_end = info.get("lastFiscalYearEnd")
        fiscal_year_end = _get_fiscal_year_end(fiscal_year_end)
        data["fiscal_year_end"] = fiscal_year_end
        all_info.append(data)

    return pl.DataFrame(all_info)


def read_info(tickers: list, conn=None) -> pl.DataFrame:
    if isinstance(tickers, str):
        tickers = [tickers]
    if conn is None:
        conn = init_tables()

    tickers = clean_tickers(tickers)
    if not tickers:
        return pl.DataFrame(schema={col: pl.String for col in INFO_COLUMNS})

    placeholders = ", ".join(["?"] * len(tickers))
    query = f"""
        SELECT {", ".join(INFO_COLUMNS)}
        FROM company_info
        WHERE upper(ticker) IN ({placeholders})
    """
    cursor = conn.execute(query, [ticker.upper() for ticker in tickers])
    rows = cursor.fetchall()
    if not rows:
        return pl.DataFrame(schema={col: pl.String for col in INFO_COLUMNS})

    col_names = [desc[0] for desc in cursor.description]
    return pl.DataFrame(rows, schema=col_names, orient="row")


def insert_info(df: pl.DataFrame, conn=None) -> None:
    if conn is None:
        conn = init_tables()

    insert_data(
        df,
        db_cols=INFO_COLUMNS,
        table_name="company_info",
        conn=conn,
        pk_cols=INFO_PK_COLUMNS,
    )


def get_info(tickers: list, conn=None) -> pl.DataFrame:
    if isinstance(tickers, str):
        tickers = [tickers]
    conn = init_tables() if conn is None else conn

    tickers = clean_tickers(tickers)
    cached = read_info(tickers, conn=conn)
    cached_tickers = (
        set(cached["ticker"].str.to_uppercase().to_list())
        if not cached.is_empty()
        else set()
    )
    missing_tickers = [
        ticker for ticker in tickers if ticker.upper() not in cached_tickers
    ]

    if missing_tickers:
        fresh = _download_info(missing_tickers)
        insert_info(fresh, conn=conn)
        if cached.is_empty():
            return fresh.select(INFO_COLUMNS)
        return pl.concat(
            [
                cached,
                fresh.select(INFO_COLUMNS),
            ],
            how="vertical_relaxed",
        )

    return cached
