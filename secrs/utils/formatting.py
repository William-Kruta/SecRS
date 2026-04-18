import polars as pl
import datetime as dt

_UNIT_SCALE: list[tuple[str, float]] = [
    ("billion", 1_000_000_000.0),
    ("million", 1_000_000.0),
    ("thousand", 1_000.0),
]


def _unit_multiplier(unit: str) -> float:
    """Return the numeric scale implied by a unit string, or 1.0 if none."""
    lower = unit.lower()
    for keyword, factor in _UNIT_SCALE:
        if keyword in lower:
            return factor
    return 1.0


def clean_tickers(tickers: list[str]) -> list[str]:
    mapping = {"/": "-", "\\": "-", "@": "-", ".": "-"}
    return [ticker.translate(str.maketrans(mapping)) for ticker in tickers]


def is_stale(
    data: dict[str, list[str]],
    stale_threshold: dt.timedelta,
    date_format: str = "%Y-%m-%d %H:%M:%S",
) -> dict[str, bool]:
    return {
        date: (dt.datetime.now() - dt.datetime.strptime(date, date_format))
        > stale_threshold
        for date in data
    }


# def is_stale(data: dict[str, str], stale_threshold: dt.timedelta, date_format: str = "%Y-%m-%d %H:%M:%S") -> dict[str, bool]:
#     return {ticker: (dt.datetime.now() - dt.datetime.strptime(date, date_format)) > stale_threshold for ticker, date in data.items()}


def list_difference(list1: list, list2: list) -> list:
    """
    Return a new list containing every element that is in *list2* but not in *list1*.
    Order from *list2* is preserved.

    Parameters
    ----------
    list1 : list
        Reference list – items that should be excluded.
    list2 : list
        List from which to pick items that are not in *list1*.

    Returns
    -------
    list
        The difference, in the original order from *list2*.
    """
    # Build a set for fast membership checks (O(1) per look‑up)
    seen_in_first = set(list1)

    # Preserve order: iterate over list2 and keep only the missing ones
    return [item for item in list2 if item not in seen_in_first]


def list_similarity(list1: list, list2: list):
    """
    Return a new list containing every element that is in both *list2* and *list1*.
    Order from *list2* is preserved.

    Parameters
    ----------
    list1 : list
        Reference list – items that should be excluded.
    list2 : list
        List from which to pick items that are not in *list1*.

    Returns
    -------
    list
        The difference, in the original order from *list2*.
    """
    # Build a set for fast membership checks (O(1) per look‑up)
    seen_in_first = set(list1)

    # Preserve order: iterate over list2 and keep only the missing ones
    return [item for item in list2 if item in seen_in_first]


def pivot_statement(
    df: pl.DataFrame,
    value_col: str = "value",
    date_col: str = "period_end",
    label_col: str = "label",
    adjust_units: bool = False,
) -> pl.DataFrame:
    """Pivot a long-format income statement into wide format.

    Rows are line items (label), columns are period-end dates formatted as
    MM/DD/YYYY, sorted newest-first — matching the layout in financial data
    tools like Yahoo Finance.

    Args:
        df:           Long-format DataFrame.
        date_col:     Column holding the period-end date.
        label_col:    Column used as row labels in the wide output.
        adjust_units: If True and the DataFrame has a ``unit`` column, multiply
                      each ``value`` by the scale implied by its unit string
                      (e.g. "USD Thousands" → ×1 000, "millions" → ×1 000 000).
                      Units with no recognised scale keyword are left unchanged.
    """
    if adjust_units and "unit" in df.columns and value_col in df.columns:
        multipliers = df["unit"].map_elements(_unit_multiplier, return_dtype=pl.Float64)
        df = df.with_columns((pl.col(value_col) * multipliers).alias(value_col))

    # Normalise period_end to a plain "YYYY-MM-DD" string regardless of
    # whether it came in as a datetime or an ISO string with a time component.
    df = df.with_columns(pl.col(date_col).cast(pl.Utf8).str.slice(0, 10).alias("_date"))

    # Dates sorted newest → oldest for left-to-right column order.
    dates: list[str] = (
        df.select("_date").unique().sort("_date", descending=True)["_date"].to_list()
    )

    def _fmt(iso: str) -> str:
        d = dt.datetime.strptime(iso, "%Y-%m-%d")
        return f"{d.month}/{d.day}/{d.year}"

    # Preserve the original top-to-bottom label order.
    label_order: list[str] = (
        df.select(label_col).unique(maintain_order=True)[label_col].to_list()
    )

    wide = (
        df.pivot(
            values=value_col, index=label_col, on="_date", aggregate_function="first"
        )
        # Reorder columns: label first, then dates newest → oldest.
        .select([label_col] + dates).rename({d: _fmt(d) for d in dates})
    )

    # Restore original row order (pivot does not guarantee it).
    return pl.DataFrame({label_col: label_order}, schema={label_col: pl.String}).join(
        wide, on=label_col, how="left"
    )


def _date_column_year(column: str) -> str | None:
    """Return the 4-digit year string if column parses as a date."""
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return str(dt.datetime.strptime(column, fmt).year)
        except ValueError:
            pass
    return None


def _date_column_quarter(column: str) -> str | None:
    """Return Q{n} YYYY if column parses as a date."""
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            date = dt.datetime.strptime(column, fmt)
            quarter = ((date.month - 1) // 3) + 1
            return f"Q{quarter} {date.year}"
        except ValueError:
            pass
    return None


def _align_annual_pivot_columns_by_year(df: pl.DataFrame) -> pl.DataFrame:
    """Merge pivot columns that share the same calendar year."""
    if df.is_empty():
        return df

    year_columns: dict[str, list[str]] = {}
    passthrough_columns = []
    for column in df.columns:
        year = _date_column_year(column)
        if year is None:
            passthrough_columns.append(column)
        else:
            year_columns.setdefault(year, []).append(column)

    if not year_columns:
        return df

    year_exprs = []
    for year, columns in sorted(year_columns.items(), reverse=True):
        year_exprs.append(pl.coalesce([pl.col(column) for column in columns]).alias(year))

    return df.select([pl.col(column) for column in passthrough_columns] + year_exprs)


def _align_quarterly_pivot_columns_by_quarter(df: pl.DataFrame) -> pl.DataFrame:
    """Merge pivot columns that share the same calendar quarter."""
    if df.is_empty():
        return df

    quarter_columns: dict[str, list[str]] = {}
    passthrough_columns = []
    for column in df.columns:
        quarter = _date_column_quarter(column)
        if quarter is None:
            passthrough_columns.append(column)
        else:
            quarter_columns.setdefault(quarter, []).append(column)

    if not quarter_columns:
        return df

    def _quarter_sort_key(quarter: str) -> tuple[int, int]:
        q, year = quarter.split()
        return int(year), int(q[1:])

    quarter_exprs = []
    for quarter, columns in sorted(
        quarter_columns.items(),
        key=lambda item: _quarter_sort_key(item[0]),
        reverse=True,
    ):
        quarter_exprs.append(
            pl.coalesce([pl.col(column) for column in columns]).alias(quarter)
        )

    return df.select([pl.col(column) for column in passthrough_columns] + quarter_exprs)
