import polars as pl

NON_ADDITIVE_Q4_CONCEPTS = frozenset(
    [
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ]
)


def get_metric(df: pl.DataFrame, concepts: str) -> pl.DataFrame:
    if isinstance(concepts, str):
        return df.filter(pl.col("concept") == concepts)
    else:
        for concept in concepts:
            result = df.filter(pl.col("concept") == concept)
            if not result.is_empty():
                return result
        return pl.DataFrame()


def fill_q4(quarterly_df: pl.DataFrame, annual_df: pl.DataFrame) -> pl.DataFrame:
    """Synthesize missing Q4 rows as: annual − (Q1 + Q2 + Q3).

    For each (ticker, concept, fiscal year) where the annual (10-K) value exists
    and exactly three quarterly rows fall within that fiscal year window, a
    synthetic Q4 row is computed and appended.  Fiscal years that already have a
    Q4 row in quarterly_df (period_end == annual period_end) are skipped.

    period_start of the synthetic row is set to the day after Q3's period_end;
    period_end matches the annual period_end.  label/unit/statement_name are
    inherited from the annual row.
    """
    if quarterly_df.is_empty() or annual_df.is_empty():
        return quarterly_df

    if "concept" in quarterly_df.columns and "concept" in annual_df.columns:
        annual_df = annual_df.filter(~pl.col("concept").is_in(NON_ADDITIVE_Q4_CONCEPTS))
        q4_source_df = quarterly_df.filter(
            ~pl.col("concept").is_in(NON_ADDITIVE_Q4_CONCEPTS)
        )
    else:
        q4_source_df = quarterly_df

    if annual_df.is_empty() or q4_source_df.is_empty():
        return quarterly_df

    # Normalise period columns to plain "YYYY-MM-DD" strings
    def _norm(df: pl.DataFrame, col: str) -> pl.DataFrame:
        return df.with_columns(
            pl.col(col).cast(pl.Utf8).str.slice(0, 10).alias(col)
        )

    annual_df = _norm(annual_df, "period_end")
    q4_source_df = _norm(q4_source_df, "period_end")

    # Prepare annual frame — one row per (ticker, concept, fiscal-year-end)
    ann = (
        annual_df.with_columns(
            pl.when(pl.col("period_start").is_null())
            .then(
                (pl.col("period_end").str.to_date() - pl.duration(days=366))
                .dt.to_string("%Y-%m-%d")
            )
            .otherwise(pl.col("period_start").cast(pl.Utf8).str.slice(0, 10))
            .alias("fy_start"),
            pl.col("period_end").alias("fy_end"),
            pl.col("value").alias("annual_value"),
            pl.col("accession_number").alias("ann_accession"),
        )
        .select(
            ["ticker", "concept", "label", "statement_name", "unit",
             "fy_start", "fy_end", "annual_value", "ann_accession"]
        )
        # Deduplicate: amended 10-Ks can produce two rows for the same fiscal year-end
        .unique(subset=["ticker", "concept", "fy_end"], keep="first")
    )

    # Quarterly rows stripped to join keys + value.
    # Deduplicate on (ticker, concept, q_end): the same quarter appears in multiple
    # 10-Q filings as a comparative period, which would inflate q_count to 6+.
    qtrs = (
        q4_source_df.select(
            ["ticker", "concept",
             pl.col("period_end").alias("q_end"),
             pl.col("period_start").alias("q_start"),
             pl.col("value").alias("q_value")]
        )
        .with_columns(
            (
                pl.col("q_end").str.to_date()
                - pl.col("q_start").str.to_date()
            )
            .dt.total_days()
            .alias("_period_days")
        )
        .sort(["ticker", "concept", "q_end", "_period_days"])
        .unique(subset=["ticker", "concept", "q_end"], keep="first")
        .select(["ticker", "concept", "q_end", "q_value"])
    )

    # Fiscal years that already have a Q4 row (q_end == fy_end)
    existing_q4 = (
        ann.join(qtrs, on=["ticker", "concept"], how="inner")
        .filter(pl.col("q_end") == pl.col("fy_end"))
        .select(["ticker", "concept", "fy_end"])
        .unique()
    )

    # Join annual × quarterly, keep only rows inside the fiscal year window
    joined = (
        ann.join(qtrs, on=["ticker", "concept"], how="inner")
        .filter(
            (pl.col("q_end") >= pl.col("fy_start")) &
            (pl.col("q_end") < pl.col("fy_end"))
        )
    )

    # Aggregate: count quarters, sum values, track Q3 end date
    agg = (
        joined.group_by(
            ["ticker", "concept", "fy_end", "fy_start",
             "label", "statement_name", "unit", "annual_value", "ann_accession"]
        )
        .agg(
            pl.col("q_value").sum().alias("qtd_sum"),
            pl.col("q_end").len().alias("q_count"),
            pl.col("q_end").max().alias("q3_end"),
        )
        # Only synthesize when exactly Q1+Q2+Q3 are present
        .filter(pl.col("q_count") == 3)
        # Skip fiscal years that already have a Q4 row
        .join(existing_q4, on=["ticker", "concept", "fy_end"], how="anti")
    )

    if agg.is_empty():
        return quarterly_df

    # Build synthetic Q4 rows matching the quarterly_df schema
    q4 = (
        agg.with_columns(
            (pl.col("annual_value") - pl.col("qtd_sum")).alias("value"),
            (pl.col("q3_end").str.to_date() + pl.duration(days=1))
            .dt.to_string("%Y-%m-%d")
            .alias("period_start"),
            pl.col("fy_end").alias("period_end"),
            pl.lit("10-Q").alias("filing_type"),
            pl.col("ann_accession").alias("accession_number"),
            pl.lit("Q4").alias("fiscal_period"),
        )
        .select(quarterly_df.columns)
    )

    return pl.concat([quarterly_df, q4]).sort(["ticker", "concept", "period_end"])
