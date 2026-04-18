from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse
import os
import polars as pl
import requests

from ..data.config import get_filing_path, get_filings_dir, _sanitize_path_part

logger = logging.getLogger(__name__)
from ..data.db import init_tables
from ..periphery.metadata import get_filings_metadata
from ..utils.static import HEADERS, FILING_STALENESS


def _infer_extension(url: str, content_type: str | None = None) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix:
        return suffix

    if content_type:
        lowered = content_type.lower()
        if "html" in lowered:
            return ".html"
        if "xml" in lowered:
            return ".xml"
        if "json" in lowered:
            return ".json"
        if "plain" in lowered or "text" in lowered:
            return ".txt"

    return ".txt"


def find_existing_filing_path(
    ticker: str,
    filing_type: str,
    accession_number: str,
) -> Path | None:
    ticker_dir = _sanitize_path_part(ticker.upper())
    filing_type_dir = _sanitize_path_part(filing_type.upper())
    accession_stem = _sanitize_path_part(accession_number)
    filing_dir = get_filings_dir() / ticker_dir / filing_type_dir
    if not filing_dir.exists():
        return None

    matches = sorted(filing_dir.glob(f"{accession_stem}.*"))
    if not matches:
        return None
    return matches[0]


def save_filing(
    url: str,
    ticker: str,
    filing_type: str,
    accession_number: str,
    local_path: str = None,  # Speed up process if local path provided.
) -> Path:

    if local_path is None:
        existing_path = find_existing_filing_path(
            ticker=ticker,
            filing_type=filing_type,
            accession_number=accession_number,
        )
        if existing_path is not None:
            logger.debug("%s: filing already on disk — %s", accession_number, existing_path)
            return existing_path
    else:
        if os.path.exists(local_path):
            logger.debug("%s: filing already at provided path — %s", accession_number, local_path)
            return local_path

    logger.info("%s: downloading %s filing from %s", accession_number, filing_type, url)
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    extension = _infer_extension(url, response.headers.get("Content-Type"))
    if local_path is None:
        output_path = get_filing_path(
            ticker=ticker,
            filing_type=filing_type,
            accession_number=accession_number,
            extension=extension,
        )
        output_path.write_bytes(response.content)
        logger.debug("%s: saved to %s (%d bytes)", accession_number, output_path, len(response.content))
        return output_path
    else:
        output_path = Path(local_path)
        output_path.write_bytes(response.content)
        logger.debug("%s: saved to %s (%d bytes)", accession_number, output_path, len(response.content))
        return output_path


def _empty_download_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": pl.Series([], dtype=pl.String),
            "filing_type": pl.Series([], dtype=pl.String),
            "accession_number": pl.Series([], dtype=pl.String),
            "filing_date": pl.Series([], dtype=pl.String),
            "period_of_report": pl.Series([], dtype=pl.String),
            "url": pl.Series([], dtype=pl.String),
            "local_path": pl.Series([], dtype=pl.String),
        }
    )


def download_filings(
    ticker: str | list[str],
    filing_type: str | list[str] | None = None,
    conn=None,
) -> pl.DataFrame:
    tickers = [ticker] if isinstance(ticker, str) else ticker

    rows: list[dict[str, str]] = []
    for t in tickers:
        filings_df = get_filings_metadata(ticker=t, filing_type=filing_type, conn=conn)
        if filings_df.is_empty():
            continue

        for row in filings_df.iter_rows(named=True):
            output_path = save_filing(
                url=row["url"],
                ticker=row["ticker"],
                filing_type=row["filing_type"],
                accession_number=row["accession_number"],
            )
            rows.append(
                {
                    "ticker": row["ticker"],
                    "filing_type": row["filing_type"],
                    "accession_number": row["accession_number"],
                    "filing_date": str(row["filing_date"]),
                    "period_of_report": row["period_of_report"],
                    "url": row["url"],
                    "local_path": str(output_path),
                }
            )

    if not rows:
        return _empty_download_df()
    return pl.DataFrame(rows)


def read_filing(ticker: str, filing_type: str, accession_number: str) -> str:
    filing_path = find_existing_filing_path(
        ticker=ticker,
        filing_type=filing_type,
        accession_number=accession_number,
    )
    if filing_path is None:
        raise FileNotFoundError(
            f"No local filing found for ticker={ticker}, filing_type={filing_type}, accession_number={accession_number}"
        )

    return filing_path.read_text(encoding="utf-8", errors="replace")


class Filings:
    def __init__(self, conn=None):
        if conn is None:
            self.conn = init_tables()
        else:
            self.conn = conn

    def get_metadata(self, ticker: str, filing_type: str):

        metadata = get_filings_metadata(
            ticker,
            filing_type=filing_type,
            stale_threshold=FILING_STALENESS[filing_type],
            conn=self.conn,
        )
        return metadata


__all__ = [
    "download_filings",
    "find_existing_filing_path",
    "get_filing_path",
    "read_filing",
    "save_filing",
]
