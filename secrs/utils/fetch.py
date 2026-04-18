from __future__ import annotations

import logging
import time

import requests
import polars as pl

from .static import HEADERS

logger = logging.getLogger(__name__)


def _get_with_retry(url: str, headers: dict, max_retries: int = 3) -> requests.Response:
    """GET with exponential backoff retry on 429 and 5xx responses.

    Retries up to ``max_retries`` times. On 429, respects the ``Retry-After``
    header if present. On other 4xx errors, fails immediately without retry.
    """
    backoff = 1.0
    response = None
    for attempt in range(max_retries):
        response = requests.get(url, headers=headers, timeout=30)
        if response.ok:
            return response
        if response.status_code == 429:
            wait = float(response.headers.get("Retry-After", backoff))
            logger.warning("429 rate-limited by %s — retrying in %.1fs (attempt %d/%d)",
                           url, wait, attempt + 1, max_retries)
            time.sleep(wait)
        elif response.status_code >= 500:
            logger.warning("%d from %s — retrying in %.1fs (attempt %d/%d)",
                           response.status_code, url, backoff, attempt + 1, max_retries)
            time.sleep(backoff)
        else:
            # 4xx other than 429 — don't retry
            break
        backoff *= 2
    response.raise_for_status()
    return response  # unreachable; satisfies type checkers


def fetch_company_facts(cik: str, headers: dict = None) -> dict:
    """Fetch raw XBRL company facts JSON from SEC EDGAR."""
    if headers is None:
        headers = HEADERS
    cik_padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"
    logger.info("fetching XBRL company facts for CIK %s", cik_padded)
    response = _get_with_retry(url, headers)
    return response.json()


def fetch_xbrl_statement(
    ticker: str,
    concepts: list[str],
    statement_name: str,
    cik: str,
    accession_numbers: str | list[str] | None = None,
    filing_type: str | list[str] | None = None,
) -> pl.DataFrame:
    """Fetch XBRL financial statement data from SEC EDGAR for a given concept list.

    This is the shared core used by ``fetch_xbrl_income_statement``,
    ``fetch_xbrl_balance_sheet``, and ``fetch_xbrl_cash_flow``.  Callers pass
    their own concept list and statement name; everything else is identical.

    Args:
        ticker:            Stock ticker (stored as-is in the result).
        concepts:          Ordered list of us-gaap XBRL concept names to fetch.
        statement_name:    Value written to the ``statement_name`` column
                           (e.g. ``"income_statement"``, ``"balance_sheet"``).
        cik:               10-digit CIK string (already resolved by the caller).
        accession_numbers: Filter to one or more specific accession numbers.
                           When provided the ``filing_type`` filter is ignored
                           because accession numbers already identify filings.
        filing_type:       Filter to one or more form types (e.g. ``"10-K"``).
                           Only applied when ``accession_numbers`` is ``None``.

    Returns:
        Long-format DataFrame with columns:
        ticker, filing_type, accession_number, statement_name, concept, label,
        value, period_end, period_start, unit, fiscal_period.
    """
    logger.info("%s: fetching XBRL %s (%d concept(s))", ticker.upper(), statement_name, len(concepts))
    facts = fetch_company_facts(cik)
    us_gaap: dict = facts.get("facts", {}).get("us-gaap", {})

    # Normalise filters to sets for O(1) lookup.
    accn_filter: set[str] | None = None
    if accession_numbers is not None:
        accn_filter = (
            {accession_numbers}
            if isinstance(accession_numbers, str)
            else set(accession_numbers)
        )

    # Only apply form filter when no accession numbers are given — combining
    # both with AND logic silently drops entries when the XBRL-recorded form
    # doesn't match the caller's filing_type argument.
    form_filter: set[str] | None = None
    if filing_type is not None and accn_filter is None:
        form_filter = (
            {filing_type.upper()}
            if isinstance(filing_type, str)
            else {ft.upper() for ft in filing_type}
        )

    rows: list[dict] = []
    for concept in concepts:
        concept_data = us_gaap.get(concept)
        if concept_data is None:
            continue

        label: str = concept_data.get("label", concept)

        for unit_key, entries in concept_data.get("units", {}).items():
            for entry in entries:
                accn: str = entry.get("accn", "")
                form: str = entry.get("form", "")

                if accn_filter is not None and accn not in accn_filter:
                    continue
                if form_filter is not None and form.upper() not in form_filter:
                    continue

                end = entry.get("end")
                val = entry.get("val")

                if end is None or val is None:
                    continue

                rows.append(
                    {
                        "ticker": ticker.upper(),
                        "filing_type": form,
                        "accession_number": accn,
                        "statement_name": statement_name,
                        "concept": concept,
                        "label": label,
                        "value": float(val),
                        "period_end": end,
                        "period_start": entry.get("start"),
                        "unit": unit_key,
                        "fiscal_period": entry.get("fp", ""),
                    }
                )

    if not rows:
        logger.debug("%s: no XBRL rows matched for %s", ticker.upper(), statement_name)
        return pl.DataFrame()

    logger.debug("%s: extracted %d XBRL row(s) for %s", ticker.upper(), len(rows), statement_name)
    return pl.DataFrame(rows)
