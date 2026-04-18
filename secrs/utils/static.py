import datetime as dt

HEADERS = {
    "User-Agent": "SecLLM/0.1 your-email@example.com",
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json, text/plain, */*",
}


FILING_STALENESS = {
    "default": dt.timedelta(days=365),
    "10-K": dt.timedelta(days=420),
    "10-Q": dt.timedelta(days=90),
}
