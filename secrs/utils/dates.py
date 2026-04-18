import datetime as dt


def calc_date_delta(
    start_date: str, end_date: str, date_format: str = "%Y-%m-%d"
) -> dt.timedelta:
    if isinstance(start_date, str):
        start_date = dt.datetime.strptime(start_date, date_format)
    if isinstance(end_date, str):
        end_date = dt.datetime.strptime(end_date, date_format)

    delta = end_date - start_date
    return delta
