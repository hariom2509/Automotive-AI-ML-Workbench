"""Business-hours calculator counting only weekday hours between 09:00 and 17:00."""

from datetime import datetime, time, timedelta

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"
WORK_START = time(9, 0)
WORK_END = time(17, 0)


def _parse_timestamp(value: str, label: str) -> datetime:
    """Parse a timestamp string using TIMESTAMP_FORMAT or raise ValueError."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string in '{TIMESTAMP_FORMAT}' format, got {type(value).__name__}.")
    try:
        return datetime.strptime(value.strip(), TIMESTAMP_FORMAT)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {label} timestamp '{value}'. Expected format: '{TIMESTAMP_FORMAT}' (e.g. '2022/02/18 16:00')."
        ) from exc


def calculate_business_hours(start: str, end: str) -> int:
    """Return rounded business hours between two ``%Y/%m/%d %H:%M`` timestamps.

    Only Monday–Friday between 09:00 and 17:00 are counted.
    - Equal timestamps (``end == start``) return ``0``.
    - Reversed timestamps (``end < start``) raise ``ValueError``.
    - Uses Python's ``round()`` (round-half-to-even), consistent with Task 4.
    """
    start_dt = _parse_timestamp(start, "start")
    end_dt = _parse_timestamp(end, "end")

    if end_dt < start_dt:
        raise ValueError(f"End timestamp '{end}' must not be earlier than start timestamp '{start}'.")
    if end_dt == start_dt:
        return 0

    total_seconds = 0.0
    current_date = start_dt.date()
    end_date = end_dt.date()

    while current_date <= end_date:
        if current_date.weekday() < 5:  # Monday (0) through Friday (4)
            day_start = max(datetime.combine(current_date, WORK_START), start_dt)
            day_end = min(datetime.combine(current_date, WORK_END), end_dt)
            if day_end > day_start:
                total_seconds += (day_end - day_start).total_seconds()
        current_date += timedelta(days=1)

    return round(total_seconds / 3600.0)

