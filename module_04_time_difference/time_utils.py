"""Utilities for calculating rounded hour differences between timestamps."""

from datetime import datetime

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"


def _parse_timestamp(value: str, label: str) -> datetime:
    """Parse a timestamp string using TIMESTAMP_FORMAT or raise ValueError."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string in '{TIMESTAMP_FORMAT}' format, got {type(value).__name__}.")
    try:
        return datetime.strptime(value.strip(), TIMESTAMP_FORMAT)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {label} timestamp '{value}'. Expected format: '{TIMESTAMP_FORMAT}' (e.g. '2017/05/13 12:00')."
        ) from exc


def calculate_hour_difference(start: str, end: str) -> int:
    """Return the rounded absolute difference in hours between two timestamps.

    Both timestamps must follow ``%Y/%m/%d %H:%M`` (e.g. ``2022/02/15 00:05``).
    Uses Python's built-in ``round()`` (round-half-to-even / banker's rounding),
    so 0.5 hours rounds to 0 while 1.5 hours rounds to 2.
    """
    start_dt = _parse_timestamp(start, "start")
    end_dt = _parse_timestamp(end, "end")
    hours = abs((end_dt - start_dt).total_seconds()) / 3600.0
    return round(hours)

