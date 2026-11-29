"""Unit tests for Task 5: calculate_business_hours."""

import pytest

from module_05_business_hours.business_hours import calculate_business_hours


def test_friday_evening_to_monday_morning():
    # Fri 2022/02/18 16:00 -> Mon 2022/02/21 10:00 = 1h (Fri) + 1h (Mon) = 2h
    assert calculate_business_hours("2022/02/18 16:00", "2022/02/21 10:00") == 2


def test_same_day_within_business_hours():
    assert calculate_business_hours("2022/02/21 10:00", "2022/02/21 12:00") == 2


def test_same_day_full_business_day():
    assert calculate_business_hours("2022/02/21 09:00", "2022/02/21 17:00") == 8


def test_weekend_only_returns_zero():
    # Sat 2022/02/19 10:00 -> Sun 2022/02/20 15:00
    assert calculate_business_hours("2022/02/19 10:00", "2022/02/20 15:00") == 0


def test_start_before_0900_clamped():
    assert calculate_business_hours("2022/02/21 06:00", "2022/02/21 11:00") == 2


def test_end_after_1700_clamped():
    assert calculate_business_hours("2022/02/21 15:00", "2022/02/21 20:00") == 2


def test_start_after_1700_advances_to_next_weekday():
    assert calculate_business_hours("2022/02/21 18:00", "2022/02/22 10:00") == 1


def test_full_work_week():
    # Mon 2022/02/21 09:00 -> Fri 2022/02/25 17:00 = 5 * 8 = 40h
    assert calculate_business_hours("2022/02/21 09:00", "2022/02/25 17:00") == 40


def test_reverse_timestamps_raises_value_error():
    with pytest.raises(ValueError):
        calculate_business_hours("2022/02/21 12:00", "2022/02/21 10:00")


def test_invalid_format_raises_value_error():
    with pytest.raises(ValueError):
        calculate_business_hours("2022-02-21 09:00", "2022/02/21 17:00")
    with pytest.raises(ValueError):
        calculate_business_hours("2022/02/21 09:00", "bad-timestamp")


def test_fractional_business_hour_intervals():
    # Mon 09:30 -> Mon 11:00 = 1.5h -> round(1.5) == 2 (banker's rounding)
    assert calculate_business_hours("2022/02/21 09:30", "2022/02/21 11:00") == 2
    # Mon 16:30 -> Tue 09:30 = 0.5h + 0.5h = 1.0h -> 1
    assert calculate_business_hours("2022/02/21 16:30", "2022/02/22 09:30") == 1

