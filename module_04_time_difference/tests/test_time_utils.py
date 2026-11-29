"""Unit tests for Task 4: calculate_hour_difference."""

import pytest

from module_04_time_difference.time_utils import calculate_hour_difference


def test_same_day_55_minutes_rounds_to_1():
    assert calculate_hour_difference("2022/02/15 00:05", "2022/02/15 01:00") == 1


def test_same_day_exact_2_hours():
    assert calculate_hour_difference("2022/02/15 10:00", "2022/02/15 12:00") == 2


def test_same_day_half_hour_bankers_rounding():
    # Python round() uses round-half-to-even: 0.5 -> 0, 1.5 -> 2
    assert calculate_hour_difference("2022/02/15 00:00", "2022/02/15 00:30") == 0
    assert calculate_hour_difference("2022/02/15 00:00", "2022/02/15 01:30") == 2


def test_across_midnight():
    assert calculate_hour_difference("2022/02/15 23:00", "2022/02/16 01:00") == 2


def test_across_multiple_days():
    assert calculate_hour_difference("2022/02/15 10:00", "2022/02/17 10:00") == 48


def test_reverse_timestamps_returns_positive():
    assert calculate_hour_difference("2022/02/15 01:00", "2022/02/15 00:05") == 1


def test_invalid_format_raises_value_error():
    with pytest.raises(ValueError):
        calculate_hour_difference("2022-02-15 00:05", "2022/02/15 01:00")
    with pytest.raises(ValueError):
        calculate_hour_difference("not-a-date", "2022/02/15 01:00")


def test_same_timestamp_returns_zero():
    assert calculate_hour_difference("2022/02/15 12:00", "2022/02/15 12:00") == 0

