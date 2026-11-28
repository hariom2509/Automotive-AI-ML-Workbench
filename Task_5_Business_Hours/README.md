# Task 5 — Business Hours Calculator

Expands Task 4 to count only working hours: **Monday–Friday, 09:00–17:00**.

## Design Decisions

- **Format:** `%Y/%m/%d %H:%M` (same as Task 4).
- **Interval overlap per weekday:** For each calendar day from `start` to `end`, if `weekday < 5`, the overlap with `[09:00, 17:00]` is summed (`max(09:00, start)` to `min(17:00, end)`). This handles out-of-hours starts/ends and multi-day/weekend spans uniformly.
- **Reversed timestamps (`end < start`):** Raises `ValueError` to prevent silent argument-order bugs; identical timestamps (`end == start`) return `0`.
- **Rounding:** Uses Python's `round()` (round-half-to-even), matching Task 4.

## Usage

```bash
python Task_5_Business_Hours/main.py "2022/02/18 16:00" "2022/02/21 10:00"
```

## Tests

```bash
pytest Task_5_Business_Hours/tests/
```

