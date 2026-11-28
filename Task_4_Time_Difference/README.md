# Task 4 — Timestamp Hour Difference

Calculates the rounded full-hour difference between two timestamps formatted as `YYYY/MM/DD HH:MM`.

## Design & Rounding Convention

- **Format:** `%Y/%m/%d %H:%M` (e.g. `2022/02/15 00:05`).
- **Direction:** Absolute difference (`abs(end - start)`), so reversed timestamps still return a non-negative integer.
- **Rounding:** Uses Python's standard `round()` (round-half-to-even / banker's rounding). For example:
  - `00:05` to `01:00` (55 min = `0.917h`) → `1` hour.
  - `00:00` to `00:30` (30 min = `0.5h`) → `0` hours (rounds to nearest even integer).
  - `00:00` to `01:30` (90 min = `1.5h`) → `2` hours (rounds to nearest even integer).
- **Validation:** Raises `ValueError` with a descriptive message if either timestamp is invalid.

## Usage

```bash
python Task_4_Time_Difference/main.py "2022/02/15 00:05" "2022/02/15 01:00"
```

## Tests

```bash
pytest Task_4_Time_Difference/tests/
```
