"""CLI demo for Task 4: Timestamp Hour Difference."""

import argparse
from time_utils import calculate_hour_difference


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate rounded hour difference between two '%Y/%m/%d %H:%M' timestamps."
    )
    parser.add_argument("start", nargs="?", default="2022/02/15 00:05", help="Start timestamp")
    parser.add_argument("end", nargs="?", default="2022/02/15 01:00", help="End timestamp")
    args = parser.parse_args()

    hours = calculate_hour_difference(args.start, args.end)
    unit = "hour" if hours == 1 else "hours"
    print(f"Start: {args.start}")
    print(f"End:   {args.end}")
    print(f"Difference: {hours} {unit}")


if __name__ == "__main__":
    main()

