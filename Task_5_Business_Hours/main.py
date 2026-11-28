"""CLI demo for Task 5: Business Hours Calculator."""

import argparse
from business_hours import calculate_business_hours


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate rounded business hours (Mon-Fri, 09:00-17:00) between two timestamps."
    )
    parser.add_argument("start", nargs="?", default="2022/02/18 16:00", help="Start timestamp")
    parser.add_argument("end", nargs="?", default="2022/02/21 10:00", help="End timestamp")
    args = parser.parse_args()

    hours = calculate_business_hours(args.start, args.end)
    unit = "hour" if hours == 1 else "hours"
    print(f"Start: {args.start}")
    print(f"End:   {args.end}")
    print(f"Business hours: {hours} {unit}")


if __name__ == "__main__":
    main()

