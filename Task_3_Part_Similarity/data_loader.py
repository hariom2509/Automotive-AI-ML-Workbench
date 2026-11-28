"""Data loading and descriptive analysis for Parts.csv."""

from pathlib import Path
from typing import Any

import pandas as pd


def load_parts(path: str | Path) -> pd.DataFrame:
    """Load Parts.csv (semicolon-separated) into a DataFrame."""
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    if "ID" not in df.columns or "DESCRIPTION" not in df.columns:
        raise ValueError("Parts.csv must contain 'ID' and 'DESCRIPTION' columns.")
    return df


def analyze_parts(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics and data-quality findings for Parts.csv."""
    total_rows = int(len(df))
    total_cols = int(df.shape[1])

    desc_series = df["DESCRIPTION"]
    empty_mask = desc_series.isna() | (desc_series.astype(str).str.strip() == "")
    empty_count = int(empty_mask.sum())
    non_empty = desc_series[~empty_mask].astype(str).str.strip()

    duplicate_desc_count = int(non_empty.duplicated().sum())
    lengths = non_empty.str.len()

    missing_by_col = (
        df.isna().sum().sort_values(ascending=False).head(10).astype(int).to_dict()
    )

    return {
        "total_parts": total_rows,
        "total_columns": total_cols,
        "non_empty_descriptions": int(len(non_empty)),
        "missing_descriptions": empty_count,
        "missing_description_pct": round(100.0 * empty_count / total_rows, 2) if total_rows else 0.0,
        "duplicate_exact_descriptions": duplicate_desc_count,
        "description_length_chars": {
            "min": int(lengths.min()) if len(lengths) else 0,
            "median": float(lengths.median()) if len(lengths) else 0.0,
            "mean": round(float(lengths.mean()), 2) if len(lengths) else 0.0,
            "max": int(lengths.max()) if len(lengths) else 0,
        },
        "top_missing_columns": missing_by_col,
    }

