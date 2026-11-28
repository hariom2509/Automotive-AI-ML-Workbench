"""Data loading and table merging utilities for Task 2."""

from pathlib import Path
from typing import Any

import pandas as pd

from Task_2_Classification.config import ID_COL


def load_table1(path: str | Path) -> pd.DataFrame:
    """Load table_1.csv (semicolon-separated)."""
    return pd.read_csv(path, sep=";", encoding="utf-8")


def load_table2(path: str | Path) -> pd.DataFrame:
    """Load table_2.csv (semicolon-separated)."""
    return pd.read_csv(path, sep=";", encoding="utf-8")


def merge_tables(
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    on: str = ID_COL,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate (optional) and inner-join table_1 and table_2 on ID."""
    if on not in t1.columns or on not in t2.columns:
        raise ValueError(f"Join key '{on}' must exist in both tables.")

    dup_t1 = int(t1[on].duplicated().sum())
    dup_t2 = int(t2[on].duplicated().sum())

    t1_clean = t1.drop_duplicates(subset=[on]) if deduplicate else t1
    t2_clean = t2.drop_duplicates(subset=[on]) if deduplicate else t2
    merged = pd.merge(t1_clean, t2_clean, on=on, how="inner")

    report = {
        "table_1_rows": int(len(t1)),
        "table_2_rows": int(len(t2)),
        "duplicate_ids_t1": dup_t1,
        "duplicate_ids_t2": dup_t2,
        "unique_t1_rows": int(len(t1_clean)),
        "unique_t2_rows": int(len(t2_clean)),
        "merged_rows": int(len(merged)),
        "row_loss_vs_unique_t1": int(len(t1_clean) - len(merged)),
    }
    return merged, report
