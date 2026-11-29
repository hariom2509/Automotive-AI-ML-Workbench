"""Data loading and table merging utilities for Task 2."""

from pathlib import Path
from typing import Any

import pandas as pd

from module_02_binary_classification.config import ID_COL


def load_table1(path: str | Path) -> pd.DataFrame:
    """Load table_1.csv (semicolon-separated)."""
    return pd.read_csv(path, sep=";", encoding="utf-8")


def load_table2(path: str | Path) -> pd.DataFrame:
    """Load table_2.csv (semicolon-separated)."""
    return pd.read_csv(path, sep=";", encoding="utf-8")


def _find_conflicting_duplicate_ids(df: pd.DataFrame, on: str) -> list[Any]:
    """Return IDs that appear multiple times with differing non-key values."""
    dup_mask = df.duplicated(subset=[on], keep=False)
    if not dup_mask.any():
        return []
    dup_rows = df.loc[dup_mask]
    exact_dup_rows = df.duplicated(keep=False)
    conflicting = dup_rows.loc[~exact_dup_rows.loc[dup_rows.index], on].unique().tolist()
    return conflicting


def merge_tables(
    t1: pd.DataFrame,
    t2: pd.DataFrame,
    on: str = ID_COL,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, deduplicate exact duplicate IDs, and one-to-one inner-join on ID."""
    if on not in t1.columns or on not in t2.columns:
        raise ValueError(f"Join key '{on}' must exist in both tables.")

    conflicts_t1 = _find_conflicting_duplicate_ids(t1, on)
    conflicts_t2 = _find_conflicting_duplicate_ids(t2, on)
    if conflicts_t1 or conflicts_t2:
        raise ValueError(
            f"Conflicting duplicate IDs found (t1={conflicts_t1[:5]}, t2={conflicts_t2[:5]})."
        )

    dup_t1 = int(t1[on].duplicated().sum())
    dup_t2 = int(t2[on].duplicated().sum())

    t1_clean = t1.drop_duplicates(subset=[on]) if deduplicate else t1
    t2_clean = t2.drop_duplicates(subset=[on]) if deduplicate else t2

    ids_t1 = set(t1_clean[on])
    ids_t2 = set(t2_clean[on])
    unmatched_t1 = len(ids_t1 - ids_t2)
    unmatched_t2 = len(ids_t2 - ids_t1)

    merged = pd.merge(t1_clean, t2_clean, on=on, how="inner", validate="one_to_one")

    report = {
        "table_1_rows": int(len(t1)),
        "table_2_rows": int(len(t2)),
        "duplicate_ids_t1": dup_t1,
        "duplicate_ids_t2": dup_t2,
        "conflicting_ids_t1": len(conflicts_t1),
        "conflicting_ids_t2": len(conflicts_t2),
        "unique_t1_rows": int(len(t1_clean)),
        "unique_t2_rows": int(len(t2_clean)),
        "unmatched_ids_t1": int(unmatched_t1),
        "unmatched_ids_t2": int(unmatched_t2),
        "merged_rows": int(len(merged)),
        "row_loss_vs_unique_t1": int(len(t1_clean) - len(merged)),
    }
    return merged, report
