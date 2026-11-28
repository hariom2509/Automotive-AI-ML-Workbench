"""Tests for Task 2 data loading and merging."""

import pandas as pd

from Task_2_Classification.config import TABLE_1_PATH, TABLE_2_PATH
from Task_2_Classification.data_loader import load_table1, load_table2, merge_tables


def test_load_and_merge_no_id_mismatch():
    t1 = load_table1(TABLE_1_PATH)
    t2 = load_table2(TABLE_2_PATH)
    merged, report = merge_tables(t1, t2)

    assert len(t1) == 4070
    assert len(t2) == 4070
    assert report["duplicate_ids_t1"] == 370
    assert report["duplicate_ids_t2"] == 370
    assert report["merged_rows"] == 3700
    assert report["row_loss_vs_unique_t1"] == 0
    assert "Type" in merged.columns


def test_merge_reports_row_loss_on_mismatch():
    t1 = pd.DataFrame({"ID": [1, 2], "UKL": [10, 20]})
    t2 = pd.DataFrame({"ID": [1, 3], "Type": ["y", "n"]})
    merged, report = merge_tables(t1, t2)
    assert len(merged) == 1
    assert report["row_loss_vs_unique_t1"] == 1
