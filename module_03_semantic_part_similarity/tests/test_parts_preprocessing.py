"""Tests for Task 3 text preprocessing."""

import numpy as np
import pandas as pd

from module_03_semantic_part_similarity.preprocessing import clean_description, split_indexed_and_missing


def test_clean_empty_and_nan():
    assert clean_description(None) == ""
    assert clean_description(np.nan) == ""
    assert clean_description("   ") == ""


def test_no_spec_stripped():
    raw = "  Fuse 5x20mm   250VAC 1.6A Fast-Acting, "
    cleaned = clean_description(raw)
    assert "5x20mm" in cleaned
    assert "250vac" in cleaned
    assert "1.6a" in cleaned
    assert cleaned == "fuse 5x20mm 250vac 1.6a fast-acting"


def test_split_indexed_and_missing():
    df = pd.DataFrame(
        {
            "ID": ["A1", "A2", "A3"],
            "DESCRIPTION": ["Fuse 1A 250V", None, "  "],
        }
    )
    indexed, missing = split_indexed_and_missing(df)
    assert indexed["ID"].tolist() == ["A1"]
    assert missing["ID"].tolist() == ["A2", "A3"]
