"""Text preprocessing for technical part descriptions."""

import re
from typing import Any

import pandas as pd

_MULTI_SPACE_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[,;:\s]+|[,;:\s]+$")


def clean_description(text: Any) -> str:
    """Normalize a part description while preserving technical units and specs.

    - Returns ``""`` for ``None`` / ``NaN`` / whitespace-only inputs.
    - Collapses repeated whitespace and lowercases text.
    - Preserves voltages (``250vac``), currents (``1.6a``), dimensions (``5x20mm``),
      temperatures, and ratings.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    if pd.isna(text):
        return ""

    cleaned = str(text).strip().lower()
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _EDGE_PUNCT_RE.sub("", cleaned)
    return cleaned


def split_indexed_and_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split parts into indexable rows (non-empty DESCRIPTION) and missing rows."""
    work = df.copy()
    work["clean_description"] = work["DESCRIPTION"].apply(clean_description)
    has_desc = work["clean_description"] != ""
    return work[has_desc].reset_index(drop=True), work[~has_desc].reset_index(drop=True)

