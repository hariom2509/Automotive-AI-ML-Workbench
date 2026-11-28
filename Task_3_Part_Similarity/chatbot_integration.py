"""Integration bridge between Task 3 SimilarityEngine and Task 1 Chatbot."""

import re

from Task_3_Part_Similarity.config import DATA_PATH
from Task_3_Part_Similarity.data_loader import load_parts
from Task_3_Part_Similarity.embedding_engine import EmbeddingEngine
from Task_3_Part_Similarity.preprocessing import split_indexed_and_missing
from Task_3_Part_Similarity.similarity_engine import SimilarityEngine

_PART_ID_RE = re.compile(r"\b([A-Za-z]\d+)\b")


class PartsSimilarityTool:
    """Deterministic part-similarity lookup tool for the Task 1 chatbot."""

    def __init__(self, engine: SimilarityEngine, missing_ids: set[str] | None = None):
        self.engine = engine
        self.missing_ids = {pid.upper() for pid in (missing_ids or set())}

    def handle_query(self, user_message: str) -> str | None:
        """Detect a part ID in ``user_message`` and return a formatted markdown table.

        Returns ``None`` if no known part ID is present so the normal LLM path runs.
        """
        for match in _PART_ID_RE.finditer(user_message):
            candidate = match.group(1).upper()
            if candidate in self.engine.id_to_idx:
                results = self.engine.find_by_id(candidate)
                return self.format_results(candidate, results)
            if candidate in self.missing_ids:
                return (
                    f"Part **{candidate}** exists in `Parts.csv`, but its `DESCRIPTION` is empty, "
                    "so no similarity alternatives can be computed."
                )
        return None

    def format_results(self, original_id: str, results: list[dict]) -> str:
        """Format top-K similarity matches as a markdown table."""
        orig_desc = self.engine.descriptions[self.engine.id_to_idx[original_id.upper()]]
        lines = [
            f"### Top {len(results)} Similar Parts for **{original_id}**",
            f"> **Description:** {orig_desc}",
            "",
            "| Rank | Part ID | Description | Similarity Score |",
            "|---:|---|---|---:|",
        ]
        for item in results:
            desc = str(item["description"]).replace("|", "\\|")
            lines.append(
                f"| {item['rank']} | {item['part_id']} | {desc} | {item['score']:.4f} |"
            )
        return "\n".join(lines)


def load_default_parts_tool() -> PartsSimilarityTool:
    """Build a ready-to-use PartsSimilarityTool from the default Parts.csv dataset."""
    df = load_parts(DATA_PATH)
    indexed_df, missing_df = split_indexed_and_missing(df)
    embedder = EmbeddingEngine()
    embeddings = embedder.encode(indexed_df["clean_description"].tolist(), show_progress=False)
    engine = SimilarityEngine(
        embeddings=embeddings,
        ids=indexed_df["ID"].astype(str).tolist(),
        descriptions=indexed_df["DESCRIPTION"].astype(str).tolist(),
    )
    missing_ids = set(missing_df["ID"].astype(str).tolist())
    return PartsSimilarityTool(engine=engine, missing_ids=missing_ids)
