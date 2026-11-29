"""Integration bridge between Task 3 SimilarityEngine and Task 1 Chatbot."""

import re

from module_03_semantic_part_similarity.config import DATA_PATH
from module_03_semantic_part_similarity.data_loader import load_parts
from module_03_semantic_part_similarity.embedding_engine import EmbeddingEngine
from module_03_semantic_part_similarity.preprocessing import split_indexed_and_missing
from module_03_semantic_part_similarity.similarity_engine import SimilarityEngine

_PART_ID_RE = re.compile(r"\b([A-Za-z]\d+)\b")
_SIMILARITY_INTENT_RE = re.compile(
    r"\b(similar|alternative|alternatives|replace|replacement|substitute|equivalent|match|compare|like)\b",
    re.IGNORECASE,
)


class PartsSimilarityTool:
    """Deterministic part-similarity lookup tool for the Task 1 chatbot."""

    def __init__(self, engine: SimilarityEngine, missing_ids: set[str] | None = None):
        self.engine = engine
        self.missing_ids = {pid.upper() for pid in (missing_ids or set())}

    @staticmethod
    def _has_similarity_intent(user_message: str, matched_id: str) -> bool:
        """Return True if the user is asking for alternatives or typed a bare part ID."""
        stripped = user_message.strip()
        if stripped.upper() == matched_id:
            return True
        return bool(_SIMILARITY_INTENT_RE.search(stripped))

    def handle_query(self, user_message: str) -> str | None:
        """Detect a part-similarity request and return a formatted markdown table.

        Only triggers when the user asks for similar/alternative parts (or enters a bare
        part ID), so general questions mentioning a part ID still route to the LLM.
        """
        for match in _PART_ID_RE.finditer(user_message):
            candidate = match.group(1).upper()
            if not self._has_similarity_intent(user_message, candidate):
                continue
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
            "| Rank | Part ID | Description | Match Type | Similarity Score |",
            "|---:|---|---|---|---|",
        ]
        for item in results:
            desc = str(item["description"]).replace("|", "\\|")
            match_label = "Exact Description" if item.get("match_type") == "exact_description" else "Semantic"
            lines.append(
                f"| {item['rank']} | {item['part_id']} | {desc} | {match_label} | {item['score']:.4f} |"
            )
        lines.append("")
        lines.append(
            "> *Note: Rankings reflect semantic text similarity of `DESCRIPTION` only and do not "
            "guarantee electrical, mechanical, or dimensional compatibility. Verify datasheets before substitution.*"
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

