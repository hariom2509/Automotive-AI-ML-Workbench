"""Exact cosine-similarity search engine for part embeddings."""

import numpy as np
import pandas as pd

from module_03_semantic_part_similarity.config import TOP_K


class SimilarityEngine:
    """Computes top-K nearest neighbors using L2-normalized embeddings."""

    def __init__(self, embeddings: np.ndarray, ids: list[str], descriptions: list[str]):
        if len(ids) != len(descriptions) or len(ids) != len(embeddings):
            raise ValueError("embeddings, ids, and descriptions must have the same length.")
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.ids = list(ids)
        self.descriptions = list(descriptions)
        self.id_to_idx = {pid.upper(): idx for idx, pid in enumerate(self.ids)}

    def find_top5(self, query_idx: int, top_k: int = TOP_K) -> list[dict]:
        """Return top-K most similar parts for row ``query_idx``, excluding self."""
        if query_idx < 0 or query_idx >= len(self.ids):
            raise IndexError(f"query_idx {query_idx} out of range for {len(self.ids)} parts.")

        scores = np.dot(self.embeddings, self.embeddings[query_idx])
        scores[query_idx] = -np.inf  # Exclude self-match

        k = min(top_k, len(self.ids) - 1)
        top_indices = np.argsort(scores)[::-1][:k]

        orig_desc = self.descriptions[query_idx].strip().lower()
        return [
            {
                "rank": rank,
                "part_id": self.ids[idx],
                "description": self.descriptions[idx],
                "score": round(float(scores[idx]), 4),
                "match_type": (
                    "exact_description"
                    if self.descriptions[idx].strip().lower() == orig_desc
                    else "semantic"
                ),
            }
            for rank, idx in enumerate(top_indices, start=1)
        ]

    def find_by_id(self, part_id: str, top_k: int = TOP_K) -> list[dict]:
        """Look up ``part_id`` and return its top-K most similar parts."""
        key = part_id.strip().upper()
        if key not in self.id_to_idx:
            raise KeyError(f"Part ID '{part_id}' not found in similarity index.")
        return self.find_top5(self.id_to_idx[key], top_k=top_k)

    def build_results_df(
        self,
        missing_ids: list[str] | None = None,
        top_k: int = TOP_K,
    ) -> pd.DataFrame:
        """Build a flat DataFrame of top-K alternatives for all parts."""
        rows = []
        for idx, orig_id in enumerate(self.ids):
            orig_desc = self.descriptions[idx]
            for match in self.find_top5(idx, top_k=top_k):
                rows.append(
                    {
                        "original_id": orig_id,
                        "original_description": orig_desc,
                        "rank": match["rank"],
                        "alternative_id": match["part_id"],
                        "alternative_description": match["description"],
                        "similarity_score": match["score"],
                        "match_type": match["match_type"],
                    }
                )

        for mid in missing_ids or []:
            rows.append(
                {
                    "original_id": mid,
                    "original_description": "NO_DESCRIPTION",
                    "rank": None,
                    "alternative_id": "NO_DESCRIPTION",
                    "alternative_description": "Excluded from index: empty DESCRIPTION",
                    "similarity_score": None,
                    "match_type": "NO_DESCRIPTION",
                }
            )

        return pd.DataFrame(rows)

