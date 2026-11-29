"""Tests for Task 3 cosine similarity engine."""

import numpy as np

from module_03_semantic_part_similarity.similarity_engine import SimilarityEngine


def _normalized(vectors: list[list[float]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / norms


def test_no_self_match_and_exactly_5_results():
    # 7 synthetic parts
    vecs = _normalized(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.2, 0.0],
            [0.9, 0.4, 0.0],
            [0.8, 0.6, 0.0],
            [0.7, 0.7, 0.0],
            [0.5, 0.8, 0.1],
            [0.0, 0.0, 1.0],
        ]
    )
    ids = [f"A{i}" for i in range(1, 8)]
    descs = [f"Part {i}" for i in range(1, 8)]
    engine = SimilarityEngine(vecs, ids, descs)

    results = engine.find_by_id("A1")
    assert len(results) == 5
    assert all(r["part_id"] != "A1" for r in results)
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
    assert results[0]["part_id"] == "A2"

