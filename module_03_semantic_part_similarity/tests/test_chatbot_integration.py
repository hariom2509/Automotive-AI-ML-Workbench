"""Tests for Task 3 chatbot integration tool."""

import numpy as np

from module_03_semantic_part_similarity.chatbot_integration import PartsSimilarityTool
from module_03_semantic_part_similarity.similarity_engine import SimilarityEngine


def test_handle_query_detects_part_id_and_formats_table():
    vecs = np.eye(6, dtype=np.float32)
    ids = [f"A{i}" for i in range(1, 7)]
    descs = [f"Fuse {i}A" for i in range(1, 7)]
    engine = SimilarityEngine(vecs, ids, descs)
    tool = PartsSimilarityTool(engine, missing_ids={"A99"})

    reply = tool.handle_query("Find alternatives for a1 please")
    assert reply is not None
    assert "Top 5 Similar Parts for **A1**" in reply
    assert "| Rank | Part ID | Description | Match Type | Similarity Score |" in reply
    assert "Verify datasheets before substitution" in reply

    # Bare part ID should also trigger lookup
    assert tool.handle_query("A1") is not None

    # General question mentioning a part ID without alternative/similarity intent -> LLM path (None)
    assert tool.handle_query("What does A1 mean in electronics?") is None

    missing_reply = tool.handle_query("What are alternatives for A99?")
    assert missing_reply is not None
    assert "empty" in missing_reply.lower()

    assert tool.handle_query("Hello, how are you?") is None

