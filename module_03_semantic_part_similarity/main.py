"""CLI entrypoint for Task 3: EDA, embedding, similarity search, and CSV export."""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module_03_semantic_part_similarity.config import ALTERNATIVES_CSV, DATA_PATH, EDA_SUMMARY_JSON, RESULTS_DIR
from module_03_semantic_part_similarity.data_loader import analyze_parts, load_parts
from module_03_semantic_part_similarity.embedding_engine import EmbeddingEngine
from module_03_semantic_part_similarity.preprocessing import split_indexed_and_missing
from module_03_semantic_part_similarity.similarity_engine import SimilarityEngine


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_parts(DATA_PATH)
    eda = analyze_parts(df)
    print("=== Parts.csv Descriptive Analysis ===")
    print(json.dumps(eda, indent=2))
    EDA_SUMMARY_JSON.write_text(json.dumps(eda, indent=2), encoding="utf-8")

    indexed_df, missing_df = split_indexed_and_missing(df)
    print(
        f"\nIndexed parts: {len(indexed_df)} | Excluded (empty DESCRIPTION): {len(missing_df)}"
    )

    embedder = EmbeddingEngine()
    embeddings = embedder.encode(indexed_df["clean_description"].tolist(), show_progress=False)

    engine = SimilarityEngine(
        embeddings=embeddings,
        ids=indexed_df["ID"].astype(str).tolist(),
        descriptions=indexed_df["DESCRIPTION"].astype(str).tolist(),
    )
    results_df = engine.build_results_df(missing_ids=missing_df["ID"].astype(str).tolist())
    results_df.to_csv(ALTERNATIVES_CSV, index=False)
    print(f"Saved {len(results_df)} rows to {ALTERNATIVES_CSV}")


if __name__ == "__main__":
    main()

