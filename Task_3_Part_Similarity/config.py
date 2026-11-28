"""Configuration constants for Task 3: Semantic Part Similarity."""

from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
DATA_PATH = TASK_DIR / "data" / "Parts.csv"
RESULTS_DIR = TASK_DIR / "results"
ALTERNATIVES_CSV = RESULTS_DIR / "alternatives.csv"
EDA_SUMMARY_JSON = RESULTS_DIR / "eda_summary.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
BATCH_SIZE = 64

