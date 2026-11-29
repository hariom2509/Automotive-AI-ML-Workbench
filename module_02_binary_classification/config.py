"""Configuration constants for Task 2: Binary Classification."""

from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK_DIR / "data"
TABLE_1_PATH = DATA_DIR / "table_1.csv"
TABLE_2_PATH = DATA_DIR / "table_2.csv"
MODELS_DIR = TASK_DIR / "models"
RESULTS_DIR = TASK_DIR / "results"

RANDOM_SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5
ID_COL = "ID"
TARGET_COL = "Type"

NUMERIC_COLS = ["UKL", "CDx", "NKJUD", "LPI", "TRE", "OIN", "POUG"]
CATEGORICAL_COLS = [
    "GJAH",
    "ZIK",
    "HUI",
    "ERZ",
    "BJZHD",
    "BJKG",
    "ZUB",
    "VOL",
    "UIO",
    "VBNM",
]

