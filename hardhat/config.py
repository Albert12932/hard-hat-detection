import os
from pathlib import Path


CLASSES = {"head": 0, "helmet": 1}
SEED = 42
DATA = Path(os.getenv("PROJECT_DATA", "data")).resolve()
RUNS = Path(os.getenv("PROJECT_RUNS", "runs")).resolve()
DATASET = DATA / "yolo" / "dataset.yaml"
