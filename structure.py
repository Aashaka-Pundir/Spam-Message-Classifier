from pathlib import Path
import logging, os, random
import numpy as np

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "ml").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
for folder in ("frontend", "backend", "ml", "datasets", "models", "notebooks", "tests", "documentation"):
    (PROJECT_ROOT / folder).mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
DATA_PATH = PROJECT_ROOT / "datasets" / "SMSSpamCollection"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
MODEL_PATH = PROJECT_ROOT / "models" / "spam_classifier.joblib"
print(f"Project root: {PROJECT_ROOT}\nSeed: {SEED}\nRaw text retention: {os.getenv('STORE_MESSAGE_CONTENT', 'false')}")
