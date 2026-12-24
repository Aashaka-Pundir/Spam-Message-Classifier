from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from backend.text_processing import normalize_text
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "SMSSpamCollection"
REPORT_PATH = ROOT / "models" / "metrics.json"
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the UCI SMS text and binary ham/spam labels."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset missing: {path}. Run python ml/train.py first.")

    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        dtype=str,
    )
    frame = frame.dropna(subset=["label", "message"])
    frame["label"] = frame["label"].str.strip().str.lower()
    frame["message"] = frame["message"].astype(str).str.strip()
    frame = frame[
        frame["label"].isin(["ham", "spam"])
        & frame["message"].ne("")
    ]
    return frame.drop_duplicates(subset="message").reset_index(drop=True)


def load_report(path: Path = REPORT_PATH) -> dict:
    """Read the generated model-comparison report."""
    if not path.exists():
        raise FileNotFoundError(f"Evaluation report missing: {path}. Run python ml/train.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def model_comparison(report: dict) -> pd.DataFrame:
    """Convert cross-validation model results into a sortable table."""
    rows = {
        name: values["cross_validation"]
        for name, values in report["models"].items()
    }
    if not rows:
        return pd.DataFrame()
    columns = ["accuracy", "spam_precision", "spam_recall", "spam_f1", "roc_auc"]
    frame = pd.DataFrame(rows).T
    return frame[[column for column in columns if column in frame]].sort_values(
        "spam_f1", ascending=False
    )


def linear_feature_contributions(pipeline, message: str, limit: int = 8) -> list[tuple[str, float]]:
    """Return signed TF-IDF feature contributions for a linear estimator."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "calibrated_classifiers_"):
        estimator = estimator.calibrated_classifiers_[0].estimator
    if not hasattr(estimator, "coef_"): 
        return []

    normalized = pipeline.named_steps["normalize"].transform([message])
    sparse_vector = pipeline.named_steps["tfidf"].transform(normalized)
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    dense_vector = sparse_vector.toarray().ravel()
    coefficients = np.asarray(estimator.coef_).reshape(-1)
    contributions = dense_vector * coefficients
    active = np.flatnonzero(dense_vector)
    ranked = sorted(
        ((names[index], float(contributions[index])) for index in active),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    return ranked[:limit]


def adversarial_variants(message: str) -> dict[str, str]:
    """Create diagnostic text mutations for manual robustness checks."""
    return {
        "extra spaces": "   ".join(message.split()),
        "punctuation insertion": message.replace("Claim", "C.l.a.i.m"),
        "number substitution": message.replace("Claim", "Cl41m"),
        "misspelling": message.replace("Urgent", "Urjent"),
        "unicode zero-width": message.replace("Claim", "Cl\u200baim"),
    }


def robustness_rows(pipeline, message: str) -> list[dict]:
    """Compare predictions and normalization across diagnostic transformations."""
    rows = []
    prediction_before = None
    if pipeline is not None:
        prediction_before = int(pipeline.predict([message])[0])

    for name, changed in adversarial_variants(message).items():
        row = {
            "transformation": name,
            "normalized": normalize_text(changed),
            "normalized_same": normalize_text(message) == normalize_text(changed),
        }
        if pipeline is not None:
            row["prediction_before"] = prediction_before
            row["prediction_after"] = int(pipeline.predict([changed])[0])
        rows.append(row)
    return rows


def main() -> None:
    """Print the holdout report persisted by ml/train.py."""
    report = load_report()
    print(json.dumps({
        "selected_model": report["selected_model"],
        "selected_holdout_metrics": report["holdout"],
    }, indent=2))


if __name__ == "__main__":
    main()
