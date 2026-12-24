from __future__ import annotations
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
MODEL_DIR = ROOT / "models"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

# Ensure serialized preprocessing is importable from both training and Flask.
sys.path.insert(0, str(ROOT))
from backend.text_processing import normalize_batch  # noqa: E402


def load_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    text_file = DATA_DIR / "SMSSpamCollection"
    if not text_file.exists():
        archive = DATA_DIR / "sms-spam-collection.zip"
        urllib.request.urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as zipped:
            member = next(name for name in zipped.namelist() if name.endswith("SMSSpamCollection"))
            zipped.extract(member, DATA_DIR)
            extracted = DATA_DIR / member
            if extracted != text_file:
                extracted.replace(text_file)
        archive.unlink(missing_ok=True)
    frame = pd.read_csv(text_file, sep="\t", header=None, names=["label", "message"], encoding="utf-8")
    frame = frame.dropna().drop_duplicates(subset="message")
    frame["label"] = frame["label"].map({"ham": 0, "spam": 1})
    return frame.dropna(subset=["label"]).astype({"label": int})


def pipeline_for(estimator, *, remove_stopwords: bool) -> Pipeline:
    return Pipeline([
        ("normalize", FunctionTransformer(normalize_batch, validate=False)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  stop_words="english" if remove_stopwords else None,
                                  sublinear_tf=True, max_features=80_000)),
        ("model", estimator),
    ])


def score_model(model, x_test, y_test) -> dict:
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else None
    if probabilities is None and hasattr(model, "decision_function"):
        from sklearn.preprocessing import MinMaxScaler
        probabilities = MinMaxScaler().fit_transform(model.decision_function(x_test).reshape(-1, 1)).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision_spam": float(precision_score(y_test, predicted, zero_division=0)),
        "recall_spam": float(recall_score(y_test, predicted, zero_division=0)),
        "f1_spam": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)) if probabilities is not None else None,
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
    }


def select_cv_candidate(cv_results: dict) -> int:
    """Choose a parameter set using only training-fold spam precision/recall."""
    composite = (0.55 * cv_results["mean_test_spam_recall"] +
                 0.45 * cv_results["mean_test_spam_precision"])
    f1 = cv_results["mean_test_spam_f1"]
    return int(max(range(len(composite)), key=lambda index: (composite[index], f1[index])))


def main() -> None:
    frame = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        frame["message"], frame["label"], test_size=0.2, random_state=42,
        stratify=frame["label"],
    )
    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                                   class_weight="balanced_subsample", n_jobs=-1,
                                                   random_state=42),
    }
    parameter_grids = {
        "Multinomial Naive Bayes": {"model__alpha": [0.5, 1.0]},
        "Logistic Regression": {"model__C": [0.5, 1.0, 2.0]},
        "Linear SVM": {"model__estimator__C": [0.5, 1.0]},
        "Random Forest": {"model__min_samples_leaf": [1, 2]},
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "spam_precision": make_scorer(precision_score, zero_division=0),
        "spam_recall": make_scorer(recall_score, zero_division=0),
        "spam_f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }
    results = {}
    fitted = {}
    for stopwords in (False, True):
        for name, estimator in candidates.items():
            key = f"{name} | stopwords={'on' if stopwords else 'off'}"
            pipeline = pipeline_for(estimator, remove_stopwords=stopwords)
            # Keep validation folds inside training data; test split is touched only for final evaluation.
            search = GridSearchCV(pipeline, parameter_grids[name], cv=cv,
                                  scoring=scoring, n_jobs=-1, refit=select_cv_candidate)
            search.fit(x_train, y_train)
            fitted[key] = search.best_estimator_
            results[key] = {
                "cross_validation": {
                    metric: float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
                    for metric in scoring
                },
                "best_params": search.best_params_,
            }

    # Select only from CV folds; the test split is not consulted until this choice is fixed.
    best_name = max(results, key=lambda key: (
        0.55 * results[key]["cross_validation"]["spam_recall"] +
        0.45 * results[key]["cross_validation"]["spam_precision"],
        results[key]["cross_validation"]["spam_f1"],
    ))
    holdout = score_model(fitted[best_name], x_test, y_test)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_DIR / "spam_classifier.joblib")
    report = {
        "dataset": "UCI SMS Spam Collection",
        "source": DATA_URL,
        "rows": int(len(frame)),
        "class_distribution": {"ham": int((frame.label == 0).sum()), "spam": int((frame.label == 1).sum())},
        "split": {"test_size": 0.2, "random_state": 42, "stratified": True},
        "cross_validation": {"folds": 5, "seed": 42},
        "selection_metric": "training CV only: 0.55 * spam recall + 0.45 * spam precision, tie-break by spam F1",
        "selected_model": best_name,
        "holdout": holdout,
        "models": results,
        "test_note": "Only the CV-selected model was evaluated on this untouched holdout split; subcategories are heuristic and not trained labels.",
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_model": best_name, "holdout_metrics": holdout}, indent=2))


if __name__ == "__main__":
    main()
