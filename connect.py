from __future__ import annotations
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from backend.text_processing import calculate_risk, experimental_category, highlight_spans, inspect_message
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("SPAM_MODEL_PATH", ROOT / "models" / "spam_classifier.joblib"))
METRICS_PATH = Path(os.getenv("SPAM_METRICS_PATH", ROOT / "models" / "metrics.json"))
DB_PATH = Path(os.getenv("SPAM_DB_PATH", ROOT / "backend" / "spam_history.sqlite3"))
MAX_MESSAGE_LENGTH = 5_000


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(test_config or {})
    CORS(app, resources={r"/*": {"origins": app.config.get("CORS_ORIGINS", "*")}})
    db_path = Path(app.config.get("DB_PATH", DB_PATH))
    model_path = Path(app.config.get("MODEL_PATH", MODEL_PATH))
    metrics_path = Path(app.config.get("METRICS_PATH", METRICS_PATH))
    store_content = bool(app.config.get("STORE_MESSAGE_CONTENT", os.getenv("STORE_MESSAGE_CONTENT", "false").lower() == "true"))

    def connect() -> sqlite3.Connection:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize_database() -> None:
        with connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    label TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    risk_score INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    message_content TEXT
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL REFERENCES predictions(id),
                    value TEXT NOT NULL CHECK(value IN ('correct', 'incorrect', 'not_sure')),
                    created_at TEXT NOT NULL
                );
            """)

    initialize_database()

    def load_model():
        if not model_path.exists():
            return None
        try:
            return joblib.load(model_path)
        except (OSError, ValueError, EOFError):
            app.logger.exception("Unable to load model artifact")
            return None

    pipeline = load_model()

    def model_explanation(message: str, vector) -> list[dict]:
        if pipeline is None:
            return []
        try:
            vectorizer = pipeline.named_steps["tfidf"]
            estimator = pipeline.named_steps["model"]
            if hasattr(estimator, "calibrated_classifiers_"):
                fitted = estimator.calibrated_classifiers_[0].estimator
            else:
                fitted = estimator
            if hasattr(fitted, "coef_"):
                weights = np.asarray(fitted.coef_).reshape(-1)
            elif hasattr(fitted, "feature_log_prob_"):
                logs = np.asarray(fitted.feature_log_prob_)
                weights = logs[1] - logs[0]
            else:
                return []
            indices = vector.indices
            values = vector.data
            contributions = [(vectorizer.get_feature_names_out()[index], float(value * weights[index]))
                             for index, value in zip(indices, values)]
            return [{"term": term, "contribution": round(contribution, 4)}
                    for term, contribution in sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:6]]
        except (AttributeError, IndexError, KeyError, ValueError):
            app.logger.debug("Feature explanations unavailable for this estimator", exc_info=True)
            return []

    def analyze_message(message: str) -> dict:
        if pipeline is None:
            raise RuntimeError("The trained model is not available. Run the ML training script first.")
        prediction = int(pipeline.predict([message])[0])
        probability = pipeline.predict_proba([message])[0]
        classes = list(pipeline.classes_)
        spam_confidence = float(probability[classes.index(1)])
        predicted_confidence = float(probability[classes.index(prediction)])
        binary_label = "Spam" if prediction == 1 else "Ham"
        category, experimental = experimental_category(message, prediction == 1)
        indicators = inspect_message(message)
        risk_score, risk_level = calculate_risk(spam_confidence, indicators["rule_score"])
        normalized = pipeline.named_steps["normalize"].transform([message])
        vector = pipeline.named_steps["tfidf"].transform(normalized)
        features = model_explanation(message, vector)
        suspicious = indicators["indicators"]
        for feature in features:
            if feature["contribution"] > 0 and not any(item.get("value") == feature["term"] for item in suspicious):
                suspicious.append({"type": "model_feature", "value": feature["term"],
                                   "reason": "This term increased the model's spam score."})
        return {
            "label": binary_label,
            "category": category,
            "category_experimental": experimental,
            "confidence": round(predicted_confidence, 4),
            "spam_probability": round(spam_confidence, 4),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "indicators": suspicious,
            "highlighted_spans": highlight_spans(message, suspicious),
            "urls": indicators["urls"],
            "influential_features": features,
            "explanation": ("The message contains patterns associated with spam; inspect links and requests independently."
                            if prediction else "The trained model found this message more similar to legitimate examples."),
            "safety_action": ("Do not click links or share credentials/verification codes. Verify the sender through an official channel."
                              if risk_score >= 30 else "No strong spam signals were detected. Still verify unexpected requests through a trusted channel."),
            "model": "TF-IDF + " + type(pipeline.named_steps["model"]).__name__,
        }

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": pipeline is not None, "message_storage": store_content})

    @app.post("/predict")
    @app.post("/analyze")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        message = body.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "A non-empty message string is required."}), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify({"error": f"Message must be at most {MAX_MESSAGE_LENGTH} characters."}), 413
        try:
            result = analyze_message(message.strip())
        except RuntimeError as error:
            return jsonify({"error": str(error)}), 503
        created_at = datetime.now(timezone.utc).isoformat()
        with connect() as connection:
            cursor = connection.execute(
                "INSERT INTO predictions (created_at,label,category,confidence,risk_score,risk_level,message_content) VALUES (?,?,?,?,?,?,?)",
                (created_at, result["label"], result["category"], result["confidence"], result["risk_score"],
                 result["risk_level"], message.strip() if store_content else None),
            )
            result["id"] = cursor.lastrowid
        result["created_at"] = created_at
        return jsonify(result)

    @app.get("/history")
    def history():
        try:
            limit = max(1, min(100, int(request.args.get("limit", "20"))))
        except ValueError:
            return jsonify({"error": "limit must be an integer."}), 400
        with connect() as connection:
            rows = connection.execute("SELECT id,created_at,label,category,confidence,risk_score,risk_level FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return jsonify([dict(row) for row in rows])

    @app.get("/analytics")
    def analytics():
        with connect() as connection:
            rows = connection.execute("SELECT label, confidence, risk_level FROM predictions").fetchall()
        total = len(rows)
        spam = sum(row["label"] == "Spam" for row in rows)
        ham = total - spam
        average = sum(row["confidence"] for row in rows) / total if total else 0
        levels = {level: sum(row["risk_level"] == level for row in rows) for level in ("Low Risk", "Medium Risk", "High Risk")}
        return jsonify({"total": total, "spam": spam, "ham": ham,
                        "average_confidence": round(average, 4), "risk_distribution": levels})

    @app.get("/model-metrics")
    def model_metrics():
        if not metrics_path.exists():
            return jsonify({"error": "Model metrics are not available. Train the model first."}), 404
        try:
            return jsonify(json.loads(metrics_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return jsonify({"error": "Model metrics could not be read."}), 500

    @app.post("/feedback")
    def feedback():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        prediction_id, value = body.get("prediction_id"), body.get("value")
        if (not isinstance(prediction_id, int) or isinstance(prediction_id, bool) or
            value not in {"correct", "incorrect", "not_sure"}):
            return jsonify({"error": "Provide prediction_id and value: correct, incorrect, or not_sure."}), 400
        with connect() as connection:
            exists = connection.execute("SELECT 1 FROM predictions WHERE id=?", (prediction_id,)).fetchone()
            if not exists:
                return jsonify({"error": "Prediction not found."}), 404
            connection.execute("INSERT INTO feedback (prediction_id,value,created_at) VALUES (?,?,?)",
                               (prediction_id, value, datetime.now(timezone.utc).isoformat()))
        return jsonify({"status": "recorded", "used_for_training": False}), 201

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
