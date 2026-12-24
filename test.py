base_message = "Urgent! Claim your prize now by visiting our website."
mutations = {
    "extra spaces": "   ".join(base_message.split()),
    "punctuation insertion": base_message.replace("Claim", "C.l.a.i.m"),
    "number substitution": base_message.replace("Claim", "Cl41m"),
    "misspelling": base_message.replace("Urgent", "Urjent"),
    "unicode zero-width": base_message.replace("Claim", "Cl\u200baim"),
}
robustness_rows = []
for name, changed in mutations.items():
    normalized = normalize_text(changed)
    row = {"transformation": name, "normalized": normalized}
    if loaded_pipeline is not None:
        row["prediction_before"] = int(loaded_pipeline.predict([base_message])[0])
        row["prediction_after"] = int(loaded_pipeline.predict([changed])[0])
        row["normalized_same"] = normalize_text(base_message) == normalized
    robustness_rows.append(row)
display(pd.DataFrame(robustness_rows))
print("These probes are diagnostic only and never alter the held-out test set; unhandled obfuscations are robustness limitations, not guaranteed detections.")

from backend.app import create_app
import tempfile

api_temp = tempfile.TemporaryDirectory()
api_app = create_app({"TESTING": True, "DB_PATH": Path(api_temp.name) / "history.sqlite3", "MODEL_PATH": MODEL_PATH})
client = api_app.test_client()
print("Flask routes:", sorted(rule.rule for rule in api_app.url_map.iter_rules()))
print("Empty-message validation:", client.post("/analyze", json={"message": " "}).status_code)
print("Oversized-message validation:", client.post("/predict", json={"message": "x" * 5001}).status_code)
print("No message body is logged by these notebook checks. Prediction endpoints return 503 until a trained artifact exists.")
