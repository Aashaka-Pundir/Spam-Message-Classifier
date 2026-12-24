RUN_TRAINING = False 
if RUN_TRAINING:
    import subprocess
    completed = subprocess.run([sys.executable, str(PROJECT_ROOT / "ml" / "train.py")], cwd=PROJECT_ROOT, check=True, text=True, capture_output=True)
    print(completed.stdout)
else:
    print("Training skipped. Set RUN_TRAINING=True or run `python ml/train.py` from the project root.")
print("The test partition is kept out of cross-validation and hyperparameter search.")
import json
if METRICS_PATH.exists():
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    comparison = pd.DataFrame({name: values["cross_validation"] for name, values in report["models"].items()}).T
    display(comparison[["accuracy", "spam_precision", "spam_recall", "spam_f1", "roc_auc"]].sort_values("spam_f1", ascending=False))
    print("CV selection rule:", report["selection_metric"], "\nSelected model:", report["selected_model"])
    holdout = report["holdout"]
    print("Selected-model holdout metrics (evaluated after selection):", {key: value for key, value in holdout.items() if key != "confusion_matrix"})
    print("Confusion matrix [actual ham, spam] × [predicted ham, spam]:\n", np.array(holdout["confusion_matrix"]))
else:
    print("Evaluation report missing; train first. No evaluation values are fabricated or hardcoded.")
    import joblib

if MODEL_PATH.exists():
    loaded_pipeline = joblib.load(MODEL_PATH)
    sample_text = "Congratulations, you won a prize! Claim it today."
    sample_prediction = int(loaded_pipeline.predict([sample_text])[0])
    print({"sample_prediction": "spam" if sample_prediction == 1 else "ham", "artifact": str(MODEL_PATH)})
    print("The pipeline artifact includes normalization, TF-IDF vocabulary and classifier; metrics/config are in models/metrics.json.")
else:
    loaded_pipeline = None
    print("Model artifact missing; run training before inference. No fallback prediction is used.")
