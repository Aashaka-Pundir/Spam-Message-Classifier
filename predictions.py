from backend.text_processing import highlight_spans, inspect_message

def linear_feature_contributions(pipeline, message, limit=8):
    """Return signed TF-IDF × coefficient terms if the trained model is linear."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "calibrated_classifiers_"):
        estimator = estimator.calibrated_classifiers_[0].estimator
    if not hasattr(estimator, "coef_"):
        return []
    normalized = pipeline.named_steps["normalize"].transform([message])
    sparse_vector = pipeline.named_steps["tfidf"].transform(normalized)
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    contributions = sparse_vector.multiply(estimator.coef_).toarray().ravel()
    active = np.flatnonzero(sparse_vector.toarray().ravel())
    return sorted(((names[i], float(contributions[i])) for i in active), key=lambda item: abs(item[1]), reverse=True)[:limit]

explain_example = "URGENT: click this link"
print("Original-message highlights:", highlight_spans(explain_example, inspect_message(explain_example)["indicators"]))
if loaded_pipeline is not None:
    print("Linear model features:", linear_feature_contributions(loaded_pipeline, sample_text))
print("Feature influence is not causal proof. Original-text highlights map matched terms back to source offsets; model-token feature contributions are shown when the selected estimator supports them.")
from backend.text_processing import inspect_message

def assess_risk(message, spam_probability):
    signals = inspect_message(message)  # static parsing only; never opens or requests a URL
    score = int(round(0.65 * float(spam_probability) * 100 + 0.35 * signals["rule_score"]))
    score = max(0, min(100, score))
    band = "Low Risk" if score < 30 else "Medium Risk" if score < 65 else "High Risk"
    return {"risk_score": score, "risk_level": band, "signals": signals["indicators"], "urls": signals["urls"]}

example_text = "Urgent: verify your account at https://bit.ly/example"
example_rules = inspect_message(example_text)
print({"rule_score": example_rules["rule_score"], "urls": example_rules["urls"]})
print("Use model spam probability separately from risk score; heuristics cannot establish whether a destination is safe.")
