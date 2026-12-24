import sqlite3

with sqlite3.connect(Path(api_temp.name) / "history.sqlite3") as connection:
    connection.execute("INSERT INTO predictions (created_at,label,category,confidence,risk_score,risk_level,message_content) VALUES (?,?,?,?,?,?,NULL)", ("notebook-test", "Ham", "Normal conversation", 0.9, 5, "Low Risk"))
feedback_response = client.post("/feedback", json={"prediction_id": 1, "value": "not_sure"})
print("Feedback response:", feedback_response.status_code, feedback_response.get_json())
print("Stored feedback rows:", sqlite3.connect(Path(api_temp.name) / "history.sqlite3").execute("SELECT COUNT(*) FROM feedback").fetchone()[0])
print("Raw message content is nullable and defaults off; feedback values are allowlisted and are never fed back into training automatically.")
frontend_root = PROJECT_ROOT / "frontend"
required_frontend_files = [frontend_root / "package.json", frontend_root / "src" / "App.jsx", frontend_root / "src" / "api.js", frontend_root / "src" / "styles.css"]
frontend_status = {path.relative_to(PROJECT_ROOT).as_posix(): path.exists() for path in required_frontend_files}
display(pd.Series(frontend_status, name="present"))
print("The React dashboard includes responsive Overview, Classifier, History, Performance, Explainable AI and About views; VITE_API_URL configures the Flask API.")
import subprocess

RUN_TESTS = False  # Set True to execute the API/normalization test suite from this notebook.
if RUN_TESTS:
    test_run = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_ROOT, text=True, capture_output=True)
    print(test_run.stdout)
    if test_run.returncode:
        print(test_run.stderr)
        raise RuntimeError("Project tests failed; inspect output above.")
else:
    print("To validate locally: `python -m pytest -q`; then `npm install` and `npm run build` in frontend/.")
print("Training: `python ml/train.py` · API: `python -m backend.app` · UI: `cd frontend && npm run dev`.")
print("Deployment is not public-ready by default: add TLS, authentication, rate limiting, CORS allowlisting, monitoring and retention controls.")
