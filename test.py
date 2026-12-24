from backend.app import create_app


def test_invalid_and_empty_messages_are_rejected(tmp_path):
    app = create_app({"TESTING": True, "DB_PATH": tmp_path / "test.db", "MODEL_PATH": tmp_path / "missing.joblib"})
    client = app.test_client()
    assert client.post("/analyze", json={"message": "  "}).status_code == 400
    assert client.post("/analyze", json={"message": "x" * 5001}).status_code == 413
    assert client.post("/analyze", json=[]).status_code == 400


def test_model_unavailable_has_safe_response(tmp_path):
    app = create_app({"TESTING": True, "DB_PATH": tmp_path / "test.db", "MODEL_PATH": tmp_path / "missing.joblib"})
    response = app.test_client().post("/predict", json={"message": "hello there"})
    assert response.status_code == 503
    assert "train" in response.json["error"].lower()


def test_history_analytics_and_feedback(tmp_path):
    app = create_app({"TESTING": True, "DB_PATH": tmp_path / "test.db", "MODEL_PATH": tmp_path / "missing.joblib"})
    client = app.test_client()
    assert client.get("/history").json == []
    assert client.get("/analytics").json["total"] == 0
    assert client.post("/feedback", json={"prediction_id": 1, "value": "correct"}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": True, "value": "correct"}).status_code == 400
