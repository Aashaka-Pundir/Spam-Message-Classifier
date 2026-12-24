from backend.text_processing import calculate_risk, experimental_category, highlight_spans, inspect_message, normalize_text


def test_normalization_handles_zero_width_and_common_url_obfuscation():
    assert normalize_text("HxxP://exa[.]mple.com  S p a m") == "http://exa.mple.com spam"


def test_url_checks_are_local_and_flag_shorteners():
    result = inspect_message("Please review https://bit.ly/offer")
    assert result["urls"][0]["suspicious"] is True
    assert any("shortener" in item["reason"] for item in result["indicators"])


def test_obfuscated_hxxp_links_are_flagged_without_fetching():
    result = inspect_message("Visit hxxp://example.com/login")
    assert len(result["urls"]) == 1
    assert result["urls"][0]["suspicious"] is True


def test_categories_are_explicitly_experimental():
    category, experimental = experimental_category("Your OTP is 1234", True)
    assert category == "OTP and banking-related suspicious messages"
    assert experimental is True


def test_normalization_handles_punctuation_and_common_number_substitution():
    assert normalize_text("C.l.a.i.m your cl41m") == "claim your claim"


def test_risk_score_is_bounded_and_banded_separately():
    assert calculate_risk(0.0, 0) == (0, "Low Risk")
    assert calculate_risk(1.0, 100) == (100, "High Risk")
    score, level = calculate_risk(0.5, 25)
    assert 0 <= score <= 100
    assert level == "Medium Risk"


def test_suspicious_indicators_map_to_original_text_spans():
    message = "URGENT: click this link"
    indicators = inspect_message(message)["indicators"]
    spans = highlight_spans(message, indicators)
    assert [span["text"] for span in spans] == ["URGENT", "click"]
    assert message[spans[0]["start"]:spans[0]["end"]] == "URGENT"
