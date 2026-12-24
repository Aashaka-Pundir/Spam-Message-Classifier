from __future__ import annotations
import re
import unicodedata
from urllib.parse import urlparse

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
URL_RE = re.compile(r"(?i)\b(?:https?://|hxxps?://|www\.)[^\s<>]+")
SPACE_RE = re.compile(r"\s+")
SUSPICIOUS_TERMS = {
    "urgent": 12,
    "verify": 14,
    "suspended": 16,
    "password": 12,
    "click": 8,
    "claim": 8,
    "winner": 12,
    "prize": 10,
    "bank": 8,
    "otp": 10,
    "limited time": 8,
    "act now": 10,
    "account": 6,
    "fee": 8,
    "free entry": 8,
}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly", "buff.ly", "cutt.ly"}


def normalize_text(value: str) -> str:
    """Normalize common obfuscation while retaining meaningful message tokens."""
    text = unicodedata.normalize("NFKC", value)
    text = ZERO_WIDTH_RE.sub("", text)
    text = re.sub(r"(?i)h\s*xx\s*p", "http", text)
    text = re.sub(r"(?i)\s*\[\.\]\s*", ".", text)
    text = re.sub(r"(?i)\s*\(dot\)\s*", ".", text)
    text = re.sub(r"\b([a-z])(?:[.!_-]([a-z])){3,}\b", lambda match: re.sub(r"[.!_-]", "", match.group(0)), text, flags=re.I)
    leet_map = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
    text = re.sub(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]+\b",
                  lambda match: match.group(0).translate(leet_map), text, flags=re.I)
    # Collapse letter-by-letter spacing often used to evade keyword filters.
    text = re.sub(r"(?<!\w)(?:[a-z]\s+){3,}[a-z](?!\w)", lambda m: re.sub(r"\s+", "", m.group(0)), text, flags=re.I)
    return SPACE_RE.sub(" ", text).strip().lower()


def normalize_batch(values):
    """Normalize a sequence of documents for scikit-learn FunctionTransformer."""
    return [normalize_text(str(value)) for value in values]


def calculate_risk(spam_probability: float, rule_score: int) -> tuple[int, str]:
    """Combine model probability and transparent rule points into a bounded risk band."""
    score = int(round(0.65 * max(0.0, min(1.0, spam_probability)) * 100 +
                      0.35 * max(0, min(100, rule_score))))
    level = "Low Risk" if score < 30 else "Medium Risk" if score < 65 else "High Risk"
    return score, level


def highlight_spans(message: str, indicators: list[dict]) -> list[dict]:
    """Map suspicious terms and URLs back to non-overlapping original-text spans."""
    candidates = []
    seen = set()
    for indicator in indicators:
        value = indicator.get("value", "")
        if not isinstance(value, str) or not value:
            continue
        key = (value.casefold(), indicator.get("type", "signal"))
        if key in seen:
            continue
        seen.add(key)
        for match in re.finditer(re.escape(value), message, flags=re.IGNORECASE):
            candidates.append({"start": match.start(), "end": match.end(),
                               "text": message[match.start():match.end()],
                               "type": indicator.get("type", "signal")})
    candidates.sort(key=lambda span: (span["start"], -(span["end"] - span["start"])))
    accepted = []
    last_end = -1
    for span in candidates:
        if span["start"] >= last_end:
            accepted.append(span)
            last_end = span["end"]
    return accepted


def inspect_message(message: str) -> dict:
    """Return transparent indicators; URLs are parsed locally and never fetched."""
    lowered = normalize_text(message)
    indicators: list[dict] = []
    score = 0
    for term, points in SUSPICIOUS_TERMS.items():
        if term in lowered:
            indicators.append({"type": "keyword", "value": term, "reason": f"Contains the potentially risky term '{term}'."})
            score += points

    urls = []
    for match in URL_RE.findall(message):
        candidate = match.rstrip(".,!?;:)]}")
        parsed = urlparse(candidate if "://" in candidate else f"http://{candidate}")
        host = (parsed.hostname or "").lower().strip(".")
        reasons = []
        if host in SHORTENERS:
            reasons.append("URL shortener hides the final destination")
        if host and re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
            reasons.append("URL uses a numeric IP address")
        if "xn--" in host:
            reasons.append("domain uses punycode encoding")
        elif any(ord(character) > 127 for character in host):
            reasons.append("domain contains non-ASCII characters")
        if host.count(".") >= 4:
            reasons.append("domain contains an unusually deep subdomain chain")
        if len(host) > 50:
            reasons.append("domain name is unusually long")
        if "@" in parsed.netloc:
            reasons.append("URL contains an @ sign that can obscure its destination")
        if parsed.scheme != "https":
            reasons.append("link does not use HTTPS")
        if reasons:
            indicators.append({"type": "url", "value": candidate, "reason": "; ".join(reasons)})
            score += min(25, 10 + 5 * len(reasons))
        urls.append({"url": candidate, "host": host, "suspicious": bool(reasons), "reasons": reasons})

    score = min(100, score)
    return {"rule_score": score, "indicators": indicators, "urls": urls}


def experimental_category(message: str, is_spam: bool) -> tuple[str, bool]:
    """Map binary labels to heuristic subcategories (not dataset-trained)."""
    text = normalize_text(message)
    if not is_spam:
        return "Normal conversation", False
    if any(word in text for word in ("otp", "bank", "account", "pin", "card", "verify")):
        return "OTP and banking-related suspicious messages", True
    if any(word in text for word in ("http", "www", "click", "login", "password", "suspended")):
        return "Phishing attempts", True
    if any(word in text for word in ("lottery", "winner", "prize", "won", "claim")):
        return "Lottery and prize scams", True
    if any(word in text for word in ("offer", "sale", "discount", "free", "subscribe")):
        return "Promotional messages", True
    if any(word in text for word in ("cash", "loan", "credit", "investment", "fee")):
        return "Financial scams", True
    return "Other spam", True
