import sys
sys.path.insert(0, str(PROJECT_ROOT))
from backend.text_processing import normalize_batch, normalize_text

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    SKLEARN_AVAILABLE = True
    normalizer = FunctionTransformer(normalize_batch, validate=False)
    without_stopwords = Pipeline([("normalize", normalizer), ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))])
    with_stopwords = Pipeline([("normalize", normalizer), ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True))])
    print("TF-IDF and text normalization stay inside each model pipeline so every CV fold learns only from its training fold.")
except (ImportError, OSError) as error:
    SKLEARN_AVAILABLE = False
    print(f"scikit-learn could not load in this kernel: {error}")
    print("Use the Python 3.13 virtual environment (.venv-py313), restart the notebook kernel, and rerun the setup cell.")
print("Normalization is conservative: Unicode NFKC, zero-width removal, common URL/leet obfuscations and whitespace; numeric-only tokens remain unchanged.")
