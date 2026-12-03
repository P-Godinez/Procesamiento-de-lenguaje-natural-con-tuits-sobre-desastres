import html
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED = 42
MODEL_PATH = Path("results/baseline_model.joblib")
LABEL_NAMES = {0: "No desastre", 1: "Desastre real"}

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")


def clean_text(text: str) -> str:
    "Limpieza para TF-IDF: HTML, URLs/menciones -> tokens, hashtags, minúsculas."
    text = html.unescape(str(text))
    text = _URL.sub(" urltoken ", text)
    text = _MENTION.sub(" usertoken ", text)
    text = _HASHTAG.sub(r" \1 ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)),
    ])


def save_model(model) -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


_cache = None


def _load():
    global _cache
    if _cache is None:
        _cache = joblib.load(MODEL_PATH)
    return _cache


def predict(text: str) -> dict:
    p = float(_load().predict_proba([text])[0, 1])
    label = int(p >= 0.5)
    return {"label": label, "label_name": LABEL_NAMES[label],
            "confidence": p if label else 1 - p, "prob_disaster": p, "model": "baseline"}


def predict_batch(texts) -> list:
    "Lista de etiquetas 0/1"
    return _load().predict(list(texts)).tolist()
