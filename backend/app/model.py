"""Fake-review detection model: TF-IDF features + Logistic Regression.

Trained on the small hand-written dataset in data.py (96 reviews).
The pipeline is fitted once at import and cached; predictions return
the label (fake / genuine) plus the model's probability.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import DATASET

_MODEL = None


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def get_model() -> Pipeline:
    """Return the trained pipeline, training it on first use."""
    global _MODEL
    if _MODEL is None:
        texts = [text for text, _ in DATASET]
        labels = [label for _, label in DATASET]
        _MODEL = _build_pipeline()
        _MODEL.fit(texts, labels)
    return _MODEL


def predict_review(text: str) -> dict:
    """Classify one review. Returns label, probability and a verdict."""
    model = get_model()
    proba = model.predict_proba([text])[0]
    fake_prob = float(proba[1])
    label = "fake" if fake_prob >= 0.5 else "genuine"
    confidence = fake_prob if label == "fake" else 1.0 - fake_prob
    return {
        "label": label,
        "fake_probability": round(fake_prob, 4),
        "confidence": round(float(confidence), 4),
        "verdict": (
            "Looks fake: extreme praise, repetition and no concrete detail."
            if label == "fake"
            else "Looks genuine: specific details, trade-offs or real usage."
        ),
    }


def holdout_accuracy() -> float:
    """Accuracy on a stratified 25% hold-out split (seed fixed)."""
    texts = [text for text, _ in DATASET]
    labels = [label for _, label in DATASET]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = _build_pipeline()
    model.fit(x_train, y_train)
    return round(float(model.score(x_test, y_test)), 4)
