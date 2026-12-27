"""AI Fake Review Detector API.

FastAPI backend: paste a product review and get a fake/genuine verdict
from a TF-IDF + Logistic Regression model, with a probability.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import DATASET, FAKE_REVIEWS, GENUINE_REVIEWS
from .model import get_model, holdout_accuracy, predict_review

app = FastAPI(
    title="AI Fake Review Detector",
    description="Detects fake product reviews with TF-IDF + Logistic Regression.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000, description="Review text to check")


class ReviewResponse(BaseModel):
    text: str
    label: str
    fake_probability: float
    confidence: float
    verdict: str


@app.on_event("startup")
def _warm_up() -> None:
    get_model()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "ai-fake-review-detector"}


@app.get("/info")
def info() -> dict:
    return {
        "model": "TF-IDF (1-2 grams) + Logistic Regression",
        "dataset_size": len(DATASET),
        "fake_reviews": len(FAKE_REVIEWS),
        "genuine_reviews": len(GENUINE_REVIEWS),
        "holdout_accuracy": holdout_accuracy(),
        "note": "Accuracy is on a small 96-review hand-written set; treat it as a demo, not a production claim.",
    }


@app.post("/predict", response_model=ReviewResponse)
def predict(req: ReviewRequest) -> ReviewResponse:
    result = predict_review(req.text.strip())
    return ReviewResponse(text=req.text.strip(), **result)


@app.get("/examples")
def examples() -> dict:
    return {
        "fake": FAKE_REVIEWS[:3],
        "genuine": GENUINE_REVIEWS[:3],
    }


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
