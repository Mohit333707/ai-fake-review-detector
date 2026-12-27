# AI Fake Review Detector

A full-stack AI web app that reads a product review and tells you whether it looks **fake** or **genuine**, with a probability.

Fake reviews usually shout extreme praise, repeat the same superlatives and say nothing concrete ("Best product ever!!! Amazing amazing, must buy now!"). Genuine reviews mention specifics, trade-offs and real usage ("Battery lasted six hours, less than advertised, but the screen is bright"). This app learns exactly that difference.

## Model

- **TF-IDF** features (word 1-2 grams) + **Logistic Regression** (scikit-learn)
- Trained on a hand-written labelled dataset of **96 product reviews** (48 fake, 48 genuine) in `backend/app/data.py`
- **Hold-out accuracy: 100%** on a stratified 25% split — but this is a small, hand-written demo dataset with very distinct fake/genuine patterns, so treat the number as a demo result, not a production claim. Real-world fake reviews are subtler.

## Project structure

```
ai-fake-review-detector/
├── backend/
│   └── app/
│       ├── main.py      # FastAPI app: /health, /info, /predict, /examples
│       ├── model.py     # TF-IDF + Logistic Regression pipeline
│       └── data.py      # 96 labelled reviews (48 fake, 48 genuine)
├── frontend/
│   ├── index.html       # Review input + result display
│   ├── app.js           # Calls the /predict API
│   └── style.css
├── tests/
│   └── test_api.py      # 12 tests (model + API + frontend)
├── examples/
│   └── sample_reviews.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

Open http://127.0.0.1:8000, paste a review and click **Check review**.

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | Health check |
| `GET /info` | Model, dataset size, hold-out accuracy |
| `GET /examples` | Sample fake and genuine reviews |
| `POST /predict` | `{"text": "..."}` returns label, fake_probability, confidence and verdict |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Best product ever!!! Amazing amazing, must buy now!"}'
```

```json
{"label": "fake", "fake_probability": 0.8261, "confidence": 0.8261,
 "verdict": "Looks fake: extreme praise, repetition and no concrete detail."}
```

## Tests

```bash
pytest tests/ -q
```

12 tests, all passing: model behaviour on fake/genuine samples, hold-out accuracy, every API endpoint and the served frontend.

## License

MIT
