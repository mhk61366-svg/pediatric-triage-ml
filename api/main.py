"""FastAPI app for the pediatric triage tool."""
from __future__ import annotations
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from api.schemas import DISCLAIMER, PredictRequest, PredictResponse
from src.config import MAX_AGE
from src.predict import get_predictor
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
FIGURES_DIR = BASE_DIR / "results" / "figures"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup so the first request is fast."""
    get_predictor()
    yield

app = FastAPI(title="Pediatric Risk Triage API", version="0.1.0", lifespan=lifespan)
# Only needed when the page is NOT served by this app (e.g. VS Code Live Server
# on port 5500 or a file:// page, whose origin is "null").
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500",
                   "http://127.0.0.1:8000", "http://localhost:8000", "null"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Liveness check."""
    predictor = get_predictor()
    return {"status": "ok", "model": predictor.model_meta.get("name")}


@app.get("/schema")
def schema() -> dict:
    """Everything the frontend needs to draw the form."""
    return {
        "age": {"min": 0, "max": MAX_AGE},
        "sex": ["F", "M"],
        "disclaimer": DISCLAIMER,
        "fields": get_predictor().spec,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> dict:
    """Predict the risk category for one patient."""
    return get_predictor().predict(request.age, request.sex, request.answers)

if FIGURES_DIR.is_dir():
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")
# Serve the frontend from the same origin (no CORS needed). Registered last so
# the API routes above take priority.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
