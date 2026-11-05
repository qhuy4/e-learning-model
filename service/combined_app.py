"""Combined assessment service: grammar (GEC) + vocabulary (CEFR).

Mounted sub-apps keep their internal paths:
  /grammar/health              /grammar/v1/grammar/check
  /vocab/health /meta /form /quiz /score /free-text

Mounted ASGI apps do NOT run their own lifespan, so both models are warmed
up here explicitly and readiness is reported by /health.

Run from the english-model repo root:
  .venv\\Scripts\\python.exe -m uvicorn service.combined_app:app --port 8020
"""
import hashlib
import importlib.util
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

REPO = Path(__file__).resolve().parents[1]
GRAMMAR_DIR = REPO / "grammar" / "production"
VOCAB_DIR = REPO / "vocabulary" / "service"

# Must be set before importing the grammar app (config reads env at import).
os.environ.setdefault("GEC_MODEL_PATH", str(REPO / "grammar" / "models" / "gec-production"))
os.environ.setdefault("VOCAB_MODEL_DIR", str(REPO / "vocabulary" / "models" / "cefr-distilroberta"))

# Grammar first: its package is named `app`; the vocab app is loaded below
# under a unique module name to avoid the collision with `vocabulary/service/app.py`.
sys.path.insert(0, str(GRAMMAR_DIR))
sys.path.insert(1, str(VOCAB_DIR))

import app.main as grammar_main  # noqa: E402
from app.config import settings as grammar_settings  # noqa: E402
from app.main import app as grammar_app  # noqa: E402


def _load_vocab_app():
    path = VOCAB_DIR / "app.py"
    spec = importlib.util.spec_from_file_location("vocab_service_app", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load vocab service from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["vocab_service_app"] = module
    spec.loader.exec_module(module)
    return module


vocab_module = _load_vocab_app()
vocab_app = vocab_module.app

VERSIONS: dict[str, str | None] = {"grammar": None, "vocab": None}
READY = {"grammar": False, "vocab": False}
LOAD_MS = {"grammar": None, "vocab": None}


def _sha12(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _grammar_model_path() -> Path:
    path = Path(grammar_settings.model_path)
    return path if path.is_absolute() else REPO / path


def _vocab_model_dir() -> Path:
    path = Path(os.environ["VOCAB_MODEL_DIR"])
    return path if path.is_absolute() else REPO / path


@asynccontextmanager
async def lifespan(_: FastAPI):
    t0 = time.perf_counter()
    try:
        grammar_main.get_model()
        READY["grammar"] = True
        LOAD_MS["grammar"] = round((time.perf_counter() - t0) * 1000, 1)
        VERSIONS["grammar"] = _sha12(_grammar_model_path() / "model.safetensors")
    except Exception as exc:  # noqa: BLE001
        print(f"[combined] grammar warm-up failed: {exc}", file=sys.stderr)

    t1 = time.perf_counter()
    try:
        from model_infer import get_predictor

        get_predictor()
        READY["vocab"] = True
        LOAD_MS["vocab"] = round((time.perf_counter() - t1) * 1000, 1)
        VERSIONS["vocab"] = _sha12(_vocab_model_dir() / "model.safetensors")
    except Exception as exc:  # noqa: BLE001
        print(f"[combined] vocab warm-up failed: {exc}", file=sys.stderr)

    yield


app = FastAPI(
    title="Combined Assessment Service",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/grammar", grammar_app)
app.mount("/vocab", vocab_app)


@app.get("/health")
def health():
    grammar_ready = READY["grammar"] and grammar_main._model is not None
    try:
        from model_infer import _state

        vocab_ready = READY["vocab"] and _state["predict"] is not None
    except Exception:  # noqa: BLE001
        vocab_ready = False

    return {
        "status": "ok" if grammar_ready and vocab_ready else "degraded",
        "grammar": {
            "ready": grammar_ready,
            "model": "t5-small-gec",
            "version": VERSIONS["grammar"],
            "device": getattr(grammar_main._model, "device", None),
            "load_ms": LOAD_MS["grammar"],
        },
        "vocab": {
            "ready": vocab_ready,
            "model": "cefr-distilroberta",
            "version": VERSIONS["vocab"],
            "bank_version": vocab_module.bank["meta"]["version"],
            "load_ms": LOAD_MS["vocab"],
        },
    }


@app.get("/")
def root():
    return {
        "service": "combined-assessment",
        "grammar": "/grammar/v1/grammar/check",
        "vocab": "/vocab/free-text",
        "health": "/health",
    }

