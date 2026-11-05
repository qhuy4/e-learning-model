from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .changes import diff_words, reconstruct_from_diff
from .config import settings
from .model import GECModel, gate_changes

_model: Optional[GECModel] = None


def get_model() -> GECModel:
    global _model
    if _model is None:
        _model = GECModel()
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(
    title="GEC Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_text_chars)


class ChangeModel(BaseModel):
    type: str
    original: str
    corrected: str
    start: int
    end: int
    accepted: bool
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    reject_reason: Optional[str] = None


class CheckResponse(BaseModel):
    original: str
    corrected: str
    changes: List[ChangeModel]
    unchanged: bool
    confidence: float
    status: str
    inference_ms: float


@app.get("/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "model": str(model.model_path),
        "device": model.device,
        "load_time_s": round(model.load_time_s, 3),
    }


@app.post("/v1/grammar/check", response_model=CheckResponse)
def grammar_check(req: CheckRequest) -> CheckResponse:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty text after trimming")

    model = get_model()

    try:
        out = model.generate(text)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")

    diff = diff_words(text, out.prediction)
    accept, reason, diff = gate_changes(
        text, out.prediction, diff, out.confidence
    )

    if accept and len(diff.rejected) == 0:
        corrected = out.prediction
    elif accept:
        corrected = reconstruct_from_diff(text, diff)
    else:
        corrected = text

    changes = [c.to_dict() for c in diff.changes]

    return CheckResponse(
        original=text,
        corrected=corrected,
        changes=[ChangeModel(**c) for c in changes],
        unchanged=(corrected == text),
        confidence=round(out.confidence, 4),
        status="corrected" if corrected != text else f"unchanged:{reason}",
        inference_ms=round(out.gen_time_ms, 2),
    )
