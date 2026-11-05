# GEC Inference Service

Conservative grammatical-error-correction API wrapping a fine-tuned
T5-small model (PiEMind project).

## Endpoints

| Method | Path                 | Description                    |
|--------|----------------------|--------------------------------|
| GET    | `/health`            | Liveness + model info          |
| POST   | `/v1/grammar/check`  | Correct a single text input    |

### `POST /v1/grammar/check`

Request:

```json
{"text": "She go to school every day."}
```

Response:

```json
{
  "original": "She go to school every day.",
  "corrected": "She goes to school every day.",
  "changes": [
    {"type": "replace", "original": "go", "corrected": "goes",
     "start": 1, "end": 2, "accepted": true,
     "char_start": 5, "char_end": 7}
  ],
  "unchanged": false,
  "confidence": 0.87,
  "status": "corrected",
  "inference_ms": 42.1
}
```

Errors: `422` for empty/too-long input (> `GEC_MAX_TEXT_CHARS`,
default 4000), `500` for generation failure.

## Conservative gating

The model's raw output is never returned blindly. A change is applied
only if all checks pass (`app/model.py:gate_changes`):

1. prediction differs from input and is non-empty
2. change ratio (changed tokens / input tokens) <= `GEC_MAX_CHANGE_RATIO`
3. length ratio delta <= `GEC_MAX_LENGTH_RATIO_DELTA`
4. mean token confidence >= `GEC_MIN_CONFIDENCE`
5. changes touching protected values (URLs, numbers) are rejected

Thresholds are tuned on the **dev** split by grid search
(`sweep_gating.py`) to maximize dev F0.5, then **frozen before** the
single held-out test evaluation.

## Configuration (env vars)

| Variable | Default | Meaning |
|---|---|---|
| `GEC_MODEL_PATH` | `grammar/models/gec-production` | Model directory |
| `GEC_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `GEC_NUM_BEAMS` | `4` | Beam count |
| `GEC_MIN_CONFIDENCE` | `0.60` | Gating threshold (tuned) |
| `GEC_MAX_CHANGE_RATIO` | `1.0` | Gating threshold (tuned) |
| `GEC_MAX_TEXT_CHARS` | `4000` | Input length limit |

## Run locally

```powershell
$env:GEC_MODEL_PATH = "grammar/models/gec-production"
.venv\Scripts\uvicorn.exe app.main:app --port 8000
```

## Test

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

## Benchmark

```powershell
.venv\Scripts\python.exe benchmark.py --requests 200
```

Results are written to `benchmark_results.json` (P50/P95/P99 latency,
throughput, RAM/VRAM, model size).

## Docker

```bash
docker build -t gec-service .
docker run -p 8000:8000 -v $(pwd)/../models/gec-production:/app/models/gec-production gec-service
```

GPU image:

```bash
docker build --build-arg BASE_IMAGE=pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime -t gec-service:gpu .
```

## Model card

`model_card.json` records the exact training configuration (data file,
learning rate, batch size, epochs, checkpoint, weights MD5).
