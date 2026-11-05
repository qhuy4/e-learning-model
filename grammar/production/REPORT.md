# Production Readiness Report — GEC Inference Service

Date: 2026-09-29
Owner: PiEMind project

## 1. Required fields

| Field | Value |
|---|---|
| MODEL | `google-t5/t5-small` fine-tuned for GEC (60M params), **`grammar/models/gec-production/checkpoint-10532`**, weights MD5 `140f9f1f5ed05a6450400e105805bbcd` |
| DATASET | Held-out test: 2,000 blocks / 1,999 sentences carved out of `ABC.train` (seed 42, `test_split_manifest.json`). Retrained on the remaining 32,305 sentences (42,127 rows after bea5 balanced duplication). |
| TEST F0.5 | **0.4901** (production/gated) — raw model 0.4896 |
| PRECISION | **0.5586** (gated) — raw 0.5567 |
| RECALL | **0.3288** (gated) — raw 0.3304 |
| FP | **950** (gated) — raw 962 |
| FN | **2454** (gated) — raw 2448 (TP 1202) |
| P50 LATENCY | GPU 160.3 ms · CPU 323.0 ms (single request, beams=4) |
| P95 LATENCY | GPU 225.3 ms · CPU 470.1 ms |
| P99 LATENCY | GPU 245.2 ms · CPU 485.8 ms |
| MEMORY | RAM 964 MB (CPU) / 1,396 MB (GPU process); VRAM 251 MB; model load 1.0–1.4 s |
| MODEL SIZE | 230.8 MB weights (242,041,896 bytes) + 2.4 MB tokenizer |
| KNOWN LIMITATIONS | see §6 |
| PRODUCTION STATUS | see §7 |

## 2. Checkpoint selection (dev only, no test peeking)

Protocol frozen before any test run: batched beam-4 generation on dev
(4,382), `errant_parallel -tok`, `errant_compare` F0.5 vs
`dev_gold_aligned.m2`.

### 2a. Existing models — all 15 checkpoints (`f05_selection/summary.json`)

| # | Model/checkpoint | P | R | F0.5 |
|---|---|---|---|---|
| 1 | bea5/13975 | 0.5354 | 0.3266 | **0.4747** |
| 2 | bea4/10720 | 0.5504 | 0.3050 | 0.4741 |
| 3 | bea5/8385 | 0.5327 | 0.3220 | 0.4711 |
| 4 | bea4/8576 | 0.5468 | 0.2999 | 0.4695 |
| 5 | bea6/11032 | 0.5051 | 0.3522 | 0.4647 |
| … | (bea6/13790 .4632, bea6/2758 .4583, bea3/6432 .4583, bea3/4288 .4581, bea6/5516 .4575, bea6/8274 .4558, bea2/6432 .4543, bea2/4288 .4460, bea1/6432 .2755, bea1/4288 .2679) | | | |

Winner recipe: **bea5** (lr 1e-4, 5 epochs, effective batch 16, fp16,
balanced data, load_best by eval_loss, seed 42).

These models were trained on the FULL train set (test 2,000 included) →
their test scores would be contaminated and were **not computed**.

### 2b. Production retrain — 5 epoch checkpoints (`f05_selection_production/`)

| # | Checkpoint | P | R | F0.5 | TP/FP/FN |
|---|---|---|---|---|---|
| 1 | **checkpoint-10532** | 0.5374 | 0.3177 | **0.4721** | 2370/2040/5089 |
| 2 | checkpoint-13165 (root) | 0.5297 | 0.3235 | 0.4698 | 2413/2142/5046 |
| 3 | checkpoint-7899 | 0.5377 | 0.3089 | 0.4683 | 2304/1981/5155 |
| 4 | checkpoint-5266 | 0.5308 | 0.3041 | 0.4619 | 2268/2005/5191 |
| 5 | checkpoint-2633 | 0.5435 | 0.2637 | 0.4484 | 1967/1652/5492 |

Selected: **checkpoint-10532**. Root dir (= best eval_loss, MD5-verified
identical to 13165) was *not* selected; service points at 10532
explicitly via `GEC_MODEL_PATH`.

## 3. Gating thresholds (dev grid, then frozen)

35-combo grid (`min_confidence` × `max_change_ratio`) on dev with the
service's own `gate_changes` code (`gating_sweep.json`):

- raw dev F0.5 **0.4721**; best gated 0.4716 at `max_change_ratio=1.0`
  (any confidence — confidences never bound: all ≥0.9, zero
  `low_confidence` rejections)
- tighter ratios cost F0.5: 0.5→0.4695, 0.4→0.4675, 0.3→0.4590,
  0.2→0.4286

**Frozen before test:** `GEC_MIN_CONFIDENCE=0.60` (default, non-binding
on dev), `GEC_MAX_CHANGE_RATIO=1.0`. Length-ratio delta (0.5) and
protected-value rejection (URLs/numbers) always active.

## 4. Held-out test result (single evaluation)

Raw (`test_eval/`): F0.5 0.4896, P 0.5567, R 0.3304, TP 1208 / FP 962 /
FN 2448; 927 unchanged, 1,072 changed, 99 unnecessary corrections
(edits on gold-correct sentences).

Production/gated (`test_eval_gated/`): **F0.5 0.4901**, P 0.5586,
R 0.3288, TP 1202 / FP 950 / FN 2454; 93 unnecessary corrections;
gate reasons: 1,061 accepted, 927 no_change, 5 change_ratio, 5
protected-value, 1 length-ratio.

### Category analysis (gated test, ERRANT -cat 3 → buckets)

| Bucket | TP | FP | FN | P | R | F0.5 |
|---|---|---|---|---|---|---|
| spelling | 138 | 66 | 202 | 0.677 | 0.406 | 0.597 |
| punctuation | 368 | 250 | 339 | 0.596 | 0.521 | 0.579 |
| verb_tense | 187 | 108 | 250 | 0.634 | 0.428 | 0.578 |
| articles | 160 | 114 | 239 | 0.584 | 0.401 | 0.535 |
| prepositions | 123 | 106 | 267 | 0.537 | 0.315 | 0.471 |
| other | 22 | 18 | 53 | 0.550 | 0.293 | 0.468 |
| word_choice | 204 | 288 | 1104 | 0.415 | 0.156 | 0.311 |
| unnecessary rewrite | 93 sentences edited on gold-correct input (sentence level) | | | | | |

## 5. Service validation

- 20/20 regression tests pass (`pytest tests -q`) against
  checkpoint-10532: grammar categories, URLs/numbers preservation,
  empty/too-long rejection (422), determinism, structure, edge cases.
- Docker image `gec-service` builds (208 s) and runs: `/health` OK,
  correction verified (`She go…` → `She goes…`), 422 on empty input.
  CPU image by default; GPU via
  `--build-arg BASE_IMAGE=pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime`.
- Benchmarks: `benchmark_results_gpu.json`, `benchmark_results_cpu.json`.
- Model card: `model_card.json` (exact hyperparams, data, MD5).

## 6. Known limitations

1. **word_choice is weak**: F0.5 0.311, recall 0.156 — lexical
   substitutions are largely missed (also visible as FN mass: 1,104).
2. **Unnecessary edits**: 93/1,999 (4.7%) gold-correct sentences are
   still modified (FP=950 edit-level overall).
3. **In-domain test only**: test split comes from the same ABC corpus;
   no external benchmark (BEA-19 test, CoNLL) was run — out-of-domain
   generalization unmeasured.
4. **Single training seed** (42): no variance estimate; winner margins
   are small (10532 vs 13165 = +0.0023 dev F0.5; historical bea5 vs
   bea4 = +0.0006) — selection differences are within noise.
5. **Confidence is informational**: mean beam confidence never fell
   below 0.9 in-domain; `min_confidence` is a non-binding safety net
   today and may bind unpredictably out of domain.
6. **No load/concurrency testing**: latency figures are single-stream;
   no auth, rate limiting, metrics/tracing, autoscaling, or CI in the
   service yet.
7. **Protocol note**: selection used `max_length=128`, test eval used
   `max_new_tokens=128`; scores matched exactly (0.4721 baseline vs
   selection) so no behavioral difference was observed.

## 7. Production status

**Ready for staging / controlled internal deployment.**
Not yet "full production": needs load testing, auth + rate limiting,
observability, CI/CD pipeline, and (ideally) an external-benchmark
evaluation before internet-facing traffic.

## 8. Reproduce

```powershell
# selection (dev)
.venv\Scripts\python.exe grammar/evaluation/select_best_f05.py grammar/models/gec-production --work-dir grammar/evaluation/f05_selection_production
# gating sweep (dev)
.venv\Scripts\python.exe grammar/production/sweep_gating.py --model grammar/models/gec-production/checkpoint-10532
# test (already run once — do not rerun)
.venv\Scripts\python.exe grammar/evaluation/eval_split.py --model grammar/models/gec-production/checkpoint-10532 --split test --gated
# service
$env:GEC_MODEL_PATH=".../gec-production/checkpoint-10532"
.venv\Scripts\python.exe -m pytest grammar/production/tests -q
```
