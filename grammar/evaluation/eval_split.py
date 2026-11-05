import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROMPT = "Correct grammatical errors in the following sentence: "

DEV = {
    "data": "grammar/data/processed/dev.jsonl",
    "gold": "grammar/data/processed/dev_gold_aligned.m2",
}
TEST = {
    "data": "grammar/data/processed/test.jsonl",
    "gold": "grammar/data/processed/test_gold_aligned.m2",
}


def load_jsonl(path):
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def predict(model_path, data, out_dir: Path, batch_size=32, gated=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    load_s = time.perf_counter() - t0

    gate_fn = None
    if gated:
        sys.path.insert(
            0, str(Path(__file__).parent.parent / "production")
        )
        from app.changes import diff_words  # noqa: E402
        from app.model import gate_changes  # noqa: E402

        def gate_fn(src, pred, conf):
            d = diff_words(src, pred)
            accept, reason, d = gate_changes(src, pred, d, conf)
            if accept and len(d.rejected) == 0:
                return pred, reason
            if accept:
                from app.changes import reconstruct_from_diff  # noqa: E402
                return reconstruct_from_diff(src, d), reason
            return src, reason

    sources = [d["source"] for d in data]
    targets = [d["target"] for d in data]
    preds = []
    confidences = []
    gate_stats = {}

    with torch.no_grad():
        for i in range(0, len(sources), batch_size):
            batch = sources[i:i + batch_size]
            inputs = tokenizer(
                [PROMPT + s for s in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True,
            )
            seqs = outputs.sequences
            batch_preds = tokenizer.batch_decode(
                seqs, skip_special_tokens=True
            )

            for seq, pred in zip(seqs, batch_preds):
                n_prompt = inputs["input_ids"].shape[1]
                confs = []
                for scores, tid in zip(outputs.scores, seq[n_prompt:]):
                    if tid == tokenizer.pad_token_id:
                        break
                    probs = torch.softmax(scores[0], dim=-1)
                    confs.append(float(probs[tid]))
                    if tid == tokenizer.eos_token_id:
                        break
                conf = sum(confs) / len(confs) if confs else 1.0
                confidences.append(conf)

            if gated:
                for src, pred, conf in zip(
                    batch, batch_preds, confidences[i:]
                ):
                    corrected, reason = gate_fn(src, pred, conf)
                    gate_stats[reason] = gate_stats.get(reason, 0) + 1
                    preds.append(corrected)
            else:
                preds.extend(batch_preds)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    orig_file = out_dir / "orig.txt"
    pred_file = out_dir / "pred.txt"
    with orig_file.open("w", encoding="utf-8") as fo, \
         pred_file.open("w", encoding="utf-8") as fp:
        for s, p in zip(sources, preds):
            fo.write(s.strip() + "\n")
            fp.write(p.strip() + "\n")

    unchanged = sum(
        1 for s, p in zip(sources, preds) if s.strip() == p.strip()
    )

    return {
        "orig_file": orig_file,
        "pred_file": pred_file,
        "predictions": preds,
        "unchanged": unchanged,
        "total": len(sources),
        "load_time_s": round(load_s, 3),
        "targets": targets,
        "sources": sources,
        "confidences": confidences,
        "gate_stats": gate_stats,
    }


def run_errant(orig_file, pred_file, hyp_m2: Path):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    exe = Path(sys.executable).parent / "errant_parallel.exe"
    subprocess.run(
        [str(exe), "-orig", str(orig_file), "-cor", str(pred_file),
         "-out", str(hyp_m2), "-tok"],
        check=True, env=env,
    )


def compare(hyp_m2: Path, gold: str):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    exe = Path(sys.executable).parent / "errant_compare.exe"
    r = subprocess.run(
        [str(exe), "-hyp", str(hyp_m2), "-ref", gold],
        check=True, capture_output=True, text=True, env=env,
    )
    lines = r.stdout.splitlines()
    parsed = None
    for i, line in enumerate(lines):
        if line.strip().startswith("TP") and "F0.5" in line:
            for j in range(i + 1, len(lines)):
                parts = lines[j].split()
                if len(parts) == 6 and all(
                    re.fullmatch(r"\d+(\.\d+)?", p) for p in parts
                ):
                    parsed = parts
                    break
            break
    if not parsed:
        raise ValueError(r.stdout)
    tp, fp, fn, prec, rec, f05 = parsed
    return {
        "tp": int(tp), "fp": int(fp), "fn": int(fn),
        "precision": float(prec), "recall": float(rec), "f05": float(f05),
    }, r.stdout


def count_necessary(preds, sources, targets):
    """Sentences where model changed an already-correct sentence."""
    unnecessary = 0
    for s, p, t in zip(sources, preds, targets):
        if s.strip() == t.strip() and p.strip() != s.strip():
            unnecessary += 1
    return unnecessary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--gated", action="store_true",
        help="Apply production gating (thresholds from GEC_* env vars)",
    )
    args = parser.parse_args()

    split = DEV if args.split == "dev" else TEST
    out_dir = Path(
        args.out_dir
        or f"grammar/evaluation/{args.split}_eval"
        + ("_gated" if args.gated else "")
    )

    data = load_jsonl(split["data"])
    print(f"{args.split}: {len(data)} rows (gated={args.gated})")

    result = predict(args.model, data, out_dir, gated=args.gated)

    hyp_m2 = out_dir / "hyp.m2"
    run_errant(result["orig_file"], result["pred_file"], hyp_m2)

    metrics, raw = compare(hyp_m2, split["gold"])

    unnecessary = count_necessary(
        result["predictions"], result["sources"], result["targets"]
    )

    report = {
        "model": args.model,
        "split": args.split,
        "gated": args.gated,
        **metrics,
        "total_sentences": result["total"],
        "unchanged_sentences": result["unchanged"],
        "changed_sentences": result["total"] - result["unchanged"],
        "unnecessary_corrections": unnecessary,
        "gate_stats": result["gate_stats"] or None,
        "model_load_time_s": result["load_time_s"],
    }

    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (out_dir / "errant_output.txt").write_text(raw, encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
