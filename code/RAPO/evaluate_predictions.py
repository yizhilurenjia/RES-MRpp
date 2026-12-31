#!/usr/bin/env python3
"""Score the single run saved by infer.py --output-dir DIR.

Re-evaluate without generating again:
    python scripts/evaluate_predictions.py --output-dir DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.infer import META, read_visits
from src.eval.metrics import aggregate_generation_metrics
from src.format.parser import MedVocab, parse_generation

METRICS = ("Jaccard", "F1", "DDI", "F_AS")


def reference(rec, index):
    if not isinstance(rec.get("target"), list):
        raise ValueError(f"Visit {index}: expected a reference medication list in target")
    return rec["target"]


def harmonic(x, y):
    if x == y == 0:
        return 0.0
    if x + y == 0:
        raise ValueError("Undefined harmonic mean")
    return 2.0 * x * y / (x + y)


def evaluate_run(rows, visits, vocab, ddi):
    texts, candidates, gold = [], [], []
    for row, (idx, rec) in zip(rows, visits, strict=True):
        if row["index"] != idx or any(row.get(k) != rec.get(k) for k in ("subject_id", "hadm_id")):
            raise ValueError(f"Visit {idx}: prediction/reference mismatch")
        text = row["generation"]
        texts.append(text)
        # Count missing rationales for diagnostics while evaluating every visit.
        candidates.append(parse_generation(text, vocab).think_text)
        gold.append(reference(rec, idx))
    m = aggregate_generation_metrics(texts, gold, vocab, ddi)
    acc = (m["jaccard"] + m["f1"]) / 2
    return {
        "Jaccard": m["jaccard"], "F1": m["f1"], "DDI": m["ddi_rate"],
        "F_AS": harmonic(acc, 1.0 - m["ddi_rate"]),
        "n": len(rows), "invalid": sum(not row["valid"] for row in rows),
        "missing_rationale": sum(not text for text in candidates),
    }


def write_table(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir
    meta = json.loads((out / "experiment.json").read_text())
    path = Path(meta["input"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["input_sha256"]:
        parser.error("Input has changed since inference.")
    from itertools import islice
    visits = list(islice(read_visits(path), meta["offset"], meta["offset"] + meta["count"]))
    if not visits or len(visits) != meta["count"]:
        parser.error("Input selection mismatch")
    vocab = MedVocab.from_files(META / "meds.txt", META / "med_name2idx.json")
    with (META / "ddi_A_final.pkl").open("rb") as fp:
        ddi = pickle.load(fp)
    seed = meta["seed"]
    with (out / f"seed_{seed}.jsonl").open(encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp if line.strip()]
    if any(row["seed"] != seed for row in rows):
        raise ValueError("Seed mismatch")
    scores = evaluate_run(rows, visits, vocab, ddi)
    print(f"seed={seed}", scores, flush=True)
    summary = [{"metric": name, "value": scores[name]} for name in METRICS]
    write_table(out / "runs.csv", [{"seed": seed, **scores}])
    write_table(out / "summary.csv", summary)
    for row in summary:
        print(f"{row['metric']}: {row['value']:.6f}")


if __name__ == "__main__":
    main()
