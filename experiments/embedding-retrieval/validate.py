"""Cheap validation gate: does FastConformer-logprob retrieval clear 80% recall
with ZERO training?

For each of the 53 benchmark samples: embed -> FAISS top-k search -> take top-1
as the prediction -> score with the EXACT scorer the real benchmark uses
(`benchmark.runner.score_sequence` + `_predict_to_emissions`). Reports per
pooling variant, with a breakdown by source -- the decisive split is same-reciter
EveryAyah (should be easy) vs cross-speaker RetaSy/user (where the 3 prior
embedding experiments scored 0%).

Usage:
    ./.venv/bin/python experiments/embedding-retrieval/validate.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # faiss+torch libomp coexist

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

# NOTE: faiss is imported lazily inside _load() — AFTER the encoder (torch/NeMo)
# is loaded and used — to avoid the faiss+torch libomp segfault on macOS.
import encoder  # noqa: E402
from benchmark.scoring import score_sequence, _predict_to_emissions  # noqa: E402

CORPUS = PROJECT_ROOT / "benchmark" / os.getenv("OURS_VALIDATE_CORPUS", "test_corpus_neana")
OUT_DIR = HERE / "index"
POOLINGS = encoder.POOLINGS
TOP_K = 5


def _load(pooling):
    import faiss
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(str(OUT_DIR / f"faiss_{pooling}.index"))
    meta = json.load(open(OUT_DIR / "verse_metadata.json"))
    return index, meta


def evaluate():
    samples = json.load(open(CORPUS / "manifest.json"))["samples"]

    # Embed every sample once (all poolings) to avoid 3x forward passes.
    print(f"[validate] embedding {len(samples)} samples...", flush=True)
    sample_vecs = []
    for s in samples:
        d = encoder.embed_all_poolings(str(CORPUS / s["file"]))
        sample_vecs.append(d)

    meta_cache = {p: _load(p) for p in POOLINGS}
    results = {}

    for pooling in POOLINGS:
        index, meta = meta_cache[pooling]
        agg = dict(recall=0.0, precision=0.0, seq=0.0, top1_hit=0, topk_hit=0)
        by_source = defaultdict(lambda: dict(recall=0.0, n=0, top1=0, topk=0))
        by_cat = defaultdict(lambda: dict(recall=0.0, n=0))
        per_sample = []

        for s, vecs in zip(samples, sample_vecs):
            expected = s.get("expected_verses", [{"surah": s["surah"], "ayah": s["ayah"]}])
            q = vecs[pooling].reshape(1, -1)
            D, I = index.search(q, TOP_K)
            cands = [(meta[i], float(D[0][r])) for r, i in enumerate(I[0]) if i != -1]

            top = cands[0][0]
            result = {"surah": top["surah"], "ayah": top["ayah"], "ayah_end": None,
                      "score": cands[0][1]}
            emissions = _predict_to_emissions(result)
            sc = score_sequence(expected, emissions)
            for alt in s.get("also_accept", []):
                asc = score_sequence(alt, emissions)
                if asc["sequence_accuracy"] > sc["sequence_accuracy"]:
                    sc = asc

            exp_set = {(e["surah"], e["ayah"]) for e in expected}
            top1_hit = (top["surah"], top["ayah"]) in exp_set
            topk_hit = any((c[0]["surah"], c[0]["ayah"]) in exp_set for c in cands)

            agg["recall"] += sc["recall"]; agg["precision"] += sc["precision"]
            agg["seq"] += sc["sequence_accuracy"]
            agg["top1_hit"] += int(top1_hit); agg["topk_hit"] += int(topk_hit)

            src = s.get("source", "?")
            by_source[src]["recall"] += sc["recall"]; by_source[src]["n"] += 1
            by_source[src]["top1"] += int(top1_hit); by_source[src]["topk"] += int(topk_hit)
            by_cat[s["category"]]["recall"] += sc["recall"]; by_cat[s["category"]]["n"] += 1

            per_sample.append({
                "id": s["id"], "source": src, "category": s["category"],
                "expected": [(e["surah"], e["ayah"]) for e in expected],
                "top1": (top["surah"], top["ayah"]), "top1_score": round(cands[0][1], 3),
                "topk": [(c[0]["surah"], c[0]["ayah"]) for c in cands],
                "recall": sc["recall"],
            })

        n = len(samples)
        results[pooling] = {
            "recall": agg["recall"] / n, "precision": agg["precision"] / n,
            "seq_acc": agg["seq"] / n, "top1_hit": agg["top1_hit"] / n,
            "topk_hit": agg["topk_hit"] / n,
            "by_source": {k: {"recall": v["recall"] / v["n"], "top1": v["top1"] / v["n"],
                              "topk": v["topk"] / v["n"], "n": v["n"]}
                          for k, v in by_source.items()},
            "by_category": {k: {"recall": v["recall"] / v["n"], "n": v["n"]}
                            for k, v in by_cat.items()},
            "per_sample": per_sample,
        }

    (OUT_DIR / "validation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Report (ASCII).
    print("\n==== VALIDATION (zero training) — gate: recall > 80% ====")
    print(f"{'pooling':20s} {'recall':>7s} {'prec':>6s} {'seqAcc':>7s} "
          f"{'top1':>6s} {'top5':>6s}")
    for p in POOLINGS:
        r = results[p]
        print(f"{p:20s} {r['recall']:7.1%} {r['precision']:6.1%} {r['seq_acc']:7.1%} "
              f"{r['top1_hit']:6.1%} {r['topk_hit']:6.1%}")
    best = max(POOLINGS, key=lambda p: results[p]["recall"])
    print(f"\nbest pooling: {best}  recall={results[best]['recall']:.1%}")
    print("by source (recall / top1 / top5):")
    for src, v in sorted(results[best]["by_source"].items()):
        print(f"  {src:10s} n={v['n']:2d}  recall={v['recall']:.0%}  "
              f"top1={v['top1']:.0%}  top5={v['topk']:.0%}")
    print("by category (recall):")
    for cat, v in sorted(results[best]["by_category"].items()):
        print(f"  {cat:8s} n={v['n']:2d}  recall={v['recall']:.0%}")
    print(f"\nwrote {OUT_DIR/'validation_results.json'}")
    return results


if __name__ == "__main__":
    evaluate()
