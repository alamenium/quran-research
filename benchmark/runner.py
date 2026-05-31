"""Minimal, self-contained benchmark runner for the `ours/` project.

Scores our experiments' predict() output against a corpus manifest, with the
same metrics as upstream offline-tarteel (recall / precision / sequence accuracy)
but without depending on Yazin's framework. predict()-only experiments are
called directly; the emitted surah/ayah/ayah_end span is what gets scored.

Usage:
    ./.venv/bin/python -m benchmark.runner --experiment fastconformer-ctc-direct
    ./.venv/bin/python -m benchmark.runner --experiment fastconformer-ctc-direct --corpus test_corpus_neana
"""
import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.scoring import score_sequence, predict_to_emissions  # noqa: E402

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = Path(__file__).parent / "results"

EXPERIMENT_REGISTRY = {
    # c2c-direct = the FastConformer CTC-direct method (the winner; deployed to
    # Cloud Run as service "c2c-direct"). Alias kept for the old name.
    "c2c-direct": EXPERIMENTS_DIR / "c2c-direct" / "run.py",
    "fastconformer-ctc-direct": EXPERIMENTS_DIR / "c2c-direct" / "run.py",
    "embedding-retrieval": EXPERIMENTS_DIR / "embedding-retrieval" / "run.py",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(experiment: str, corpus: str):
    corpus_dir = Path(__file__).parent / corpus
    manifest = json.load(open(corpus_dir / "manifest.json"))["samples"]
    mod = _load_module(experiment.replace("-", "_"), EXPERIMENT_REGISTRY[experiment])

    # Warmup (model load) excluded from latency.
    try:
        mod.predict(str(corpus_dir / manifest[0]["file"]))
    except Exception as e:  # noqa: BLE001
        print(f"warmup failed: {e}")

    tot_r = tot_p = tot_s = 0.0
    latencies = []
    per_sample = []
    for s in manifest:
        expected = s.get("expected_verses", [{"surah": s["surah"], "ayah": s["ayah"]}])
        t0 = time.perf_counter()
        try:
            result = mod.predict(str(corpus_dir / s["file"]))
            emissions = predict_to_emissions(result)
        except Exception as e:  # noqa: BLE001
            print(f"  error on {s['id']}: {e}")
            emissions = []
        dt = time.perf_counter() - t0

        sc = score_sequence(expected, emissions)
        for alt in s.get("also_accept", []):
            asc = score_sequence(alt, emissions)
            if asc["sequence_accuracy"] > sc["sequence_accuracy"]:
                sc = asc
        tot_r += sc["recall"]; tot_p += sc["precision"]; tot_s += sc["sequence_accuracy"]
        latencies.append(dt)
        per_sample.append({"id": s["id"], "expected": expected,
                           "predicted": emissions, **sc, "latency": dt})

    n = len(manifest)
    size = 0
    try:
        size = mod.model_size()
    except Exception:
        pass
    summary = {
        "name": experiment, "corpus": corpus, "total": n,
        "recall": tot_r / n, "precision": tot_p / n, "sequence_accuracy": tot_s / n,
        "avg_latency": sum(latencies) / n, "model_size": size,
        "per_sample": per_sample,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out = RESULTS_DIR / f"{ts}_{experiment}_{corpus}.json"
    json.dump([summary], open(out, "w"), ensure_ascii=False, indent=2, default=str)

    print(f"\n{experiment}  [{corpus}, n={n}]")
    print(f"  recall={summary['recall']:.1%}  precision={summary['precision']:.1%}  "
          f"seqAcc={summary['sequence_accuracy']:.1%}  "
          f"latency={summary['avg_latency']:.2f}s  size={size/1e6:.0f}MB")
    print(f"  -> {out}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, choices=list(EXPERIMENT_REGISTRY))
    ap.add_argument("--corpus", default="test_corpus_neana")
    a = ap.parse_args()
    run(a.experiment, a.corpus)


if __name__ == "__main__":
    main()
