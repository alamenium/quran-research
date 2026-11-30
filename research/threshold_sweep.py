"""Sensitivity of TrueVerse v3-passage to the text-match threshold (0.80).

Above the threshold (and with the aligner agreeing) the text match is accepted
without acoustic rescoring. The sweep runs on the tuning data only (stress_dev
and Set A) and records exact sequence accuracy, the share of clips sent to
rescoring, and the mean decode time (six parallel workers, so times are
relative). 1.01 means "always rescore".

    ./.venv/bin/python research/threshold_sweep.py
"""
from __future__ import annotations

import dataclasses
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, get_logprobs, load_corpus, score_sample, write_json  # noqa: E402
import decoder  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01]


def _init():
    import torch
    torch.set_num_threads(1)


def one(args):
    thr, s = args
    cfg = dataclasses.replace(CONFIGS[FINAL], threshold=thr)
    lp = get_logprobs(s)
    t0 = time.perf_counter()
    r = decoder.decode(lp, cfg)
    return thr, s["corpus"], score_sample(s, r)["seq"], bool(r.get("gate_open")), time.perf_counter() - t0


def main():
    clips = load_corpus("stress_dev") + load_corpus("set_a")
    with Pool(6, initializer=_init) as pool:
        rows = list(pool.imap_unordered(one, [(t, s) for t in THRESHOLDS for s in clips], chunksize=2))
    out = {}
    for t in THRESHOLDS:
        rr = [r for r in rows if r[0] == t]
        out[f"{t:.2f}"] = {
            "n": len(rr),
            "accuracy": float(np.mean([r[2] for r in rr])),
            "stress_dev_accuracy": float(np.mean([r[2] for r in rr if r[1] == "stress_dev"])),
            "set_a_accuracy": float(np.mean([r[2] for r in rr if r[1] == "set_a"])),
            "rescored_share": float(np.mean([r[3] for r in rr])),
            "mean_decode_ms": 1000 * float(np.mean([r[4] for r in rr])),
        }
        print(t, {k: round(v, 3) for k, v in out[f"{t:.2f}"].items()}, flush=True)
    write_json(RESULTS / "threshold_sweep.json", out)


if __name__ == "__main__":
    main()
