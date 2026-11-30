"""Decoder-only timing on identical inputs.

End-to-end runs in separate processes differ by tens of milliseconds in the
encoder alone, which hides the decoder's share. Here both decoders run in one
process, single-threaded, on the same cached log-probs, alternating clip by
clip, three passes; the median of the three timings is kept per clip. Clips:
v1, v2, 100 each from v3, Neana and personal, 24 per stress-test type (seed 3).

    ./.venv/bin/python research/bench_decode.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, get_logprobs, load_corpus, write_json  # noqa: E402
import decoder  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402


def main():
    import torch
    torch.set_num_threads(1)
    import random
    rng = random.Random(3)
    clips = load_corpus("set_a") + load_corpus("set_b")
    for c in ("set_c", "neana", "personal193"):
        clips += rng.sample(load_corpus(c), 100)
    st = load_corpus("stress_test")
    for cat in ("single", "degraded", "boundary", "long", "long_cut"):
        clips += rng.sample([s for s in st if s["category"] == cat], 24)
    cfgs = {"v2_c2c": CONFIGS["v2_c2c"], "v3_passage": CONFIGS[FINAL]}
    lps = [get_logprobs(s) for s in clips]
    for name, cfg in cfgs.items():               # warm caches (indexes, tokenizer)
        decoder.decode(lps[0], cfg)
    times = {k: [[] for _ in clips] for k in cfgs}
    paths = {k: [None] * len(clips) for k in cfgs}
    for rep in range(3):
        for i, lp in enumerate(lps):
            for name in (("v2_c2c", "v3_passage") if (i + rep) % 2 == 0 else ("v3_passage", "v2_c2c")):
                t0 = time.perf_counter()
                r = decoder.decode(lp, cfgs[name])
                times[name][i].append(time.perf_counter() - t0)
                paths[name][i] = r.get("source")
    out = {}
    for name in cfgs:
        t = np.array([np.median(x) for x in times[name]])
        fb = np.array([p == "ctc" for p in paths[name]])
        out[name] = {
            "n": len(t), "median_ms": 1000 * float(np.median(t)), "p95_ms": 1000 * float(np.quantile(t, 0.95)),
            "mean_ms": 1000 * float(t.mean()), "max_ms": 1000 * float(t.max()),
            "fallback_n": int(fb.sum()),
            "fallback_median_ms": 1000 * float(np.median(t[fb])) if fb.any() else None,
            "fallback_p95_ms": 1000 * float(np.quantile(t[fb], 0.95)) if fb.any() else None,
            "text_median_ms": 1000 * float(np.median(t[~fb])) if (~fb).any() else None,
            "stress_long_median_ms": 1000 * float(np.median([t[i] for i, s in enumerate(clips)
                                                              if s["category"] in ("long", "long_cut")])),
        }
        print(name, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out[name].items()})
    write_json(RESULTS / "bench_decode.json", out)


if __name__ == "__main__":
    main()
