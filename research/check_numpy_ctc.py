"""Do the PyTorch and NumPy CTC backends give the same answers?

Decodes a fixed sample of cached clips with the final configuration twice,
once per backend, and compares the returned verse ranges.

    ./.venv/bin/python research/check_numpy_ctc.py
"""
from __future__ import annotations

import dataclasses
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, get_logprobs, load_corpus, write_json  # noqa: E402
import decoder  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402


def main():
    import torch
    torch.set_num_threads(1)
    rng = random.Random(5)
    st = load_corpus("stress_test")
    clips = load_corpus("set_a") + rng.sample(load_corpus("personal193"), 30)
    for cat in ("single", "degraded", "boundary", "long", "long_cut"):
        clips += rng.sample([s for s in st if s["category"] == cat], 24)
    clips += rng.sample(load_corpus("hard_test"), 60)
    a_cfg = CONFIGS[FINAL]
    b_cfg = dataclasses.replace(a_cfg, ctc_backend="numpy")
    same, diff, ta, tb = 0, [], 0.0, 0.0
    for s in clips:
        lp = get_logprobs(s)
        t0 = time.perf_counter(); a = decoder.decode(lp, a_cfg); t1 = time.perf_counter()
        b = decoder.decode(lp, b_cfg); t2 = time.perf_counter()
        ta += t1 - t0; tb += t2 - t1
        ka = (a["surah"], a["ayah"], a.get("ayah_end")); kb = (b["surah"], b["ayah"], b.get("ayah_end"))
        if ka == kb:
            same += 1
        else:
            diff.append({"id": f"{s['corpus']}/{s['id']}", "torch": ka, "numpy": kb})
    out = {"clips": len(clips), "identical": same, "different": diff,
           "torch_decode_s": ta, "numpy_decode_s": tb}
    write_json(RESULTS / "numpy_ctc_parity.json", out)
    print(out)


if __name__ == "__main__":
    main()
