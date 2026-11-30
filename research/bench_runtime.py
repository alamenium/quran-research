"""Speed, memory and size of each runtime on one fixed clip list.

Runtimes run one after another, each in a fresh process (bench_worker.py), on
an otherwise idle machine. The clip list is a fixed-seed sample of WAV/MP3
files: 40 v2+v3 clips, 40 personal recordings, 40 held-out stress clips
(8 per category).

    ./.venv/bin/python research/bench_runtime.py [runtime ...]
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, RESULTS, load_corpus, score_sample, write_json  # noqa: E402

RUNTIMES = ["nemo_original", "nemo_final", "lite_fp32", "lite_int8m", "lite_int8c"]


def clip_list():
    rng = random.Random(7)
    ok = lambda s: s["path"].lower().endswith((".wav", ".mp3"))  # noqa: E731
    reg = [s for c in ("v2", "v3") for s in load_corpus(c) if ok(s)]
    per = [s for s in load_corpus("personal193") if ok(s)]
    st = load_corpus("stress_test")
    out = rng.sample(reg, 40) + rng.sample(per, 40)
    for cat in ("single", "degraded", "boundary", "long", "long_cut"):
        out += rng.sample([s for s in st if s["category"] == cat], 8)
    return out


def main(runtimes, run=True):
    clips = clip_list()
    cl_path = RESULTS / "bench_clips.json"
    write_json(cl_path, [{"id": s["id"], "corpus": s["corpus"], "path": s["path"]} for s in clips])
    truth = {(s["corpus"], s["id"]): s for s in clips}
    summary = {}
    for rt in runtimes:
        out = RESULTS / f"bench_{rt}.json"
        if run:
            print("running", rt, flush=True)
            subprocess.run([str(REPO / ".venv" / "bin" / "python"), str(REPO / "research" / "bench_worker.py"),
                            rt, str(cl_path), str(out)], check=True,
                           stderr=subprocess.DEVNULL)
        r = json.load(open(out))
        rows = r["rows"][1:]                      # first clip is the cold call
        tot = np.array([x["total_s"] for x in rows])
        dur = np.array([x["audio_s"] for x in rows])
        seq = [score_sample(truth[(x["corpus"], x["id"])],
                            {"surah": x["pred"][0], "ayah": x["pred"][1], "ayah_end": x["pred"][2]})["seq"]
               for x in r["rows"]]
        fb = [x for x in rows if x["source"] == "ctc"]
        summary[rt] = {
            "process_to_ready_s": r["process_to_ready_s"],
            "process_to_first_answer_s": r["process_to_first_answer_s"],
            "warm_median_s": float(np.median(tot)), "warm_p95_s": float(np.quantile(tot, 0.95)),
            "warm_mean_s": float(tot.mean()),
            "rtf_median": float(np.median(tot / dur)),
            "encoder_median_s": float(np.median([x["encoder_s"] for x in rows])),
            "decode_median_s": float(np.median([x["decode_s"] for x in rows])),
            "decode_p95_s": float(np.quantile([x["decode_s"] for x in rows], 0.95)),
            "fallback_n": len(fb),
            "fallback_decode_median_s": float(np.median([x["decode_s"] for x in fb])) if fb else None,
            "load_median_s": float(np.median([x["load_s"] for x in rows])),
            "peak_rss_mib": r["peak_rss_bytes"] / 2 ** 20,
            "model_mib": r["model_bytes"] / 2 ** 20,
            "site_packages_mib": r["site_packages"]["total_bytes"] / 2 ** 20,
            "site_packages_top": [(k, round(v / 2 ** 20, 1)) for k, v in r["site_packages"]["top"][:8]],
            "seq_acc": float(np.mean(seq)), "n": len(seq),
        }
        print(json.dumps(summary[rt], indent=1), flush=True)
    prev = RESULTS / "bench_summary.json"
    old = json.load(open(prev)) if prev.exists() else {}
    old.update(summary)
    write_json(prev, old)


if __name__ == "__main__":
    # --summarize: rebuild bench_summary.json from existing bench_<runtime>.json files
    args = [a for a in sys.argv[1:] if a != "--summarize"]
    main(args or RUNTIMES, run="--summarize" not in sys.argv)
