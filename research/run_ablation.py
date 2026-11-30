"""Score decoder configurations on cached log-probs.

    ./.venv/bin/python research/run_ablation.py --configs original gate ... \
        --corpora v1 v2 ... --out ablation_main

Writes research/results/<out>.json: per-config, per-corpus and per-category
aggregates, plus every prediction so later scripts (verifier, figures) can use
them without decoding again.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REGRESSION_CORPORA, RESULTS, STRESS_CORPORA, aggregate,  # noqa: E402
                    get_logprobs, load_corpus, score_sample, write_json)
import decoder  # noqa: E402
from configs import CONFIGS  # noqa: E402

KEEP = ("surah", "ayah", "ayah_end", "score", "source", "passage", "transcript",
        "T", "base_score", "base_span", "gate_open", "n_candidates", "best_loss",
        "best_norm_loss", "best_len", "margin", "margin_norm", "n_ranked", "error")


def _init():
    import torch
    torch.set_num_threads(1)


def _one(args):
    cfg_name, sample, tag = args
    lp = get_logprobs(sample, tag)
    t0 = time.perf_counter()
    try:
        r = decoder.decode(lp, CONFIGS[cfg_name])
    except Exception as e:  # noqa: BLE001  keep the pool alive, record the failure
        r = {"surah": 0, "ayah": 0, "ayah_end": None, "error": repr(e)[:200]}
    dt = time.perf_counter() - t0
    sc = score_sample(sample, r)
    pred = {k: r.get(k) for k in KEEP}
    pred["decode_s"] = dt
    return cfg_name, sample["corpus"], sample["id"], sample["category"], sample["speaker"], pred, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--corpora", nargs="+", default=REGRESSION_CORPORA + STRESS_CORPORA)
    ap.add_argument("--out", default="ablation")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tag", default="nemo", help="log-prob cache: nemo | onnx_<variant>")
    a = ap.parse_args()
    samples = [s for c in a.corpora for s in load_corpus(c)]
    jobs = [(c, s, a.tag) for c in a.configs for s in samples]
    with Pool(a.procs, initializer=_init) as pool:
        rows = list(pool.imap_unordered(_one, jobs, chunksize=2))
    res = {"configs": a.configs, "corpora": a.corpora, "tag": a.tag,
           "summary": {}, "predictions": {}}
    for cfg in a.configs:
        by_c = defaultdict(list); by_cc = defaultdict(list)
        preds = {}
        for c, corpus, sid, cat, spk, pred, sc in rows:
            if c != cfg:
                continue
            by_c[corpus].append(sc); by_cc[(corpus, cat)].append(sc)
            preds[f"{corpus}/{sid}"] = {**pred, **{f"sc_{k}": v for k, v in sc.items()},
                                        "category": cat, "speaker": spk}
        res["summary"][cfg] = {
            "by_corpus": {k: aggregate(v) for k, v in by_c.items()},
            "by_category": {f"{k[0]}/{k[1]}": aggregate(v) for k, v in by_cc.items()},
        }
        res["predictions"][cfg] = preds
        line = "  ".join(f"{k}={v['seq']*100:.1f}" for k, v in res["summary"][cfg]["by_corpus"].items())
        print(f"{cfg:28s} {line}", flush=True)
    write_json(RESULTS / f"{a.out}.json", res)


if __name__ == "__main__":
    main()
