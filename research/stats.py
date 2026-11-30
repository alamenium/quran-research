"""Paired comparison of the original and final decoders on the same clips.

For each corpus: exact McNemar test on per-clip exact-sequence correctness
(two-sided binomial test on the discordant pairs), and a 95% bootstrap
interval for the accuracy difference that resamples speakers (reciters, or
individual RetaSy contributors), not clips, 10,000 times.

    ./.venv/bin/python research/stats.py [ablation_test]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, write_json  # noqa: E402
from configs import FINAL  # noqa: E402


def main(name="ablation_test", a="original", b=FINAL, reps=10000, seed=0):
    ab = json.load(open(RESULTS / f"{name}.json"))
    pa, pb = ab["predictions"][a], ab["predictions"][b]
    by_corpus = defaultdict(list)
    for k in pa:
        corpus = k.split("/", 1)[0]
        by_corpus[corpus].append((pa[k]["speaker"], pa[k]["sc_seq"], pb[k]["sc_seq"], pa[k]["category"]))
    rng = np.random.default_rng(seed)
    out = {}

    def summarise(rows):
        x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
        only_b = int(((y == 1) & (x < 1)).sum()); only_a = int(((x == 1) & (y < 1)).sum())
        p = binomtest(only_b, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        spk = defaultdict(list)
        for r in rows:
            spk[r[0]].append(r)
        keys = list(spk)
        diffs = []
        for _ in range(reps):
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            rr = [r for i in pick for r in spk[keys[i]]]
            diffs.append(np.mean([r[2] for r in rr]) - np.mean([r[1] for r in rr]))
        return {"n": len(rows), "speakers": len(keys),
                "acc_a": float(x.mean()), "acc_b": float(y.mean()),
                "diff": float(y.mean() - x.mean()),
                "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                "only_a": only_a, "only_b": only_b, "mcnemar_p": float(p)}

    for corpus, rows in by_corpus.items():
        out[corpus] = summarise(rows)
        if corpus.startswith(("stress", "hard")):
            for cat in sorted({r[3] for r in rows}):
                out[f"{corpus}/{cat}"] = summarise([r for r in rows if r[3] == cat])
    reg = [r for c, rows in by_corpus.items() if not c.startswith(("stress", "hard")) and c != "mixed100"
           for r in rows]
    if reg:
        out["regression_pooled"] = summarise(reg)
    write_json(RESULTS / f"stats_{name}.json", {"a": a, "b": b, "reps": reps, "results": out})
    for k, v in out.items():
        print(f"{k:28s} n={v['n']:4d} {v['acc_a']*100:5.1f} -> {v['acc_b']*100:5.1f}  "
              f"diff={v['diff']*100:+5.1f} [{v['ci95'][0]*100:+.1f},{v['ci95'][1]*100:+.1f}]  "
              f"+{v['only_b']}/-{v['only_a']} p={v['mcnemar_p']:.2g}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
