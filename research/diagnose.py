"""Why does TrueVerse v2-c2c miss? For every clip whose exact ordered sequence is
wrong, put the miss in one bin:

  gate        greedy-text match was >= 0.80, so the wrong text answer was
              accepted without acoustic rescoring
  absent      the correct verse range never entered the candidate list
  screened    it was a candidate but the 2|z|+1 <= T screen removed it
  ranked      it was scored by CTC and lost to a wrong candidate
  no_output   nothing was decoded

    ./.venv/bin/python research/diagnose.py [config-name]
"""
from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (REGRESSION_CORPORA, RESULTS, STRESS_CORPORA, get_logprobs,  # noqa: E402
                    load_corpus, score_sample, write_json)
import decoder  # noqa: E402
from configs import CONFIGS  # noqa: E402

CFG = None


def _targets(sample):
    alts = [sample["expected"]] + sample.get("also_accept", [])
    out = []
    for e in alts:
        if e and all(x[0] == e[0][0] for x in e):
            out.append((e[0][0], e[0][1], e[-1][1]))
    return out


def one(sample):
    lp = get_logprobs(sample)
    r = decoder.decode(lp, CFG, trace=True)
    sc = score_sample(sample, r)
    row = {"corpus": sample["corpus"], "id": sample["id"], "category": sample["category"],
           "expected": sample["expected"],
           "pred": (r["surah"], r["ayah"], r.get("ayah_end")), "seq": sc["seq"],
           "recall": sc["recall"], "precision": sc["precision"],
           "source": r.get("source"), "base_score": r.get("base_score"),
           "transcript": r.get("transcript", "")[:200], "T": r.get("T")}
    if sc["seq"] == 1.0:
        row["bin"] = "correct"
        return row
    if r["surah"] == 0:
        row["bin"] = "no_output"
        return row
    if r.get("source") == "text":
        row["bin"] = "gate"
        return row
    tgts = set(_targets(sample))
    cands = r.get("_candidates") or []
    hit = [c for c in cands if (c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"]) in tgts]
    if not hit:
        row["bin"] = "absent"
        return row
    if not any(c.get("feasible") for c in hit):
        row["bin"] = "screened"
        row["min_frames_needed"] = min(decoder.ctc_min_frames(decoder.text_to_ids(c["ctc_text"])) for c in hit)
        row["strict_frames_needed"] = min(2 * len(decoder.text_to_ids(c["ctc_text"])) + 1 for c in hit)
        return row
    ranked = r.get("_ranked") or []
    keys = [(c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"]) for c in ranked]
    rank = next((i for i, k in enumerate(keys) if k in tgts), None)
    row["bin"] = "ranked"
    row["rank"] = rank
    if rank is not None:
        row["score_gap"] = ranked[0]["final_score"] - ranked[rank]["final_score"]
    return row


def init(cfg_name):
    global CFG
    CFG = CONFIGS[cfg_name]


def main(cfg_name="v2_c2c", corpora=None):
    corpora = corpora or REGRESSION_CORPORA + STRESS_CORPORA
    samples = [s for c in corpora for s in load_corpus(c)]
    with Pool(6, initializer=init, initargs=(cfg_name,)) as pool:
        rows = pool.map(one, samples, chunksize=4)
    summary = {}
    for c in corpora:
        rr = [r for r in rows if r["corpus"] == c]
        summary[c] = dict(Counter(r["bin"] for r in rr))
        print(c, summary[c])
    write_json(RESULTS / f"diagnosis_{cfg_name}.json", {"summary": summary, "rows": rows})


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["v2_c2c"]), corpora=sys.argv[2:] or None)
