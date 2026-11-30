"""Dataset statistics, recogniser error rates and a label check.

1. Per group and use (Real/Stress/Hard x tune/train/test): clips, hours,
   mean and median duration, unique verses, multi-verse clips, reciters, and
   candidates rejected while the constructed clips were sampled
   (results/build_rejections.json from build_stress.py --dry-run).
2. Word and character error rate of the acoustic model's greedy transcript
   on clips that contain whole verses, against the verses in standard
   spelling (both sides normalised the same way).
3. Label check for Set C's TLOG clips, whose labels were assigned by a
   transcript-matching filter: agreement of TrueVerse v3-passage's answer with
   the label, by match-ratio band.

    ./.venv/bin/python research/data_stats.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from Levenshtein import distance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, REPO, RESULTS, get_logprobs, load_corpus, write_json  # noqa: E402
import decoder  # noqa: E402
import equivalence  # noqa: E402
from configs import FINAL  # noqa: E402
from shared.normalizer import normalize_arabic  # noqa: E402

GROUPS = [
    ("Real", "tune", ["set_a"]),
    ("Real", "test", ["set_b", "set_c", "neana", "personal193"]),
    ("Stress", "tune", ["stress_dev"]),
    ("Stress", "train", ["stress_train"]),
    ("Stress", "test", ["stress_test"]),
    ("Hard", "train", ["hard_train"]),
    ("Hard", "test", ["hard_test"]),
]
WHOLE = {"single", "degraded", "long", "noisy", "tempo", "?", "short", "medium", "multi"}


def meta(corpus):
    return json.load(open(CACHE / "nemo" / corpus / "_meta.json"))


def known_reciters(samples):
    """Reciters we can name. RetaSy, TLOG and user clips carry no speaker ID,
    and Sets A and B do not record which EveryAyah reciter a clip is from."""
    names, unknown = set(), 0
    for s in samples:
        src = s["source"]
        if s["corpus"].startswith(("stress", "hard")) or src == "neana":
            names.add(s["speaker"])
        elif src == "everyayah" and s["corpus"] == "set_c":
            names.add(s["speaker"])
        else:
            unknown += 1
    return len(names), unknown


def stats_table():
    rows = []
    for group, use, corpora in GROUPS:
        S = [s for c in corpora for s in load_corpus(c)]
        dur = np.array([meta(s["corpus"])[s["id"]]["duration_s"] for s in S])
        verses = {tuple(v) for s in S for v in s["expected"]}
        rec, unknown = known_reciters(S)
        rows.append({"group": group, "use": use, "corpora": corpora, "clips": len(S),
                     "hours": float(dur.sum() / 3600), "mean_s": float(dur.mean()),
                     "median_s": float(np.median(dur)), "unique_verses": len(verses),
                     "multi_verse": sum(1 for s in S if len(s["expected"]) > 1),
                     "named_reciters": rec, "clips_without_speaker_id": unknown})
    return rows


def std_reference(expected):
    idx = decoder.passage_index(True)
    s, a, b = expected[0][0], expected[0][1], expected[-1][1]
    w0, w1 = idx.verse_start[(s, a)], idx.verse_end[(s, b)]
    return " ".join(idx.std[False][w0:w1 + 1])


def _words_to_chars(a, b):
    vocab = {}
    enc = lambda ws: "".join(chr(0xE000 + vocab.setdefault(w, len(vocab))) for w in ws)  # noqa: E731
    return enc(a), enc(b)


def error_rates():
    out = {}
    for group, use, corpora in GROUPS:
        if use != "test":
            continue
        ce = cn = we = wn = n = 0
        for c in corpora:
            for s in load_corpus(c):
                e = s["expected"]
                if s["category"] not in WHOLE or any(x[0] != e[0][0] for x in e):
                    continue
                hyp = normalize_arabic(decoder.greedy_decode(get_logprobs(s)))
                ref = normalize_arabic(std_reference(e))
                ce += distance(hyp.replace(" ", ""), ref.replace(" ", ""))
                cn += len(ref.replace(" ", ""))
                h, r = _words_to_chars(hyp.split(), ref.split())
                we += distance(h, r)
                wn += len(ref.split())
                n += 1
        out[f"{group} {use}"] = {"clips": n, "cer": ce / cn, "wer": we / wn}
        print(group, use, out[f"{group} {use}"], flush=True)
    return out


def label_check():
    man = json.load(open(REPO / "v1-textmatch" / "benchmark" / "test_corpus_v3" / "manifest.json"))["samples"]
    ratio = {m["id"]: m["ratio"] for m in man if m.get("source") == "tlog"}
    preds = json.load(open(RESULTS / "ablation_test.json"))["predictions"][FINAL]
    S = {s["id"]: s for s in load_corpus("set_c")}
    bands = [(0.75, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]
    out = []
    for lo, hi in bands:
        ids = [i for i, r in ratio.items() if lo <= r < hi]
        agree = sum(1 for i in ids if preds[f"set_c/{i}"]["sc_seq"] == 1
                    or equivalence.equivalent(S[i]["expected"], preds[f"set_c/{i}"]))
        out.append({"band": [lo, min(hi, 1.0)], "clips": len(ids), "agree": agree})
    return {"clips": len(ratio), "bands": out}


def main():
    res = {"groups": stats_table()}
    for r in res["groups"]:
        print(r)
    p = RESULTS / "build_rejections.json"
    res["rejections"] = json.load(open(p)) if p.exists() else None
    res["error_rates"] = error_rates()
    res["label_check"] = label_check()
    print(res["label_check"])
    write_json(RESULTS / "data_stats.json", res)


if __name__ == "__main__":
    main()
