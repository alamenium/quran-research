"""Phase III exploratory analysis.

Text side
  * characters in the cleaned Quran text that the acoustic model's vocabulary
    cannot spell, and how many verses they put an <unk> into
  * verses that are word-for-word identical to another verse
  * verses that contain at least one word bigram found in no other verse
Audio side (every cached evaluation clip)
  * how often the model writes vowel marks (fraction of letters followed by a
    haraka in the greedy output)
  * speech rate: target tokens per output frame, against the 0.5 limit implied
    by the original 2|z|+1 <= T screen
  * per-token CTC loss of the labelled verse under the original target and
    under the orthography-matched target

    ./.venv/bin/python research/eda.py
"""
from __future__ import annotations

import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLANK_ID, FRAME_SEC, REGRESSION_CORPORA, RESULTS, STRESS_CORPORA,  # noqa: E402
                    get_logprobs, load_corpus, write_json)
import decoder  # noqa: E402
import equivalence  # noqa: E402
from decoder import Config  # noqa: E402

OLD = Config()
NEW = Config(text_fix=True, ctc_target="ortho", feasibility="exact")


def _init():
    import torch
    torch.set_num_threads(1)


def text_side():
    d0 = decoder.db(False)
    sp = decoder.sp()
    pieces = set("".join(sp.id_to_piece(i) for i in range(sp.get_piece_size())))
    chars = Counter()
    for v in d0.verses:
        chars.update(v["text_clean"])
    missing = {f"U+{ord(c):04X}": n for c, n in chars.items() if c not in pieces and c != " "}
    unk = sum(1 for v in d0.verses if sp.unk_id() in sp.encode_as_ids(v["text_clean"]))
    unk_fixed = sum(1 for v in decoder.db(True).verses
                    if sp.unk_id() in sp.encode_as_ids(v["text_clean"]))
    # identical verses (fixed text, basmala stripped)
    groups = Counter(equivalence.range_text(v["surah"], v["ayah"], v["ayah"]) for v in d0.verses)
    in_dup = sum(n for n in groups.values() if n > 1)
    n_groups = sum(1 for n in groups.values() if n > 1)
    largest = max(groups.values())
    # distinctive bigrams
    big = Counter()
    per_verse = []
    for v in decoder.db(True).verses:
        w = equivalence.range_text(v["surah"], v["ayah"], v["ayah"]).split()
        bg = set(zip(w, w[1:]))
        per_verse.append(bg)
        big.update(bg)
    has_unique = sum(1 for bg in per_verse if any(big[b] == 1 for b in bg))
    return {
        "verses": len(d0.verses),
        "index_words": decoder.passage_index(True).n,
        "chars_missing_from_vocab": missing,
        "verses_with_unk_original": unk,
        "verses_with_unk_fixed": unk_fixed,
        "verses_in_identical_groups": in_dup,
        "identical_groups": n_groups,
        "largest_identical_group": largest,
        "verses_with_unique_bigram": has_unique,
    }


def one(sample):
    lp = get_logprobs(sample)
    T = lp.shape[0]
    v = decoder.vocab()
    raw = "".join(v.get(str(int(i)), "") for i in lp.argmax(-1) if int(i) != BLANK_ID)
    letters = sum(1 for ch in raw if "ء" <= ch <= "ي")
    marks = sum(1 for ch in raw if "ً" <= ch <= "ْ")
    row = {"corpus": sample["corpus"], "id": sample["id"], "category": sample["category"],
           "T": T, "duration_s": T * FRAME_SEC, "vowel_frac": marks / max(1, letters),
           "blank_frac": float((lp.argmax(-1) == BLANK_ID).mean())}
    # the model's own greedy token sequence as a CTC target: a floor for the loss
    import torch
    import torch.nn.functional as F
    ids, prev = [], -1
    for i in lp.argmax(-1):
        i = int(i)
        if i != prev and i != BLANK_ID:
            ids.append(i)
        prev = i
    if ids:
        l = F.ctc_loss(torch.from_numpy(lp).unsqueeze(1), torch.tensor(ids)[None], torch.tensor([T]),
                       torch.tensor([len(ids)]), blank=BLANK_ID, reduction="sum")
        row["loss_own"] = float(l) / len(ids)
    e = sample["expected"]
    if all(x[0] == e[0][0] for x in e):
        s, a, b = e[0][0], e[0][1], e[-1][1]
        for tag, cfg in (("old", OLD), ("new", NEW)):
            d = decoder.db(cfg.text_fix)
            span = decoder._make_span(d, s, a, b) if b > a else dict(d.get_verse(s, a))
            span.update({"surah": s, "ayah": a, "ayah_end": b})
            span["ctc_text"] = span.get("ctc_text") or span["text_clean"]
            if sample["category"] in ("boundary", "long_cut"):
                continue                       # partial verses: full text is not the truth
            r = decoder.ctc_rerank(lp, [span], cfg)
            row[f"loss_{tag}"] = r[0]["ctc_norm_loss"] if r else None
            if tag == "old":
                ids = decoder.text_to_ids(span["ctc_text"])
                row["tokens_per_frame"] = len(ids) / T
                row["strict_ok"] = 2 * len(ids) + 1 <= T
                row["exact_ok"] = decoder.ctc_min_frames(ids) <= T
    return row


def main():
    import pandas as pd
    res = {"text": text_side()}
    print(res["text"])
    samples = [s for c in REGRESSION_CORPORA + STRESS_CORPORA for s in load_corpus(c)]
    with Pool(6, initializer=_init) as pool:
        rows = list(pool.imap(one, samples, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "eda_clips.csv", index=False)
    lo = df.dropna(subset=["loss_old", "loss_new"])
    res["audio"] = {
        "clips": int(len(df)),
        "vowelled_clips_frac": float((df.vowel_frac >= 0.25).mean()),
        "plain_clips_frac": float((df.vowel_frac <= 0.03).mean()),
        "loss_clips": int(len(lo)),
        "loss_old_median": float(lo.loss_old.median()), "loss_new_median": float(lo.loss_new.median()),
        "loss_own_median": float(lo.loss_own.median()),
        "loss_old_p90": float(lo.loss_old.quantile(0.9)), "loss_new_p90": float(lo.loss_new.quantile(0.9)),
        "tokens_per_frame_max": float(df.tokens_per_frame.max()),
        "tokens_per_frame_p99": float(df.tokens_per_frame.quantile(0.99)),
        "strict_screen_fails": int((~df.strict_ok.fillna(True).astype(bool)).sum()),
        "exact_screen_fails": int((~df.exact_ok.fillna(True).astype(bool)).sum()),
        "vowelled_by_corpus": df.groupby("corpus").vowel_frac.apply(lambda x: float((x >= 0.25).mean())).to_dict(),
    }
    print(res["audio"])
    write_json(RESULTS / "eda.json", res)


if __name__ == "__main__":
    main()
