"""Answer-verifier dataset: one row per clip, decoded with the final
configuration. Features are signals the decoder already has when it answers;
nothing here looks at the label, filename or manifest.

Labels
  error_strict  exact ordered sequence wrong (upstream metric)
  error         wrong even after allowing a word-for-word identical location

    ./.venv/bin/python research/features.py [corpus ...]
"""
from __future__ import annotations

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from Levenshtein import ratio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLANK_ID, FRAME_SEC, HARD_CORPORA, REGRESSION_CORPORA, RESULTS,  # noqa: E402
                    STRESS_CORPORA, TRAIN_CORPORA, get_logprobs, load_corpus, score_sample)
import decoder  # noqa: E402
import equivalence  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402

CFG = CONFIGS[FINAL]


def _init():
    import torch
    torch.set_num_threads(1)


def acoustic_stats(lp: np.ndarray) -> dict:
    p = np.exp(lp)
    arg = lp.argmax(-1)
    nonblank = arg != BLANK_ID
    mx = p.max(-1)
    ent = -(p * lp).sum(-1)
    return {
        "blank_frac": float(1 - nonblank.mean()),
        "conf_nonblank": float(mx[nonblank].mean()) if nonblank.any() else 0.0,
        "conf_min_decile": float(np.quantile(mx[nonblank], 0.1)) if nonblank.sum() > 3 else 0.0,
        "entropy_mean": float(ent.mean()),
    }


def compute_features(lp: np.ndarray, r: dict, cfg=None) -> dict | None:
    """Verifier features for one decoded clip (r = decoder.decode(..., trace=True)).
    Returns None when the decoder gave no answer."""
    cfg = cfg or CFG
    if not r.get("surah"):
        return None
    T = lp.shape[0]
    tr = r.get("transcript", "")
    base = r.get("_base") or {}
    base_text = base.get("text_clean", "")
    # text margin: best runner-up single verse whose words differ from the match
    ru = [x for x in base.get("runners_up", [])
          if equivalence.range_text(x["surah"], x["ayah"], x["ayah"]) != base_text]
    text_margin = float(r.get("base_score", 0.0)) - (ru[0]["score"] if ru else 0.0)
    a, b = r["ayah"], r.get("ayah_end") or r["ayah"]
    chosen_text = equivalence.range_text(r["surah"], a, b)
    # CTC evidence for the chosen answer, also when the text gate answered
    cand = {"surah": r["surah"], "ayah": a, "ayah_end": b, "ctc_text": chosen_text,
            "text_clean": chosen_text}
    if r.get("passage"):
        best = r["_ranked"][0]
        cand.update({"w0": best["w0"], "w1": best["w1"]})
    rk = decoder.ctc_rerank(lp, [cand], cfg)
    loss = rk[0]["ctc_loss"] if rk else float("nan")
    L = rk[0]["ctc_len"] if rk else 0
    return {
        "no_answer": 0,
        "duration_s": T * FRAME_SEC,
        "gate_open": int(bool(r.get("gate_open"))),
        "passage": int(bool(r.get("passage"))),
        "base_score": float(r.get("base_score", 0.0)),
        "base_span": int(r.get("base_span", 0)),
        "text_margin": text_margin,
        "log_candidates": math.log1p(r.get("n_candidates", 0)),
        "pred_span": b - a + 1,
        "same_text_locations": len(equivalence.same_text_locations(r["surah"], a, b)),
        "transcript_words": len(tr.split()),
        "chars_per_sec": len(tr.replace(" ", "")) / max(0.1, T * FRAME_SEC),
        "chosen_loss_per_token": (loss / L) if L else float("nan"),
        "chosen_loss_per_frame": loss / T if math.isfinite(loss) else float("nan"),
        "tokens_per_frame": L / T,
        "ctc_margin": r.get("margin", float("nan")) if r.get("source") == "ctc" else float("nan"),
        "transcript_vs_answer": ratio(tr.replace(" ", ""), chosen_text.replace(" ", "")),
        "len_ratio": len(tr) / max(1, len(chosen_text)),
        **acoustic_stats(lp),
    }


def one(sample):
    lp = get_logprobs(sample)
    r = decoder.decode(lp, CFG, trace=True)
    sc = score_sample(sample, r)
    eq = equivalence.equivalent(sample["expected"], r) or any(
        equivalence.equivalent(alt, r) for alt in sample.get("also_accept", []))
    row = {
        "corpus": sample["corpus"], "id": sample["id"], "category": sample["category"],
        "speaker": sample["speaker"], "source_name": sample["source"],
        "duration_s": lp.shape[0] * FRAME_SEC,
        "pred": f"{r['surah']}:{r['ayah']}-{r.get('ayah_end')}",
        "error_strict": int(sc["seq"] < 1.0),
        "error": int(not (sc["seq"] == 1.0 or eq)),
    }
    f = compute_features(lp, r)
    row.update(f if f is not None else {"no_answer": 1})
    return row


def main(corpora):
    import pandas as pd
    samples = [s for c in corpora for s in load_corpus(c)]
    with Pool(6, initializer=_init) as pool:
        rows = list(pool.imap(one, samples, chunksize=2))
    df = pd.DataFrame(rows)
    out = RESULTS / "verifier_features.csv"
    df.to_csv(out, index=False)
    print(df.groupby("corpus")[["error_strict", "error"]].agg(["sum", "count"]))
    print("wrote", out, df.shape)


if __name__ == "__main__":
    main(sys.argv[1:] or TRAIN_CORPORA + HARD_CORPORA + STRESS_CORPORA + REGRESSION_CORPORA)
