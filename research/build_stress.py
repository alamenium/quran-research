"""Build the stress corpora from the 20-reciter EveryAyah archive.

Five clip types, each targeting a behaviour the regression corpora barely test:

  single     one full verse (regression + verifier data)
  boundary   starts inside verse i, ends inside verse i+1 (the reader neither
             starts nor stops at a verse boundary)
  long       7-12 consecutive full verses (past the 6-verse span limit)
  long_cut   a long passage that also starts and ends mid-verse
  degraded   one full verse passed through a phone-like channel: 300-3400 Hz
             band-pass, 8 kHz resampling and white noise at 5-15 dB SNR

Cut points: the minimum of smoothed RMS energy between 35% and 65% of the
verse's spoken part (leading/trailing file silence trimmed at 30 dB below
peak), so a cut usually falls on a pause between words and the partial verse
keeps roughly a third to two thirds of its recitation. A partial
verse still counts as recited, so the label of a boundary clip is (i, i+1).

Verses whose normalised text also occurs at another location are excluded so
every label is unambiguous. Reciters are split into dev (tuning) and test
(reporting) with a fixed seed in common.py.

    ./.venv/bin/python research/build_stress.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CORPORA, RECITERS_DIR, dev_reciters, load_audio,  # noqa: E402
                    test_reciters, write_json)
from shared.quran_db import QuranDB  # noqa: E402

SR = 16000
PER_RECITER = {"single": 10, "boundary": 12, "long": 6, "long_cut": 4, "degraded": 6}


def verse_text(db, s, a):
    v = db.get_verse(s, a)
    return (v.get("text_clean_no_bsm") or v["text_clean"]) if v else ""


def speech_bounds(audio: np.ndarray) -> tuple[int, int]:
    """Sample range of the recitation without the file's leading/trailing silence."""
    import librosa
    _, (s, e) = librosa.effects.trim(audio, top_db=30, frame_length=400, hop_length=160)
    return int(s), int(e)


def cut_point(audio: np.ndarray, lo=0.35, hi=0.65) -> int:
    """Quietest 100 ms point between 35% and 65% of the *spoken* part."""
    hop, win = 160, 400
    s0, s1 = speech_bounds(audio)
    n = max(1, (len(audio) - win) // hop)
    rms = np.array([np.sqrt(np.mean(audio[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(n)])
    k = 10  # 100 ms smoothing
    sm = np.convolve(rms, np.ones(k) / k, mode="same")
    a = (s0 + int(lo * (s1 - s0))) // hop
    b = max(a + 1, (s0 + int(hi * (s1 - s0))) // hop)
    return (a + int(np.argmin(sm[a:b]))) * hop + win // 2


def spoken_fraction(audio: np.ndarray, cut: int, keep: str) -> float:
    s0, s1 = speech_bounds(audio)
    if keep == "after":
        return (s1 - max(cut, s0)) / max(1, s1 - s0)
    return (min(cut, s1) - s0) / max(1, s1 - s0)


def degrade(audio: np.ndarray, rng: random.Random, snr_range=(5.0, 15.0)) -> tuple[np.ndarray, float]:
    from scipy.signal import butter, resample_poly, sosfilt
    sos = butter(4, [300, 3400], btype="band", fs=SR, output="sos")
    x = sosfilt(sos, audio)
    x = resample_poly(resample_poly(x, 1, 2), 2, 1)[: len(audio)]
    snr = rng.uniform(*snr_range)
    p = np.mean(x ** 2) + 1e-12
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x))
    y = x + noise
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return y.astype(np.float32), snr


SPLITS = {
    # name: (reciters, clips per reciter, SNR range for "degraded")
    "stress_dev": (dev_reciters, PER_RECITER, (5.0, 15.0)),
    "stress_test": (test_reciters, PER_RECITER, (5.0, 15.0)),
    # verifier training data: dev reciters only, more clips, harsher noise
    "stress_train": (dev_reciters, {"single": 20, "boundary": 30, "long": 12,
                                    "long_cut": 12, "degraded": 30}, (0.0, 15.0)),
    # hard conditions, built after the decoder was frozen: verifier training
    # data (dev reciters) and a robustness test (held-out reciters)
    "hard_train": (dev_reciters, {"fragment": 30, "truncated": 20, "noisy": 20, "tempo": 15},
                   (-5.0, 5.0)),
    "hard_test": (test_reciters, {"fragment": 8, "truncated": 6, "noisy": 6, "tempo": 5},
                  (-5.0, 5.0)),
}


def main(only=None, dry=False):
    """dry=True replays the same random draws without writing audio, counts why
    candidates were rejected, and checks the selection equals the saved manifests."""
    rej = {}
    db = QuranDB()
    counts = Counter(verse_text(db, v["surah"], v["ayah"]) for v in db.verses)
    unique = {(v["surah"], v["ayah"]) for v in db.verses
              if counts[verse_text(db, v["surah"], v["ayah"])] == 1}
    nwords = {(v["surah"], v["ayah"]): len(verse_text(db, v["surah"], v["ayah"]).split())
              for v in db.verses}
    surah_len = {s: len(db.get_surah(s)) for s in range(1, 115)}

    def path(rec, s, a):
        return RECITERS_DIR / rec / f"{s:03d}{a:03d}.mp3"

    for split, (rec_fn, per_reciter, snr_range) in SPLITS.items():
        if only and split not in only:
            continue
        reciters = rec_fn()
        rng = random.Random(f"{split}-2026")
        outdir = CORPORA / split
        outdir.mkdir(parents=True, exist_ok=True)
        samples = []
        R = rej.setdefault(split, Counter())
        for rec in reciters:
            used = set()

            def save(kind, audio, expected, extra=None):
                sid = f"{rec}_{kind}_{len([x for x in samples if x['reciter'] == rec and x['category'] == kind]):02d}"
                fn = f"{sid}.wav"
                if not dry:
                    sf.write(outdir / fn, audio, SR, subtype="PCM_16")
                row = {
                    "id": sid, "file": fn, "category": kind, "source": "everyayah",
                    "reciter": rec, "surah": expected[0][0], "ayah": expected[0][1],
                    "ayah_end": expected[-1][1] if len(expected) > 1 else None,
                    "expected_verses": [{"surah": s, "ayah": a} for s, a in expected],
                    "duration_s": round(len(audio) / SR, 3),
                }
                row.update(extra or {})
                samples.append(row)

            # single + degraded: unique verses of 3-40 words
            pool = [r for r in unique if 3 <= nwords[r] <= 40]
            rng.shuffle(pool)
            for kind in ("single", "degraded"):
                k = 0
                while k < per_reciter.get(kind, 0):
                    s, a = pool.pop()
                    if (s, a) in used:
                        R["already used"] += 1
                        continue
                    audio = load_audio(str(path(rec, s, a)))
                    if not (1.0 <= len(audio) / SR <= 30.0):
                        R["whole verse outside 1-30 s"] += 1
                        continue
                    used.add((s, a))
                    extra = {}
                    if kind == "degraded":
                        audio, snr = degrade(audio, rng, snr_range)
                        extra = {"snr_db": round(snr, 2)}
                    save(kind, audio, [(s, a)], extra)
                    k += 1

            # boundary: both verses unique-text, >= 6 words, same surah
            k = 0
            while k < per_reciter.get("boundary", 0):
                s = rng.randint(1, 114)
                if surah_len[s] < 2:
                    R["boundary: one-verse surah"] += 1
                    continue
                a = rng.randint(1, surah_len[s] - 1)
                if (s, a) in used:
                    R["already used"] += 1
                    continue
                if (s, a) not in unique or (s, a + 1) not in unique:
                    R["repeated text"] += 1
                    continue
                if nwords[(s, a)] < 6 or nwords[(s, a + 1)] < 6:
                    R["boundary: verse under 6 words"] += 1
                    continue
                x1 = load_audio(str(path(rec, s, a)))
                x2 = load_audio(str(path(rec, s, a + 1)))
                if len(x1) / SR > 25 or len(x2) / SR > 25:
                    R["boundary: verse over 25 s"] += 1
                    continue
                c1, c2 = cut_point(x1), cut_point(x2)
                audio = np.concatenate([x1[c1:], x2[:c2]])
                used.add((s, a))
                save("boundary", audio, [(s, a), (s, a + 1)],
                     {"spoken_frac_first": round(spoken_fraction(x1, c1, "after"), 3),
                      "spoken_frac_last": round(spoken_fraction(x2, c2, "before"), 3)})
                k += 1

            # long and long_cut: 7-12 consecutive verses, at most 90 s
            for kind in ("long", "long_cut"):
                k = 0
                tries = 0
                while k < per_reciter.get(kind, 0) and tries < 500:
                    tries += 1
                    n = rng.randint(7, 12)
                    s = rng.randint(1, 114)
                    if surah_len[s] < n + 1:
                        R["long: surah too short"] += 1
                        continue
                    a0 = rng.randint(1, surah_len[s] - n + 1)
                    refs = [(s, a) for a in range(a0, a0 + n)]
                    if sum(nwords[r] for r in refs) > 140:
                        R["long: over 140 words"] += 1
                        continue
                    xs = [load_audio(str(path(rec, *r))) for r in refs]
                    if sum(len(x) for x in xs) / SR > 90:
                        R["long: over 90 s"] += 1
                        continue
                    extra = {}
                    if kind == "long_cut":
                        if nwords[refs[0]] < 6 or nwords[refs[-1]] < 6:
                            R["long: end verse under 6 words"] += 1
                            continue
                        c1, c2 = cut_point(xs[0]), cut_point(xs[-1])
                        extra = {"spoken_frac_first": round(spoken_fraction(xs[0], c1, "after"), 3),
                                 "spoken_frac_last": round(spoken_fraction(xs[-1], c2, "before"), 3)}
                        xs[0], xs[-1] = xs[0][c1:], xs[-1][:c2]
                    save(kind, np.concatenate(xs), refs, extra)
                    k += 1
            # hard conditions (verifier data and a robustness check)
            hard_pool = [r for r in unique if nwords[r] >= 10]
            rng.shuffle(hard_pool)
            for kind in ("fragment", "truncated", "noisy", "tempo"):
                k = 0
                while k < per_reciter.get(kind, 0) and hard_pool:
                    s, a = hard_pool.pop()
                    if (s, a) in used:
                        R["already used"] += 1
                        continue
                    x = load_audio(str(path(rec, s, a)))
                    s0, s1 = speech_bounds(x)
                    spoken = (s1 - s0) / SR
                    extra = {}
                    if kind == "fragment":          # a phrase from inside the verse
                        if spoken < 5:
                            R["hard: verse under 5 s spoken"] += 1
                            continue
                        u, w = rng.uniform(0.2, 0.5), rng.uniform(0.25, 0.4)
                        c1 = cut_point(x, max(0.05, u - 0.05), u + 0.05)
                        c2 = cut_point(x, min(0.93, u + w - 0.05), min(0.98, u + w + 0.05))
                        if c2 - c1 < 1.2 * SR:
                            R["hard: fragment under 1.2 s"] += 1
                            continue
                        audio = x[c1:c2]
                        extra = {"spoken_frac": round((c2 - c1) / max(1, s1 - s0), 3)}
                    elif kind == "truncated":       # the reader stops after 2-4 s
                        if spoken < 6:
                            R["hard: verse under 6 s spoken"] += 1
                            continue
                        t = rng.uniform(2.0, 4.0)
                        c = cut_point(x, (t - 0.3) / spoken, (t + 0.3) / spoken)
                        audio = x[:c]
                        extra = {"kept_s": round((c - s0) / SR, 2)}
                    elif kind == "noisy":           # phone channel at -5..5 dB SNR
                        audio, snr = degrade(x, rng, (-5.0, 5.0))
                        extra = {"snr_db": round(snr, 2)}
                    else:                           # much slower or faster recitation
                        import librosa
                        rate = rng.uniform(0.75, 0.85) if rng.random() < 0.5 else rng.uniform(1.2, 1.4)
                        audio = x if dry else librosa.effects.time_stretch(x, rate=rate).astype(np.float32)
                        extra = {"rate": round(rate, 3)}
                    used.add((s, a))
                    save(kind, audio, [(s, a)], extra)
                    k += 1
            print(f"{split} {rec}: {sum(1 for x in samples if x['reciter'] == rec)} clips", flush=True)

        if dry:
            saved = [x["id"] for x in json.load(open(outdir / "manifest.json"))["samples"]]
            assert saved == [x["id"] for x in samples], f"{split}: replay differs from saved manifest"
            print(split, "replay matches", len(samples), dict(R), flush=True)
            continue
        write_json(outdir / "manifest.json", {
            "description": __doc__.strip().split("\n")[0],
            "reciters": reciters, "per_reciter": per_reciter, "snr_range_db": snr_range,
            "samples": samples,
        })
        print(split, Counter(x["category"] for x in samples))
    # verses excluded from every pool before sampling
    rej["_pools"] = {"verses": len(db.verses), "repeated text": len(db.verses) - len(unique),
                     "whole-verse pool (unique, 3-40 words)": sum(1 for x in unique if 3 <= nwords[x] <= 40),
                     "hard pool (unique, >= 10 words)": sum(1 for x in unique if nwords[x] >= 10)}
    return {k: dict(v) for k, v in rej.items()}


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    names = [a for a in sys.argv[1:] if a != "--dry-run"]
    out = main(names or None, dry=dry)
    if dry:
        from common import RESULTS
        write_json(RESULTS / "build_rejections.json", out)
