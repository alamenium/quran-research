"""Live-preview policies, simulated on long held-out recitations.

The browser records continuously and asks for a provisional answer while the
reader recites; a final full-audio pass runs when recording stops, so the
final answer is the same under every policy. Policies differ in how much audio
they re-encode and how quickly a correct provisional answer appears.

  fixed    every 1.6 s, re-identify the whole recording so far (current app)
  backoff  same, but wait max(1.6 s, 25% of the elapsed time) between previews
  follow   find, then follow: once two consecutive previews agree on the first
           verse, send only the last 10 s and align it inside the locked
           passage (start verse .. +15 verses); if the alignment no longer fits
           (character error > 0.5), unlock and search the whole Quran again

A preview is sent only after the previous one returned, as in the app. Compute
time is measured, not assumed.

    ./.venv/bin/python research/live_sim.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, load_audio, load_corpus, load_model, logprobs_from_audio, write_json  # noqa: E402
import decoder  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402

SR = 16000
CFG = CONFIGS[FINAL]
WINDOW_S = 10.0
FOLLOW_AHEAD = 15


def follow_decode(lp, lock):
    """Align a window's transcript inside the locked passage. Returns the last
    covered ayah and the alignment character error rate."""
    surah, a0 = lock
    idx = decoder.passage_index(CFG.text_fix)
    n_ayah = len(decoder.db(CFG.text_fix).get_surah(surah))
    a1 = min(n_ayah, a0 + FOLLOW_AHEAD)
    w0, w1 = idx.verse_start[(surah, a0)], idx.verse_end[(surah, a1)] + 1
    tr = decoder.greedy_decode(lp).replace(" ", "")
    if len(tr) < 4:
        return None, 1.0
    al = decoder.align_region(tr, w0, w1, idx)
    if not al:
        return None, 1.0
    first, last, dist = al
    return idx.ref[last][1], dist / max(1, len(tr))


def simulate(audio, truth, policy):
    dur = len(audio) / SR
    t = 0.0                       # wall clock since recording started
    lock, prev_first = None, None
    shown_end = None
    previews = []
    encoded = 0.0
    while True:
        wait = 1.6 if policy != "backoff" else max(1.6, 0.25 * t)
        t = t + wait if not previews else max(t + wait, previews[-1]["done_at"])
        if t >= dur:
            break
        if policy == "follow" and lock:
            seg = audio[int(max(0.0, t - WINDOW_S) * SR):int(t * SR)]
        else:
            seg = audio[:int(t * SR)]
        c0 = time.perf_counter()
        lp = logprobs_from_audio(seg)
        if policy == "follow" and lock:
            end, cer = follow_decode(lp, lock)
            if end is None or cer > 0.5:
                lock = None
                pred = None
            else:
                shown_end = max(shown_end or lock[1], end)
                pred = (lock[0], lock[1], shown_end)
        else:
            r = decoder.decode(lp, CFG)
            pred = (r["surah"], r["ayah"], r.get("ayah_end") or r["ayah"]) if r["surah"] else None
            if policy == "follow" and pred:
                if prev_first == pred[:2]:
                    lock, shown_end = pred[:2], pred[2]
                prev_first = pred[:2]
        compute = time.perf_counter() - c0
        encoded += len(seg) / SR
        s, a, b = truth
        ok_start = bool(pred) and pred[0] == s and pred[1] == a
        no_false = bool(pred) and pred[0] == s and a <= pred[1] and pred[2] <= b
        previews.append({"t": t, "done_at": t + compute, "compute_s": compute,
                         "audio_s": len(seg) / SR, "pred": pred, "start_ok": ok_start,
                         "no_false_verse": no_false})
    first_ok = next((p["done_at"] for p in previews if p["start_ok"]), None)
    return {
        "duration_s": dur, "n_previews": len(previews), "audio_encoded_s": encoded,
        "compute_s": sum(p["compute_s"] for p in previews),
        "first_correct_start_s": first_ok,
        "previews_with_wrong_verse": sum(1 for p in previews if p["pred"] and not p["no_false_verse"]),
        "previews_with_answer": sum(1 for p in previews if p["pred"]),
    }


def main(n=40):
    load_model()
    import torch
    torch.set_num_threads(4)
    sessions = [s for s in load_corpus("stress_test") if s["category"] in ("long", "long_cut")]
    sessions = random.Random(11).sample(sessions, min(n, len(sessions)))
    out = {"window_s": WINDOW_S, "follow_ahead": FOLLOW_AHEAD, "sessions": []}
    for i, s in enumerate(sessions):
        audio = load_audio(s["path"])
        truth = (s["expected"][0][0], s["expected"][0][1], s["expected"][-1][1])
        row = {"id": s["id"], "category": s["category"]}
        for pol in ("fixed", "backoff", "follow"):
            row[pol] = simulate(audio, truth, pol)
        out["sessions"].append(row)
        print(i, s["id"], {p: (round(row[p]["audio_encoded_s"]), row[p]["first_correct_start_s"] and
                               round(row[p]["first_correct_start_s"], 1)) for p in ("fixed", "backoff", "follow")},
              flush=True)
    summ = {}
    for pol in ("fixed", "backoff", "follow"):
        rows = [r[pol] for r in out["sessions"]]
        fc = [r["first_correct_start_s"] for r in rows if r["first_correct_start_s"] is not None]
        summ[pol] = {
            "audio_encoded_per_audio_s": float(np.sum([r["audio_encoded_s"] for r in rows]) /
                                               np.sum([r["duration_s"] for r in rows])),
            "compute_per_audio_s": float(np.sum([r["compute_s"] for r in rows]) /
                                         np.sum([r["duration_s"] for r in rows])),
            "median_first_correct_start_s": float(np.median(fc)) if fc else None,
            "sessions_with_correct_start": len(fc),
            "previews": int(np.sum([r["n_previews"] for r in rows])),
            "wrong_verse_preview_rate": float(np.sum([r["previews_with_wrong_verse"] for r in rows]) /
                                              max(1, np.sum([r["previews_with_answer"] for r in rows]))),
        }
    out["summary"] = summ
    out["n_sessions"] = len(sessions)
    out["mean_duration_s"] = float(np.mean([r["fixed"]["duration_s"] for r in out["sessions"]]))
    write_json(RESULTS / "live_sim.json", out)
    print(summ)


if __name__ == "__main__":
    main()
