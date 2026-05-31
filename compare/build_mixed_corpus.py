# builds a cached test corpus: personal (RetaSy crowdsourced) + pro (our 20
# reciters), labeled surah:ayah, in the same manifest format as v1.
#
# personal: stream RetaSy, keep the ones labeled "correct", match the Aya text to
# a (surah, ayah), decode the bytes to wav.
# pro: random single verses from data/reciters/.
#
# saves to compare/corpus_*/ with audio + manifest.json. resumable, rerunning
# with the same N just reuses whats there.
#
#   ./.venv/bin/python compare/build_mixed_corpus.py --n 100
import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
RECITERS_DIR = REPO / "data" / "reciters"
QURAN = REPO / "data" / "quran.json"

sys.path.insert(0, str(REPO))
from shared.normalizer import normalize_arabic  # noqa: E402
from Levenshtein import ratio  # noqa: E402


def load_quran():
    verses = json.load(open(QURAN))
    by_text = {}
    for v in verses:
        by_text[normalize_arabic(v["text_uthmani"])] = (v["surah"], v["ayah"])
        by_text.setdefault(normalize_arabic(v["text_clean"]), (v["surah"], v["ayah"]))
    return verses, by_text


def match_aya(aya_text, verses, by_text):
    norm = normalize_arabic(aya_text)
    if norm in by_text:
        return by_text[norm]
    best, ref = 0.0, None
    for v in verses:
        sc = ratio(norm, v["text_clean"])
        if sc > best:
            best, ref = sc, (v["surah"], v["ayah"])
    # need a strong match or we might label a clip with the wrong verse, and then
    # the benchmark truth is garbage
    return ref if best >= 0.8 else None


def get_personal(n, seed, out_dir, verses, by_text, max_scan=200000, per_reciter_cap=None):
    # stream RetaSy, save n clips that are correct + matched + actually decode.
    # resumable - counts the personal_*.wav already saved and only gets the rest.
    # cap per reciter (instead of hard dedup) for variety, so big N doesnt starve.
    from datasets import Audio, load_dataset

    existing = sorted(out_dir.glob("personal_*.wav"))
    if per_reciter_cap is None:
        per_reciter_cap = max(3, n // 40)

    ds = load_dataset("RetaSy/quranic_audio_dataset", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    samples, scanned, kept = [], 0, len(existing)
    reciter_count = {}
    if kept >= n:
        print(f"  [personal] already have {kept} on disk (>= {n}); skipping stream", flush=True)
        return _manifest_from_disk(out_dir)
    for ex in ds:
        scanned += 1
        if scanned > max_scan:
            print(f"  [personal] hit max_scan={max_scan} with {kept}/{n}", flush=True)
            break
        if ex.get("final_label") != "correct":
            continue
        # hafs only (or unlabeled). other qiraat have different text and would
        # mislabel against the Hafs quran.json.
        if str(ex.get("reciter_qiraah", "")).lower() not in ("hafs", "none", ""):
            continue
        aya = ex.get("Aya", "")
        if not aya:
            continue
        ref = match_aya(aya, verses, by_text)
        if ref is None:
            continue
        ab = ex.get("audio", {})
        if not ab or not ab.get("bytes"):
            continue
        # per-reciter cap for variety (not a hard de-dup)
        rid = str(ex.get("reciter_id", scanned))
        if reciter_count.get(rid, 0) >= per_reciter_cap:
            continue
        try:
            arr, sr = sf.read(io.BytesIO(ab["bytes"]))
        except Exception:
            continue
        reciter_count[rid] = reciter_count.get(rid, 0) + 1
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        s, a = ref
        fname = f"personal_{kept:03d}_{s:03d}{a:03d}.wav"
        sf.write(str(out_dir / fname), arr.astype(np.float32), sr)
        samples.append({
            "id": f"personal_{kept:03d}_{s}_{a}", "file": fname,
            "surah": s, "ayah": a, "ayah_end": None,
            "category": "single", "source": "personal",
            "expected_verses": [{"surah": s, "ayah": a}],
        })
        kept += 1
        if kept % 25 == 0:
            print(f"  [personal] kept {kept}/{n} (scanned {scanned}, "
                  f"{len(reciter_count)} reciters)", flush=True)
        if kept >= n:
            break
    print(f"  [personal] done: {kept} clips from {scanned} scanned "
          f"({len(reciter_count)} distinct reciters)", flush=True)
    # return everything on disk (old + new) so resume works
    return _manifest_from_disk(out_dir)


def _manifest_from_disk(out_dir):
    # rebuild the personal sample list from the personal_*.wav filenames
    out = []
    for f in sorted(out_dir.glob("personal_*.wav")):
        # personal_<idx>_<SSS><AAA>.wav
        stem = f.stem.split("_")
        ref = stem[-1]
        s, a = int(ref[:3]), int(ref[3:])
        out.append({
            "id": f.stem, "file": f.name,
            "surah": s, "ayah": a, "ayah_end": None,
            "category": "single", "source": "personal",
            "expected_verses": [{"surah": s, "ayah": a}],
        })
    return out


def get_professional(n, seed, out_dir):
    # random single verses from the 20 pro reciters
    reciters = sorted(d for d in RECITERS_DIR.iterdir() if d.is_dir())
    rng = random.Random(seed + 777)
    pool = []
    for d in reciters:
        for mp3 in d.glob("*.mp3"):
            st = mp3.stem
            if len(st) == 6 and st.isdigit():
                pool.append((d.name, int(st[:3]), int(st[3:]), mp3))
    rng.shuffle(pool)
    samples = []
    for rec, s, a, mp3 in pool[:n]:
        fname = f"pro_{rec}_{s:03d}{a:03d}.mp3"
        dst = out_dir / fname
        if not dst.exists():
            dst.write_bytes(mp3.read_bytes())
        samples.append({
            "id": f"pro_{rec}_{s}_{a}", "file": fname,
            "surah": s, "ayah": a, "ayah_end": None,
            "category": "single", "source": "professional",
        })
    print(f"  [professional] {len(samples)} clips across {len(reciters)} reciters", flush=True)
    return samples


def main():
    ap = argparse.ArgumentParser(
        description="Build a cached test corpus (personal RetaSy + professional reciters).")
    ap.add_argument("--n", type=int, help="total samples, split 50/50 (mixed corpus)")
    ap.add_argument("--personal", type=int, help="number of personal (RetaSy) samples")
    ap.add_argument("--professional", type=int, help="number of professional samples")
    ap.add_argument("--name", type=str, help="corpus dir name override (under compare/)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    # Resolve the split. --personal/--professional take precedence over --n.
    if a.personal is not None or a.professional is not None:
        n_personal = a.personal or 0
        n_pro = a.professional or 0
    elif a.n is not None:
        n_personal = a.n // 2
        n_pro = a.n - n_personal
    else:
        ap.error("provide --n, or --personal/--professional")

    # Default dir name: corpus_personal_<N>, corpus_pro_<N>, or corpus_mixed_<N>.
    if a.name:
        dirname = a.name
    elif n_pro == 0:
        dirname = f"corpus_personal_{n_personal}"
    elif n_personal == 0:
        dirname = f"corpus_pro_{n_pro}"
    else:
        dirname = f"corpus_mixed_{n_personal + n_pro}"

    out_dir = REPO / "compare" / dirname
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.load(open(manifest_path))["samples"]
        print(f"corpus already built: {len(existing)} samples at {out_dir}")
        return

    print(f"Building corpus: {n_personal} personal + {n_pro} professional -> {out_dir}")
    verses, by_text = load_quran() if n_personal else (None, None)

    personal = get_personal(n_personal, a.seed, out_dir, verses, by_text) if n_personal else []
    professional = get_professional(n_pro, a.seed, out_dir) if n_pro else []

    samples = personal + professional
    json.dump({"samples": samples}, open(manifest_path, "w"), ensure_ascii=False, indent=2)
    print(f"\nDONE: {len(samples)} samples ({len(personal)} personal + "
          f"{len(professional)} professional) -> {manifest_path}")


if __name__ == "__main__":
    main()
