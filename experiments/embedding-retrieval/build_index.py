"""Build the FastConformer-logprob FAISS index over all 6,236 verses.

Reference audio = EveryAyah Alafasy (the same recitations the `ref_*` benchmark
samples are drawn from). One forward pass per verse; we store ALL three pooling
variants so validation can pick the best without recomputing. Checkpointed:
re-running resumes from the last saved batch.

FAISS index row k -> verse_metadata[k] -> {"row": global_verse_idx, surah, ayah}.
The global_verse_idx lines up with quran.json order == subset_map.json keys.

Usage:
    ./.venv/bin/python experiments/embedding-retrieval/build_index.py [--limit N]
"""

import argparse
import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # faiss+torch libomp coexist
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

from shared.quran_db import QuranDB  # noqa: E402
import encoder  # noqa: E402

# Reference audio comes from the shared multi-reciter dataset (gitignored, ~25GB)
# at repo-root data/reciters/<reciter>/. PROJECT_ROOT is the repo root.
# Default reciter = alafasy (clean reference recitation).
AUDIO_DIR = Path(
    __import__("os").getenv(
        "EMBED_RETRIEVAL_AUDIO_DIR",
        str(PROJECT_ROOT / "data" / "reciters" / "alafasy"),
    )
)
OUT_DIR = HERE / "index"
CKPT_PATH = OUT_DIR / "ref_embeddings.npz"
META_PATH = OUT_DIR / "verse_metadata.json"
POOLINGS = encoder.POOLINGS


def verse_audio_path(surah: int, ayah: int) -> Path:
    return AUDIO_DIR / f"{surah:03d}{ayah:03d}.mp3"


def _save_ckpt(embs, done, missing):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CKPT_PATH, done=done, missing=missing,
             **{f"emb_{p}": embs[p] for p in POOLINGS})


def build(limit=None, checkpoint_every=100):
    db = QuranDB()
    verses = db.verses if limit is None else db.verses[:limit]
    n = len(verses)
    dims = {p: encoder.embed_dim(p) for p in POOLINGS}

    embs = {p: np.zeros((n, dims[p]), dtype=np.float32) for p in POOLINGS}
    done = np.zeros(n, dtype=bool)
    missing = np.zeros(n, dtype=bool)
    if CKPT_PATH.exists():
        ck = np.load(CKPT_PATH)
        if len(ck["done"]) == n:
            for p in POOLINGS:
                embs[p] = ck[f"emb_{p}"]
            done, missing = ck["done"], ck["missing"]
            print(f"[build] resumed: {int(done.sum())} done, {int(missing.sum())} missing")

    t0, processed = time.time(), 0
    for i, v in enumerate(verses):
        if done[i] or missing[i]:
            continue
        ap = verse_audio_path(v["surah"], v["ayah"])
        if not ap.exists():
            missing[i] = True
            continue
        try:
            d = encoder.embed_all_poolings(str(ap))
            for p in POOLINGS:
                embs[p][i] = d[p]
            done[i] = True
        except Exception as e:  # noqa: BLE001
            print(f"[build] error {v['surah']}:{v['ayah']}: {e}")
            missing[i] = True
        processed += 1
        if processed % checkpoint_every == 0:
            _save_ckpt(embs, done, missing)
            rate = (time.time() - t0) / processed
            remaining = n - int(done.sum()) - int(missing.sum())
            print(f"[build] {int(done.sum())}/{n} done, {int(missing.sum())} missing, "
                  f"{rate:.2f}s/verse, ETA {rate*remaining/60:.0f} min", flush=True)
    _save_ckpt(embs, done, missing)

    # Build a flat inner-product index (cosine, vectors are L2-normalized) per pooling.
    import faiss

    rows = np.where(done)[0]
    if len(rows) == 0:
        print("[build] no embeddings computed -- is the audio downloaded? "
              f"AUDIO_DIR={AUDIO_DIR}")
        return
    for p in POOLINGS:
        mat = np.ascontiguousarray(embs[p][rows])
        index = faiss.IndexFlatIP(dims[p])
        index.add(mat)
        faiss.write_index(index, str(OUT_DIR / f"faiss_{p}.index"))
    meta = [{"row": int(r), "surah": verses[r]["surah"], "ayah": verses[r]["ayah"]}
            for r in rows]
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    total_index_mb = sum(
        (OUT_DIR / f"faiss_{p}.index").stat().st_size for p in POOLINGS
    ) / 1e6
    print(f"[build] DONE: indexed {len(rows)}/{n} verses, {int(missing.sum())} missing; "
          f"faiss indices total {total_index_mb:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="index only first N verses (smoke test)")
    ap.add_argument("--checkpoint-every", type=int, default=100)
    args = ap.parse_args()
    if not AUDIO_DIR.exists():
        print(f"[build] WARNING: audio dir does not exist yet: {AUDIO_DIR}")
    build(limit=args.limit, checkpoint_every=args.checkpoint_every)
