"""Precompute FastConformer logprob embeddings (all pooling variants) for every
verse of ONE reciter, for contrastive training. Writes to its own .npz so the
Alafasy index checkpoint is untouched. Checkpointed/resumable.

Usage:
    ./.venv/bin/python experiments/embedding-retrieval/precompute_reciter.py \
        --reciter husary
"""
import argparse
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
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

POOLINGS = encoder.POOLINGS


def main(reciter, checkpoint_every=200):
    # Shared multi-reciter dataset at repo-root data/reciters/<reciter>/ (gitignored).
    audio_dir = PROJECT_ROOT / "data" / "reciters" / reciter
    out_path = HERE / "index" / f"emb_{reciter}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    db = QuranDB()
    verses = db.verses
    n = len(verses)
    dims = {p: encoder.embed_dim(p) for p in POOLINGS}
    embs = {p: np.zeros((n, dims[p]), dtype=np.float32) for p in POOLINGS}
    done = np.zeros(n, dtype=bool)
    missing = np.zeros(n, dtype=bool)
    if out_path.exists():
        ck = np.load(out_path)
        if len(ck["done"]) == n:
            for p in POOLINGS:
                embs[p] = ck[f"emb_{p}"]
            done, missing = ck["done"], ck["missing"]
            print(f"[precompute:{reciter}] resumed {int(done.sum())} done", flush=True)

    t0, processed = time.time(), 0
    for i, v in enumerate(verses):
        if done[i] or missing[i]:
            continue
        ap = audio_dir / f"{v['surah']:03d}{v['ayah']:03d}.mp3"
        if not ap.exists():
            missing[i] = True
            continue
        try:
            d = encoder.embed_all_poolings(str(ap))
            for p in POOLINGS:
                embs[p][i] = d[p]
            done[i] = True
        except Exception as e:  # noqa: BLE001
            print(f"[precompute:{reciter}] err {v['surah']}:{v['ayah']}: {e}")
            missing[i] = True
        processed += 1
        if processed % checkpoint_every == 0:
            np.savez(out_path, done=done, missing=missing,
                     **{f"emb_{p}": embs[p] for p in POOLINGS})
            rate = (time.time() - t0) / processed
            rem = n - int(done.sum()) - int(missing.sum())
            print(f"[precompute:{reciter}] {int(done.sum())}/{n} done, "
                  f"{int(missing.sum())} missing, {rate:.2f}s/v, ETA {rate*rem/60:.0f}min",
                  flush=True)
    np.savez(out_path, done=done, missing=missing,
             **{f"emb_{p}": embs[p] for p in POOLINGS})
    print(f"[precompute:{reciter}] DONE {int(done.sum())}/{n}, {int(missing.sum())} missing "
          f"-> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reciter", required=True)
    ap.add_argument("--checkpoint-every", type=int, default=200)
    main(ap.parse_args().reciter, ap.parse_args().checkpoint_every)
