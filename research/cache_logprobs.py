"""Run the FastConformer once per clip and cache its CTC log-probabilities.

Writes research/cache/nemo/<corpus>/<id>.npy (float16, [T, 1025]) and
research/cache/nemo/<corpus>/_meta.json with duration, frame count, audio
load time, encoder time and the SHA-256 of the source file.

    ./.venv/bin/python research/cache_logprobs.py v1 v2 v3 neana personal193 \
        mixed100 stress_dev stress_test
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, Timer, cache_path, file_sha, load_audio,  # noqa: E402
                    load_corpus, load_model, logprobs_from_audio, write_json)


def main(corpora):
    load_model()
    import torch
    torch.set_num_threads(4)
    for name in corpora:
        samples = load_corpus(name)
        meta_path = CACHE / "nemo" / name / "_meta.json"
        meta = json.load(open(meta_path)) if meta_path.exists() else {}
        t0 = time.time()
        for i, s in enumerate(samples, 1):
            p = cache_path(s)
            if p.exists() and s["id"] in meta:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            with Timer() as tl:
                audio = load_audio(s["path"])
            with Timer() as te:
                lp = logprobs_from_audio(audio)
            np.save(p, lp.astype(np.float16))
            meta[s["id"]] = {
                "duration_s": len(audio) / 16000, "frames": int(lp.shape[0]),
                "load_s": tl.dt, "encoder_s": te.dt, "sha256": file_sha(s["path"]),
            }
            if i % 25 == 0 or i == len(samples):
                write_json(meta_path, meta)
                print(f"{name}: {i}/{len(samples)}  {time.time()-t0:.0f}s", flush=True)
        write_json(meta_path, meta)


if __name__ == "__main__":
    main(sys.argv[1:])
