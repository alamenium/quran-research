"""Cache CTC log-probs from an ONNX variant of the acoustic model (NumPy front
end + ONNX Runtime), so decoder accuracy can be compared on the same clips.

    ./.venv/bin/python research/cache_lite.py <variant> <corpus> ...
variant: fp32 | int8 (= the file research/lite/fastconformer_ctc_<variant>.onnx)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, Timer, cache_path, load_audio, load_corpus, write_json  # noqa: E402
from lite_runtime import LiteModel  # noqa: E402


def main(variant, corpora):
    tag = f"onnx_{variant}"
    lm = LiteModel(variant)
    for name in corpora:
        samples = load_corpus(name)
        meta_path = CACHE / tag / name / "_meta.json"
        meta = json.load(open(meta_path)) if meta_path.exists() else {}
        t0 = time.time()
        for i, s in enumerate(samples, 1):
            p = cache_path(s, tag)
            if p.exists() and s["id"] in meta:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            audio = load_audio(s["path"])
            with Timer() as te:
                lp = lm.logprobs(audio)
            np.save(p, lp.astype(np.float16))
            meta[s["id"]] = {"frames": int(lp.shape[0]), "encoder_s": te.dt}
            if i % 50 == 0 or i == len(samples):
                write_json(meta_path, meta)
                print(f"{tag} {name}: {i}/{len(samples)} {time.time()-t0:.0f}s", flush=True)
        write_json(meta_path, meta)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
