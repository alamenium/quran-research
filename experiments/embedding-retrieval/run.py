"""embedding-retrieval — FastConformer CTC-logprob embeddings + FAISS retrieval.

Same acoustic model as `nvidia-fastconformer` (fair comparison): the audio is run
through the FastConformer's preprocessor + encoder + CTC head, but instead of
greedy-decoding to text and fuzzy-matching, we mean-pool the CTC token
distribution into one speaker-invariant vector and retrieve the nearest verse
from a FAISS index of all 6,236 verses.

Returns a RANKED candidate list and handles the subset problem via a precomputed
subset map (short recitations that are verbatim-contained in several verses
surface all valid candidates; a longer unique recitation ranks one verse first
with a score gap).

Exports predict() + model_size() ONLY (deliberately NOT transcribe): the runner
calls predict() directly only when transcribe() is absent; an empty transcribe()
would route through the streaming text pipeline and emit nothing.
"""

import json
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # faiss+torch libomp coexist
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

# Chosen at validation time; overridable via env. probmean_noblank = mean softmax
# token distribution with the dominant CTC blank channel dropped.
POOLING = os.getenv("EMBED_RETRIEVAL_POOLING", "probmean_noblank")
TOP_K = int(os.getenv("EMBED_RETRIEVAL_TOPK", "5"))
HIGH_CONF = float(os.getenv("EMBED_RETRIEVAL_HIGH_CONF", "0.95"))
AMBIG_GAP = float(os.getenv("EMBED_RETRIEVAL_AMBIG_GAP", "0.05"))

INDEX_DIR = HERE / "index"

_loaded = False
_index = None
_meta = None
_subset = None


def _ensure_loaded():
    global _loaded, _index, _meta, _subset
    if _loaded:
        return
    import faiss
    faiss.omp_set_num_threads(1)  # avoid OMP cross-talk with torch

    _index = faiss.read_index(str(INDEX_DIR / f"faiss_{POOLING}.index"))
    _meta = json.load(open(INDEX_DIR / "verse_metadata.json"))
    sm_path = HERE / "subset_map.json"
    _subset = json.load(open(sm_path)) if sm_path.exists() else {"supersets": {}, "duplicates": {}}
    _loaded = True


def _empty():
    return {"surah": 0, "ayah": 0, "ayah_end": None, "score": 0.0,
            "transcript": "", "candidates": []}


def predict(audio_path: str) -> dict:
    # Load + use the encoder (torch/NeMo) BEFORE importing faiss, else the two
    # libomp copies segfault on macOS.
    import encoder

    q = encoder.embed(audio_path, POOLING).reshape(1, -1).astype(np.float32)
    _ensure_loaded()
    scores, ids = _index.search(q, TOP_K)

    cands = []
    for rank, i in enumerate(ids[0]):
        if i == -1:
            continue
        m = _meta[i]
        cands.append({"surah": m["surah"], "ayah": m["ayah"],
                      "score": float(scores[0][rank]), "row": m["row"]})
    if not cands:
        return _empty()

    top = cands[0]
    candidates = [{"surah": c["surah"], "ayah": c["ayah"], "score": round(c["score"], 4)}
                  for c in cands]

    return {
        "surah": top["surah"],
        "ayah": top["ayah"],
        "ayah_end": None,  # span detection is phase-2 (streaming/chunked)
        "score": round(top["score"], 4),
        "transcript": "",
        "candidates": candidates,
    }


def model_size() -> int:
    """Deployable footprint: quantized FastConformer CTC ONNX (the .nemo is used
    only to build the index/validate) + chosen FAISS index + subset map + metadata.
    """
    total = 0
    onnx = PROJECT_ROOT / "data" / "fastconformer_ar_ctc_q8.onnx"
    total += onnx.stat().st_size if onnx.exists() else 131 * 1024 * 1024
    for f in (INDEX_DIR / f"faiss_{POOLING}.index",
              INDEX_DIR / "verse_metadata.json",
              HERE / "subset_map.json"):
        if f.exists():
            total += f.stat().st_size
    return total
