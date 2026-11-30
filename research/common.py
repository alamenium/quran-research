"""Shared helpers for the final-report experiments.

Everything in research/ works from cached CTC log-probabilities so that every
decoder variant is scored on exactly the same acoustic evidence. The acoustic
model runs once per clip (cache_logprobs.py); decoding variants then run in
milliseconds and differences between them come only from the search policy.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESEARCH = REPO / "research"
CACHE = RESEARCH / "cache"
CORPORA = RESEARCH / "corpora"
RESULTS = RESEARCH / "results"
RECITERS_DIR = REPO / "data" / "reciters"
MODEL_PATH = REPO / "data" / "nvidia-fastconformer-ar" / "model.nemo"

sys.path.insert(0, str(REPO))

VOCAB_SIZE = 1025
BLANK_ID = VOCAB_SIZE - 1
FRAME_SEC = 0.08  # 10 ms hop x 8 subsampling

# Reciter split for the new stress corpora. Chosen with a fixed seed, not by
# looking at results: random.Random(2026).sample(sorted(reciters), 5).
ALL_RECITERS = sorted([
    "abdul_basit", "ajamy", "alafasy", "ali_jaber", "ayyoub", "basfar",
    "budair", "dussary", "hani_rifai", "hudhaify", "husary", "jibreel",
    "maher", "matroud", "minshawy", "neana", "qatami", "shaatree",
    "shuraym", "sudais",
])


def dev_reciters() -> list[str]:
    import random
    return sorted(random.Random(2026).sample(ALL_RECITERS, 5))


def test_reciters() -> list[str]:
    d = set(dev_reciters())
    return [r for r in ALL_RECITERS if r not in d]


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------
def _from_manifest(name: str, mdir: Path, speaker_key=None) -> list[dict]:
    man = json.load(open(mdir / "manifest.json"))["samples"]
    out = []
    for s in man:
        expected = [(e["surah"], e["ayah"]) for e in
                    s.get("expected_verses", [{"surah": s["surah"], "ayah": s["ayah"]}])]
        also = [[(e["surah"], e["ayah"]) for e in alt] for alt in s.get("also_accept", [])]
        spk = s.get("reciter") or s.get("speaker") or s.get("source", "?")
        if speaker_key:
            spk = speaker_key(s)
        out.append({
            "corpus": name,
            "id": s["id"],
            "path": str(mdir / s["file"]),
            "expected": expected,
            "also_accept": also,
            "source": s.get("source", "?"),
            "category": s.get("category", "?"),
            "speaker": spk,
        })
    return out


def load_corpus(name: str) -> list[dict]:
    y = REPO / "v1-textmatch" / "benchmark"
    if name == "set_a":
        return _from_manifest(name, y / "test_corpus")
    if name == "set_b":
        return _from_manifest(name, y / "test_corpus_v2")
    if name == "set_c":
        return _from_manifest(name, y / "test_corpus_v3")
    if name == "neana":
        return _from_manifest(name, REPO / "benchmark" / "test_corpus_neana",
                              speaker_key=lambda s: "neana")
    if name == "personal193":
        return _from_manifest(name, REPO / "compare" / "corpus_personal_193",
                              speaker_key=lambda s: "retasy:" + s["id"])
    if name == "mixed100":
        return _from_manifest(name, REPO / "compare" / "corpus_mixed_100")
    if name.startswith(("stress_", "hard_")):
        return _from_manifest(name, CORPORA / name)
    raise ValueError(name)


REGRESSION_CORPORA = ["set_a", "set_b", "set_c", "neana", "personal193", "mixed100"]
STRESS_CORPORA = ["stress_dev", "stress_test"]
TRAIN_CORPORA = ["stress_train"]
HARD_CORPORA = ["hard_train", "hard_test"]


# ---------------------------------------------------------------------------
# Scoring (identical to compare/run_comparison.py so numbers are comparable)
# ---------------------------------------------------------------------------
def emissions(pred: dict) -> list[tuple]:
    if not pred or pred.get("surah", 0) == 0:
        return []
    s, a = pred["surah"], pred["ayah"]
    end = pred.get("ayah_end") or a
    return [(s, ay) for ay in range(a, end + 1)]


def score_one(expected, emitted) -> dict:
    if not expected:
        return {"recall": 1.0, "precision": 1.0, "acc": 1.0, "seq": 1.0}
    if not emitted:
        return {"recall": 0.0, "precision": 0.0, "acc": 0.0, "seq": 0.0}
    matched = 0; pi = 0; mp = set()
    for e in expected:
        for j in range(pi, len(emitted)):
            if emitted[j] == e:
                matched += 1; mp.add(j); pi = j + 1; break
    return {
        "recall": matched / len(expected),
        "precision": len(mp) / len(emitted),
        "acc": 1.0 if set(emitted) == set(expected) else 0.0,
        "seq": 1.0 if emitted == expected else 0.0,
    }


def score_sample(sample: dict, pred: dict) -> dict:
    em = emissions(pred)
    sc = score_one(sample["expected"], em)
    for alt in sample.get("also_accept", []):
        asc = score_one(alt, em)
        if asc["seq"] > sc["seq"]:
            sc = asc
    return sc


def aggregate(scores: list[dict]) -> dict:
    n = len(scores)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for k in ("recall", "precision", "acc", "seq"):
        out[k] = sum(s[k] for s in scores) / n
    out["seq_count"] = int(round(sum(s["seq"] for s in scores)))
    return out


# ---------------------------------------------------------------------------
# Acoustic model and log-prob cache
# ---------------------------------------------------------------------------
_MODEL = None


def _install_kaldialign_fallback():
    try:
        import kaldialign  # noqa: F401
        return
    except Exception:
        pass
    import types
    mod = types.ModuleType("kaldialign")
    mod.align = lambda ref, hyp, eps="<eps>": []
    sys.modules["kaldialign"] = mod


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    _install_kaldialign_fallback()
    import torch  # noqa: F401  (import before faiss, see README)
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nemo_logging
    nemo_logging.set_verbosity(nemo_logging.ERROR)
    m = EncDecHybridRNNTCTCBPEModel.restore_from(str(MODEL_PATH), map_location="cpu")
    m.eval()
    _MODEL = m
    return m


def load_audio(path: str) -> np.ndarray:
    from shared.audio import load_audio as _la
    return _la(path)


def logprobs_from_audio(audio: np.ndarray) -> np.ndarray:
    import torch
    m = load_model()
    with torch.no_grad():
        sig = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        length = torch.tensor([sig.shape[1]], dtype=torch.int64)
        processed, plen = m.preprocessor(input_signal=sig, length=length)
        encoded, elen = m.encoder(audio_signal=processed, length=plen)
        lp = m.ctc_decoder(encoder_output=encoded)
        lp = lp[0].cpu().numpy().astype(np.float32)
        return lp[: int(elen[0])]


def cache_path(sample: dict, tag: str = "nemo") -> Path:
    return CACHE / tag / sample["corpus"] / (sample["id"].replace("/", "_") + ".npy")


def get_logprobs(sample: dict, tag: str = "nemo") -> np.ndarray:
    return np.load(cache_path(sample, tag)).astype(np.float32)


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer():
    """SentencePiece tokenizer extracted from the .nemo archive (no NeMo needed)."""
    import sentencepiece as spm
    tok_path = CACHE / "tokenizer.model"
    if not tok_path.exists():
        import tarfile
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(MODEL_PATH) as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith("_tokenizer.model"))
            with tf.extractfile(member) as src, open(tok_path, "wb") as dst:
                dst.write(src.read())
    sp = spm.SentencePieceProcessor()
    sp.Load(str(tok_path))
    return sp


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0
