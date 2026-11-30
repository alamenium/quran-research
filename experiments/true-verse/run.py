# true-verse: c2c-direct with the changes evaluated in the final report
# (research/decoder.py, configuration FINAL in research/configs.py):
#   * exact CTC feasibility, unspoken marks removed from the text
#   * CTC scored in the model's own spelling (merged token classes, standard
#     orthography with and without vowel marks)
#   * word-position passage candidates (mid-verse starts/stops, >6 verses)
#   * the text gate is trusted only when the word-position aligner agrees
#   * lean candidate set
#
# TRUE_VERSE_RUNTIME=nemo (default) uses the NeMo checkpoint through PyTorch.
# TRUE_VERSE_RUNTIME=int8c / int8m / fp32 uses the ONNX export in
# research/lite/ with a NumPy front end and NumPy CTC (no PyTorch import).
#
# Same interface as experiments/c2c-direct/run.py: predict() + model_size().
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT))

import decoder  # noqa: E402
import equivalence  # noqa: E402
from configs import CONFIGS, FINAL  # noqa: E402

RUNTIME = os.getenv("TRUE_VERSE_RUNTIME", "nemo")
_enc = None
_load = None
_cfg = CONFIGS[FINAL]


def _ensure():
    global _enc, _load, _cfg
    if _enc is not None:
        return
    if RUNTIME == "nemo":
        from common import load_audio, load_model, logprobs_from_audio
        load_model()
        _enc, _load = logprobs_from_audio, load_audio
    else:
        import lite_runtime as L
        m = L.LiteModel(RUNTIME)
        _enc, _load = m.logprobs, L.load_audio_lite
        _cfg = dataclasses.replace(_cfg, ctc_backend="numpy")


_verifier = None


def _load_verifier():
    """Trained answer verifier (research/verifier.py). Needs scikit-learn; if it
    or the saved model is missing, answers are returned without p_error."""
    global _verifier
    if _verifier is None:
        try:
            import joblib
            _verifier = joblib.load(ROOT / "research" / "results" / "verifier_model.joblib")
        except Exception:
            _verifier = False
    return _verifier


def predict(audio_path: str) -> dict:
    _ensure()
    lp = _enc(_load(audio_path))
    r = decoder.decode(lp, _cfg, trace=True)
    if not r.get("surah"):
        return {"surah": 0, "ayah": 0, "ayah_end": None, "score": 0.0,
                "transcript": r.get("transcript", ""), "candidates": []}
    s, a, b = r["surah"], r["ayah"], r.get("ayah_end") or r["ayah"]
    verdict = {}
    ver = _load_verifier()
    if ver:
        import pandas as pd
        from features import compute_features
        f = compute_features(lp, r, _cfg)
        p = float(ver["model"].predict_proba(pd.DataFrame([f])[ver["features"]])[:, 1][0])
        # show=False: the app should ask the reader to keep reciting
        verdict = {"p_error": round(p, 4), "show": p < ver["threshold"]}
    return {
        **verdict,
        "surah": s, "ayah": a, "ayah_end": b, "score": round(float(r["score"]), 4),
        "transcript": r.get("transcript", ""), "source": r.get("source"),
        # word-for-word identical locations the audio cannot distinguish
        "same_text": [f"{x}:{y}" for x, y in equivalence.same_text_locations(s, a, b)],
        "candidates": [],
    }


def model_size() -> int:
    if RUNTIME == "nemo":
        return (ROOT / "data" / "nvidia-fastconformer-ar" / "model.nemo").stat().st_size
    return (ROOT / "research" / "lite" / f"fastconformer_ctc_{RUNTIME}.onnx").stat().st_size
