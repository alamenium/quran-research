"""turns audio into a ctc log-prob vector for the embedding-retrieval experiment.

Uses the SAME acoustic model as the `nvidia-fastconformer` baseline
(`nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0`). This keeps the comparison
fair: the acoustic model is held fixed and the ONLY thing that changes is the
matching strategy:

    baseline           : audio -> CTC greedy decode -> fuzzy text match
    embedding-retrieval: audio -> mean-pooled CTC distribution -> FAISS retrieval

The verse "embedding" is the time-pooled CTC token distribution over the 1025
token vocab -- a speaker-invariant "soft bag of tokens". L2-normalized so a FAISS
inner-product index == cosine similarity.

NOTE: written against the proven flow in `scripts/export_onnx.py`; the NeMo
hybrid CTC-head call (`model.ctc_decoder(encoder_output=...)`) is verified at
runtime by `selftest()` once NeMo is installed.
"""

import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.audio import load_audio  # noqa: E402

MODEL_ID = "nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0"
LOCAL_MODEL_DIR = Path(
    os.getenv(
        "NVIDIA_FASTCONFORMER_LOCAL_MODEL_DIR",
        str(PROJECT_ROOT / "data" / "nvidia-fastconformer-ar"),
    )
)

# Blank is the last CTC index (NeMo: num_classes = vocab_size + 1, blank last).
# vocab.json confirms 1025 entries with index 1024 == "<blank>".
VOCAB_SIZE = 1025
BLANK_ID = VOCAB_SIZE - 1

_model = None


def _ensure_model():
    global _model
    if _model is not None:
        return _model
    os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")
    import torch  # noqa: F401
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nemo_logging

    nemo_logging.set_verbosity(nemo_logging.ERROR)
    source = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else MODEL_ID
    print(f"[encoder] loading FastConformer from {source} (cpu)...")
    _model = EncDecHybridRNNTCTCBPEModel.from_pretrained(model_name=source, map_location="cpu")
    _model.eval()
    return _model


def ctc_logprobs(audio: np.ndarray) -> np.ndarray:
    """Return [T, 1025] CTC log-probabilities for a 16 kHz mono float32 waveform.

    Uses the model's OWN preprocessor (80-bin mel) + encoder + CTC head, exactly
    as the baseline does for its decode -- so the features are identical.
    """
    import torch

    m = _ensure_model()
    with torch.no_grad():
        sig = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        length = torch.tensor([sig.shape[1]], dtype=torch.int64)
        processed, plen = m.preprocessor(input_signal=sig, length=length)
        encoded, elen = m.encoder(audio_signal=processed, length=plen)
        # Hybrid model CTC head; ConvASRDecoder applies log_softmax internally.
        log_probs = m.ctc_decoder(encoder_output=encoded)
        lp = log_probs[0].detach().cpu().numpy().astype(np.float32)
        t = int(elen[0]) if elen is not None else lp.shape[0]
        return lp[:t]


# Pooling variants. The brief literally specifies "logmean"; "probmean_noblank"
# (mean of softmax probs with the dominant blank channel dropped) is the more
# discriminative variant and is evaluated alongside it in validation.
POOLINGS = ("logmean", "probmean", "probmean_noblank")


def pool(lp: np.ndarray, pooling: str) -> np.ndarray:
    if pooling == "logmean":
        vec = lp.mean(axis=0)
    elif pooling == "probmean":
        vec = np.exp(lp).mean(axis=0)
    elif pooling == "probmean_noblank":
        p = np.exp(lp)[:, :BLANK_ID]  # drop blank channel
        vec = p.mean(axis=0)
    else:
        raise ValueError(f"unknown pooling: {pooling}")
    n = np.linalg.norm(vec)
    return (vec / n).astype(np.float32) if n > 0 else vec.astype(np.float32)


def embed(audio_or_path, pooling: str = "probmean_noblank") -> np.ndarray:
    """16 kHz waveform or audio path -> L2-normalized embedding vector."""
    if isinstance(audio_or_path, (str, Path)):
        audio = load_audio(str(audio_or_path))
    else:
        audio = np.asarray(audio_or_path, dtype=np.float32)
    return pool(ctc_logprobs(audio), pooling)


def embed_all_poolings(audio_or_path) -> dict:
    """Return {pooling: vec} computing logprobs once (for validation sweeps)."""
    if isinstance(audio_or_path, (str, Path)):
        audio = load_audio(str(audio_or_path))
    else:
        audio = np.asarray(audio_or_path, dtype=np.float32)
    lp = ctc_logprobs(audio)
    return {p: pool(lp, p) for p in POOLINGS}


def embed_dim(pooling: str = "probmean_noblank") -> int:
    return BLANK_ID if pooling == "probmean_noblank" else VOCAB_SIZE


def selftest():
    """Verify the NeMo CTC-head flow + greedy decode on one corpus file."""
    import json

    corpus = PROJECT_ROOT / "benchmark" / "test_corpus"
    wavs = sorted(corpus.glob("*.wav"))
    assert wavs, "no test wavs found"
    lp = ctc_logprobs(load_audio(str(wavs[0])))
    print(f"[selftest] {wavs[0].name}: logprobs shape={lp.shape} (expect [T, {VOCAB_SIZE}])")
    assert lp.shape[1] == VOCAB_SIZE, f"unexpected vocab dim {lp.shape[1]}"
    # Greedy decode sanity check against vocab.json.
    vocab = json.load(open(PROJECT_ROOT / "data" / "vocab.json"))
    ids = lp.argmax(-1)
    toks, prev = [], -1
    for i in ids:
        if i != prev and i != BLANK_ID:
            toks.append(vocab.get(str(int(i)), "?"))
        prev = i
    text = "".join(toks).replace("▁", " ").strip()
    print(f"[selftest] greedy decode: {text[:80]}")
    for p in POOLINGS:
        v = pool(lp, p)
        print(f"[selftest] pooling={p:18s} dim={v.shape[0]} norm={np.linalg.norm(v):.3f}")
    print("[selftest] OK")


if __name__ == "__main__":
    selftest()
