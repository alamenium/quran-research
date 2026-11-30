"""PyTorch-free inference path: NumPy log-mel front end, ONNX Runtime encoder,
NumPy CTC forward algorithm.

Only numpy, onnxruntime, sentencepiece, Levenshtein and an audio decoder are
needed at run time; NeMo and PyTorch are not.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LITE = Path(__file__).resolve().parent / "lite"


def load_audio_lite(path: str, sr: int = 16000) -> np.ndarray:
    """Mono float32 at 16 kHz via libsndfile + soxr (the resampler librosa
    uses by default). Containers libsndfile cannot read (m4a, webm) fall back
    to librosa."""
    try:
        import soundfile as sf
        import soxr
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if rate != sr:
            x = soxr.resample(x, rate, sr, quality="HQ")
        return x.astype(np.float32)
    except Exception:
        import librosa
        return librosa.load(path, sr=sr, mono=True)[0].astype(np.float32)


class Frontend:
    """NeMo AudioToMelSpectrogramPreprocessor (eval mode) in NumPy. Constants
    (mel filterbank, window) are copied from the checkpoint by export_onnx.py."""

    def __init__(self, path: Path = LITE / "frontend.npz"):
        z = np.load(path)
        self.fb = z["fb"].astype(np.float32)            # [80, 257]
        self.n_fft, self.hop, self.win = int(z["n_fft"]), int(z["hop"]), int(z["win"])
        self.preemph, self.guard = float(z["preemph"]), float(z["guard"])
        w = z["window"].astype(np.float32)
        pad = (self.n_fft - self.win) // 2
        self.window = np.pad(w, (pad, self.n_fft - self.win - pad))  # centred, like torch.stft

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        n = len(x)
        seq_len = n // self.hop          # NeMo get_seq_len with centre padding
        x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        xp = np.pad(x, (self.n_fft // 2, self.n_fft // 2))
        n_frames = 1 + (len(xp) - self.n_fft) // self.hop
        idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(n_frames)[:, None]
        frames = xp[idx] * self.window[None, :]
        spec = np.fft.rfft(frames, n=self.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)   # |X|^2
        mel = np.log(power @ self.fb.T + self.guard)                 # [frames, 80]
        v = mel[:seq_len]
        mean = v.mean(axis=0)
        std = np.sqrt(((v - mean) ** 2).sum(axis=0) / max(1, seq_len - 1)) + 1e-5
        out = (mel - mean) / std
        out[seq_len:] = 0.0
        return out.T[None].astype(np.float32), seq_len                 # [1, 80, frames]


class LiteModel:
    def __init__(self, variant: str = "int8", threads: int | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or int(os.getenv("LITE_THREADS", "4"))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(LITE / f"fastconformer_ctc_{variant}.onnx"),
                                         so, providers=["CPUExecutionProvider"])
        self.front = Frontend()

    def logprobs(self, audio: np.ndarray) -> np.ndarray:
        feats, n = self.front(audio)
        lp, = self.sess.run(None, {"audio_signal": feats,
                                   "length": np.array([n], dtype=np.int64)})
        T = -(-n // 8)     # three stride-2 convolutions: ceil(n / 8)
        return lp[0][:T].astype(np.float32)


def ctc_loss_numpy(em: np.ndarray, targets: list[list[int]], blank: int) -> np.ndarray:
    """CTC negative log-likelihood. Scaled forward algorithm (float64
    probability space, one renormalisation per frame), with the exact
    log-space recursion as a fallback when every target underflows.

    A target whose path to its final state underflows double precision returns
    inf, i.e. it is dropped. On 20 long and boundary clips that affected 19% of
    targets, all at least 12 nats per token worse than the winner."""
    out = ctc_loss_scaled(em, targets, blank)
    if not np.isfinite(out).any():
        out = ctc_loss_logspace(em, targets, blank)
    return out


def ctc_loss_scaled(em: np.ndarray, targets: list[list[int]], blank: int) -> np.ndarray:
    P = np.exp(np.asarray(em, dtype=np.float64))
    T = P.shape[0]
    N = len(targets)
    lens = np.array([len(t) for t in targets])
    S = 2 * int(lens.max()) + 1
    ext = np.full((N, S), blank, dtype=np.int64)
    for i, t in enumerate(targets):
        ext[i, 1:2 * len(t):2] = t
    valid = (np.arange(S)[None, :] < (2 * lens + 1)[:, None]).astype(np.float64)
    skip = np.zeros((N, S))
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    alpha = np.zeros((N, S))
    alpha[:, 0] = P[0, blank]
    alpha[:, 1] = np.where(lens > 0, P[0][ext[:, 1]], 0.0)
    alpha *= valid
    with np.errstate(divide="ignore", invalid="ignore"):
        c = alpha.sum(1)
        logc = np.log(c)
        alpha /= c[:, None]
        new = np.empty_like(alpha)
        e = np.empty_like(alpha)
        for t in range(1, T):
            np.copyto(new, alpha)
            new[:, 1:] += alpha[:, :-1]
            new[:, 2:] += alpha[:, :-2] * skip[:, 2:]
            np.take(P[t], ext, out=e)
            new *= e
            new *= valid
            c = new.sum(1)
            logc += np.log(c)
            np.divide(new, c[:, None], out=alpha)
        r = np.arange(N)
        ll = logc + np.log(alpha[r, 2 * lens] + alpha[r, np.maximum(2 * lens - 1, 0)])
    return -np.where(np.isfinite(ll), ll, -np.inf)


def ctc_loss_logspace(em: np.ndarray, targets: list[list[int]], blank: int) -> np.ndarray:
    """Exact batched forward algorithm in log space (slower)."""
    T = em.shape[0]
    N = len(targets)
    L = max(len(t) for t in targets)
    S = 2 * L + 1
    ext = np.full((N, S), blank, dtype=np.int64)
    for i, t in enumerate(targets):
        ext[i, 1:2 * len(t):2] = t
    lens = np.array([len(t) for t in targets])
    valid = np.arange(S)[None, :] < (2 * lens + 1)[:, None]
    # skip transition s-2 -> s allowed when ext[s] is a label != ext[s-2]
    skip = np.zeros((N, S), dtype=bool)
    skip[:, 2:] = (ext[:, 2:] != blank) & (ext[:, 2:] != ext[:, :-2])
    NEG = -1e30
    alpha = np.full((N, S), NEG)
    e0 = em[0][ext]
    alpha[:, 0] = e0[:, 0]
    alpha[:, 1] = np.where(lens > 0, e0[:, 1], NEG)
    alpha = np.where(valid, alpha, NEG)
    for t in range(1, T):
        a1 = np.full_like(alpha, NEG); a1[:, 1:] = alpha[:, :-1]
        a2 = np.full_like(alpha, NEG); a2[:, 2:] = alpha[:, :-2]
        a2 = np.where(skip, a2, NEG)
        m = np.maximum(np.maximum(alpha, a1), a2)
        s = np.exp(alpha - m) + np.exp(a1 - m) + np.exp(a2 - m)
        alpha = m + np.log(s) + em[t][ext]
        alpha = np.where(valid, alpha, NEG)
    end1 = alpha[np.arange(N), 2 * lens]
    end2 = alpha[np.arange(N), np.maximum(2 * lens - 1, 0)]
    m = np.maximum(end1, end2)
    ll = m + np.log(np.exp(end1 - m) + np.exp(end2 - m))
    ll = np.where(ll < -1e29, -np.inf, ll)
    return -ll
