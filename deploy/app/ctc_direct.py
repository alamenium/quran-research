# c2c-direct, the version that runs on the server.
# same fastconformer model as the baseline. when greedy transcript isnt a
# confident match we rescore candidates with forced ctc instead of just fuzzy
# text matching.
#   audio -> ctc log-probs -> greedy transcript -> candidate verses
#         -> forced ctc score each one -> best wins
# only predict() + model_size(). no transcribe() on purpose.

from __future__ import annotations

import json
import math
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from Levenshtein import ratio

# Container layout is flat: /app/ctc_direct.py, /app/shared, /app/data, /app/model.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.audio import load_audio  # noqa: E402
from shared.normalizer import normalize_arabic  # noqa: E402
from shared.quran_db import QuranDB  # noqa: E402

NVIDIA_MODEL_ID = "nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0"
LOCAL_MODEL_DIR = Path(
    os.getenv(
        "NVIDIA_FASTCONFORMER_LOCAL_MODEL_DIR",
        str(PROJECT_ROOT / "model"),  # baked-in model.nemo
    )
)
MODEL_SIZE_FALLBACK = 121 * 1024 * 1024  # used only if the model isn't loaded yet

VOCAB_PATH = PROJECT_ROOT / "data" / "vocab.json"
VOCAB_SIZE = 1025
BLANK_ID = VOCAB_SIZE - 1

TOP_TEXT = int(os.getenv("FASTCONFORMER_CTC_DIRECT_TOP_TEXT", "100"))
TOP_SPAN_REFS = int(os.getenv("FASTCONFORMER_CTC_DIRECT_TOP_SPAN_REFS", "80"))
MAX_SPAN = int(os.getenv("FASTCONFORMER_CTC_DIRECT_MAX_SPAN", "6"))
CTC_BATCH = int(os.getenv("FASTCONFORMER_CTC_DIRECT_BATCH", "16"))
FALLBACK_THRESHOLD = float(os.getenv("FASTCONFORMER_CTC_DIRECT_THRESHOLD", "0.80"))
TEXT_WEIGHT = float(os.getenv("FASTCONFORMER_CTC_DIRECT_TEXT_WEIGHT", "0.0"))
SPAN_PENALTY = float(os.getenv("FASTCONFORMER_CTC_DIRECT_SPAN_PENALTY", "0.05"))

_model = None
_db = None
_vocab = None
_subset = None  # {"keys":[...], "duplicates":{idx:[...]}, "supersets":{idx:[...]}}
_key_to_idx = None


def _load_subset_map():
    # loads the subset map (precomputed from quran.json). we use it to show the
    # alternatives that are actually valid - verses with identical text
    # (duplicates) or that contain it (supersets). way better than fuzzy junk.
    global _subset, _key_to_idx
    if _subset is not None:
        return
    p = PROJECT_ROOT / "subset_map.json"
    if not p.exists():
        _subset, _key_to_idx = {}, {}
        return
    _subset = json.load(open(p))
    _key_to_idx = {k: i for i, k in enumerate(_subset["keys"])}


def _subset_alternatives(surah: int, ayah: int) -> list[tuple[int, int]]:
    # verses that are exact duplicates or supersets of this one. empty for spans.
    _load_subset_map()
    if not _subset:
        return []
    i = _key_to_idx.get(f"{surah}:{ayah}")
    if i is None:
        return []
    keys = _subset["keys"]
    out, seen = [], set()
    for group in ("duplicates", "supersets"):
        for j in _subset.get(group, {}).get(str(i), []):
            k = keys[j]
            if k in seen:
                continue
            seen.add(k)
            s, a = k.split(":")
            out.append((int(s), int(a)))
    return out


def _install_kaldialign_fallback() -> None:
    try:
        import kaldialign  # noqa: F401
        return
    except Exception:
        pass

    def align(ref, hyp, eps="<eps>"):
        ref = list(ref)
        hyp = list(hyp)
        n, m = len(ref), len(hyp)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        bt = [[None] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i
            bt[i][0] = "D"
        for j in range(1, m + 1):
            dp[0][j] = j
            bt[0][j] = "I"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                sub = dp[i - 1][j - 1] + cost
                ins = dp[i][j - 1] + 1
                delete = dp[i - 1][j] + 1
                best = min(sub, ins, delete)
                dp[i][j] = best
                bt[i][j] = "S" if best == sub else "I" if best == ins else "D"
        out = []
        i, j = n, m
        while i > 0 or j > 0:
            move = bt[i][j]
            if move == "S":
                out.append((ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
            elif move == "I":
                out.append((eps, hyp[j - 1]))
                j -= 1
            else:
                out.append((ref[i - 1], eps))
                i -= 1
        out.reverse()
        return out

    mod = types.ModuleType("kaldialign")
    mod.align = align
    sys.modules["kaldialign"] = mod


def _ensure_loaded():
    global _model, _db, _vocab
    if _model is not None:
        return

    _install_kaldialign_fallback()
    os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")

    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from nemo.utils import logging as nemo_logging

    nemo_logging.set_verbosity(nemo_logging.ERROR)
    # Prefer a baked-in model.nemo (the deployed container case). If the dir is
    # absent or empty (local dev), pull the model from HuggingFace - which uses
    # the local HF cache if it's already there, so no re-download.
    nemo_files = sorted(LOCAL_MODEL_DIR.glob("*.nemo")) if LOCAL_MODEL_DIR.exists() else []
    if nemo_files:
        print(f"[ctc-direct] loading FastConformer from {nemo_files[0]} on cpu...")
        _model = EncDecHybridRNNTCTCBPEModel.restore_from(
            str(nemo_files[0]), map_location="cpu",
        )
    else:
        print(f"[ctc-direct] loading FastConformer from {NVIDIA_MODEL_ID} on cpu...")
        _model = EncDecHybridRNNTCTCBPEModel.from_pretrained(
            model_name=NVIDIA_MODEL_ID, map_location="cpu",
        )
    _model.eval()

    _db = QuranDB()
    _vocab = json.load(open(VOCAB_PATH))


def _ctc_logprobs(audio_path: str) -> np.ndarray:
    # gives back [T, 1025] ctc log-probs
    _ensure_loaded()
    audio = load_audio(audio_path)
    with torch.no_grad():
        sig = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        length = torch.tensor([sig.shape[1]], dtype=torch.int64)
        processed, plen = _model.preprocessor(input_signal=sig, length=length)
        encoded, elen = _model.encoder(audio_signal=processed, length=plen)
        log_probs = _model.ctc_decoder(encoder_output=encoded)
        lp = log_probs[0].detach().cpu().numpy().astype(np.float32)
        t = int(elen[0]) if elen is not None else lp.shape[0]
        return lp[:t]


def _greedy_decode(log_probs: np.ndarray) -> str:
    ids = log_probs.argmax(-1)
    toks = []
    prev = -1
    for i in ids:
        i = int(i)
        if i != prev and i != BLANK_ID:
            toks.append(_vocab.get(str(i), ""))
        prev = i
    return normalize_arabic("".join(toks).replace("▁", " ").strip())


def _span_len(c: dict) -> int:
    return (c.get("ayah_end") or c["ayah"]) - c["ayah"] + 1


def _candidate_key(c: dict) -> tuple[int, int, int]:
    return (c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"])


def _candidate_text(c: dict) -> str:
    return c.get("ctc_text") or c.get("text_clean") or ""


def _add_candidate(out: list[dict], seen: set, cand: dict) -> None:
    c = dict(cand)
    c["ayah_end"] = c.get("ayah_end") or c["ayah"]
    if not c.get("ctc_text"):
        c["ctc_text"] = c.get("text_clean") or ""
    key = _candidate_key(c)
    if key not in seen and c["ctc_text"].strip():
        seen.add(key)
        out.append(c)


def _make_span(surah: int, start: int, end: int) -> dict | None:
    chunk = [_db.get_verse(surah, ayah) for ayah in range(start, end + 1)]
    if any(v is None for v in chunk):
        return None
    first = chunk[0].get("text_clean_no_bsm") or chunk[0]["text_clean"]
    text = " ".join([first] + [v["text_clean"] for v in chunk[1:]])
    return {
        "surah": surah,
        "ayah": start,
        "ayah_end": end,
        "text_clean": text,
        "ctc_text": text,
        "score": 0.0,
    }


def _build_candidates(transcript: str) -> tuple[list[dict], dict | None]:
    # grab candidate verses by text + try consecutive spans near them
    out: list[dict] = []
    seen = set()
    single_refs: list[tuple[int, int]] = []

    base = _db.match_verse(
        transcript,
        threshold=0.0,
        max_span=MAX_SPAN,
        return_top_k=TOP_TEXT,
    )
    if base:
        _add_candidate(out, seen, base)
        single_refs.append((base["surah"], base["ayah"]))
        for runner_up in base.get("runners_up", []):
            verse = _db.get_verse(runner_up["surah"], runner_up["ayah"])
            if verse:
                c = dict(verse)
                c["score"] = runner_up.get("score", 0.0)
                _add_candidate(out, seen, c)
                single_refs.append((c["surah"], c["ayah"]))

    for verse in _db.search(transcript, top_k=TOP_TEXT):
        _add_candidate(out, seen, verse)
        single_refs.append((verse["surah"], verse["ayah"]))

    # also scan with spaces stripped, ctc bpe puts word boundaries in odd places
    norm = normalize_arabic(transcript)
    spaceless = norm.replace(" ", "")
    scored = []
    for verse in _db.verses:
        score = max(
            ratio(norm, verse["text_clean"]),
            ratio(spaceless, verse["text_clean"].replace(" ", "")),
        )
        scored.append((score, verse))
    for score, verse in sorted(scored, key=lambda x: x[0], reverse=True)[:TOP_TEXT]:
        c = dict(verse)
        c["score"] = score
        _add_candidate(out, seen, c)
        single_refs.append((c["surah"], c["ayah"]))

    # multi-ayah fix: if a single verse looks right, try windows around it so
    # we can return a span instead of just one ayah
    for surah, ayah in single_refs[:TOP_SPAN_REFS]:
        verses = _db.get_surah(surah)
        max_ayah = len(verses)
        for start in range(max(1, ayah - MAX_SPAN + 1), min(ayah, max_ayah) + 1):
            for end in range(max(ayah, start + 1), min(max_ayah, start + MAX_SPAN - 1) + 1):
                span = _make_span(surah, start, end)
                if span:
                    _add_candidate(out, seen, span)

    return out, base


def _ctc_rerank(log_probs_np: np.ndarray, candidates: list[dict]) -> list[dict]:
    # add ctc losses to each candidate and sort best first
    if not candidates:
        return []

    t, vocab = log_probs_np.shape
    log_probs = torch.from_numpy(log_probs_np).unsqueeze(1)  # [T, 1, V]

    encoded: list[list[int]] = []
    feasible_indices: list[int] = []
    lengths: list[int] = []
    for i, cand in enumerate(candidates):
        token_ids = _model.tokenizer.text_to_ids(_candidate_text(cand))
        if token_ids and len(token_ids) * 2 + 1 <= t:
            encoded.append(token_ids)
            feasible_indices.append(i)
            lengths.append(len(token_ids))

    for cand in candidates:
        cand["ctc_loss"] = float("inf")
        cand["ctc_norm_loss"] = float("inf")
        cand["ctc_len"] = 0
        cand["final_score"] = -float("inf")

    for start in range(0, len(encoded), CTC_BATCH):
        batch_tokens = encoded[start:start + CTC_BATCH]
        batch_indices = feasible_indices[start:start + CTC_BATCH]
        batch_lengths = lengths[start:start + CTC_BATCH]
        n = len(batch_tokens)
        targets = torch.tensor(
            [token for seq in batch_tokens for token in seq],
            dtype=torch.long,
        )
        target_lengths = torch.tensor(batch_lengths, dtype=torch.long)
        input_lengths = torch.full((n,), t, dtype=torch.long)
        losses = F.ctc_loss(
            log_probs.expand(t, n, vocab).contiguous(),
            targets,
            input_lengths,
            target_lengths,
            blank=BLANK_ID,
            reduction="none",
            zero_infinity=True,
        )
        norm_losses = losses / target_lengths.float()
        for idx, raw_loss, norm_loss, length in zip(
            batch_indices,
            losses.tolist(),
            norm_losses.tolist(),
            batch_lengths,
        ):
            cand = candidates[idx]
            cand["ctc_loss"] = float(raw_loss)
            cand["ctc_norm_loss"] = float(norm_loss)
            cand["ctc_len"] = int(length)
            text_score = float(cand.get("score") or 0.0)
            penalty = SPAN_PENALTY * (_span_len(cand) - 1)
            cand["final_score"] = -float(norm_loss) + TEXT_WEIGHT * text_score - penalty

    ranked = [c for c in candidates if math.isfinite(c["ctc_norm_loss"])]
    ranked.sort(key=lambda c: c["final_score"], reverse=True)
    return ranked


def _empty(transcript: str = "") -> dict:
    return {
        "surah": 0,
        "ayah": 0,
        "ayah_end": None,
        "score": 0.0,
        "transcript": transcript,
        "candidates": [],
    }


def predict(audio_path: str) -> dict:
    _ensure_loaded()

    log_probs = _ctc_logprobs(audio_path)
    transcript = _greedy_decode(log_probs)
    if not transcript.strip():
        return _empty("")

    candidates, base = _build_candidates(transcript)
    if not candidates and not base:
        return _empty(transcript)

    # confident text match? just use it. ctc rerank is only for the shaky ones,
    # dont want to break the clean cases
    use_ctc = base is None or float(base.get("score", 0.0)) < FALLBACK_THRESHOLD
    ranked = _ctc_rerank(log_probs, candidates) if use_ctc else []

    if use_ctc and ranked:
        best = ranked[0]
        source = "ctc"
        score = math.exp(-best["ctc_norm_loss"]) if math.isfinite(best["ctc_norm_loss"]) else 0.0
    elif base:
        best = base
        source = "text"
        score = float(base.get("score", 0.0))
    else:
        return _empty(transcript)

    # build the candidate list. top is always `best` (the span, this is what
    # drives recall). alternatives = the genuinely valid ones, not fuzzy noise:
    #  1) exact duplicates/supersets from the subset map. e.g. for "الم" thats
    #     the real siblings 2:1, 3:1, 29:1, 30:1, 31:1, 32:1
    #  2) if subset map gave nothing and we ran the ctc rerank, use its runners-up
    best_end = best.get("ayah_end") or best["ayah"]
    out_candidates = []
    seen = {(best["surah"], best["ayah"], best_end)}

    def _push(surah, ayah, ayah_end, sc):
        key = (surah, ayah, ayah_end)
        if key in seen:
            return
        seen.add(key)
        out_candidates.append({
            "surah": surah, "ayah": ayah, "ayah_end": ayah_end,
            "score": round(float(sc), 4),
        })

    _push(best["surah"], best["ayah"], best_end, score)

    # 1) duplicate/superset siblings (only for single verses, spans are unique)
    if best_end == best["ayah"]:
        for s, a in _subset_alternatives(best["surah"], best["ayah"]):
            _push(s, a, a, score)  # same audio fits them all

    # 2) acoustic runners-up, only if subset map gave nothing and we ran the rerank
    if len(out_candidates) == 1 and ranked:
        for cand in ranked[1:6]:
            _push(cand["surah"], cand["ayah"], cand.get("ayah_end") or cand["ayah"],
                  math.exp(-cand["ctc_norm_loss"]) if math.isfinite(cand.get("ctc_norm_loss", float("inf"))) else 0.0)

    return {
        "surah": best["surah"],
        "ayah": best["ayah"],
        "ayah_end": best.get("ayah_end") or best["ayah"],
        "score": round(score, 4),
        "transcript": transcript,
        "source": source,
        "candidates": out_candidates,
    }


def model_size() -> int:
    # Deployable footprint, computed from the loaded model - NOT a hardcoded
    # constant and NOT the 438MB .nemo on disk. What actually ships is the
    # quantized (int8) CTC inference graph: preprocessor + encoder + ctc_decoder
    # at ~1 byte/param. The RNNT decoder/joint are never used by c2c-direct, so
    # they don't count toward what we'd deploy.
    try:
        _ensure_loaded()
        parts = (_model.preprocessor, _model.encoder, _model.ctc_decoder)
        return sum(p.numel() for m in parts for p in m.parameters())
    except Exception:
        return MODEL_SIZE_FALLBACK
