"""c2c-direct decoding on precomputed CTC log-probabilities, with a switch for
each change evaluated in the final report.

Config() with defaults reproduces experiments/c2c-direct/run.py exactly
(research/check_reproduction.py: 876/876 identical answers). Switches:

  early_gate   decide on the greedy-text gate *before* building fallback
               candidates. Same answers, less work.
  feasibility  "strict": original 2|z|+1 <= T screen. "exact": the CTC
               condition |z| + (#adjacent repeats) <= T.
  text_fix     drop the hizb (U+06DE) and sajdah (U+06E9) markers that the
               cleaned text stores as stand-alone "words", and the small waw /
               small yeh (U+06E5/6) that the normaliser leaves in place. These
               are not spoken and map to <unk> in the model's vocabulary.
  ctc_target   "clean": CTC target = the cleaned Uthmani string (original).
               "ortho": score in the model's own output space. Tokens with the
               same normalised spelling are merged (log-sum-exp), vowel-only
               and punctuation tokens are folded into blank, and the target is
               the verse in standard spelling, with and without vowel marks
               (best of the two kept).
  passage      add word-position candidates: align the transcript to the
               Quran as one word sequence and score only the words between
               the aligned start and end (may sit mid-verse, may exceed
               max_span verses).
  gate_check   extra conditions before trusting a confident text match.
               "none" (original), "cap": distrust a match that hit max_span,
               "agree": distrust it when the word-position aligner lands on a
               different verse range.
  scoring      "norm": per-token log-likelihood minus 0.05 per extra verse
               (original). "raw": total log p(z|x).
"""
from __future__ import annotations

import copy
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from Levenshtein import ratio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BLANK_ID, REPO, tokenizer  # noqa: E402
import orthography  # noqa: E402
from shared.normalizer import normalize_arabic  # noqa: E402
from shared.quran_db import QuranDB  # noqa: E402


@dataclass
class Config:
    early_gate: bool = False
    feasibility: str = "strict"
    text_fix: bool = False
    ctc_target: str = "clean"
    passage: bool = False
    gate_check: str = "none"
    scoring: str = "norm"
    threshold: float = 0.80
    max_span: int = 6
    top_text: int = 100
    top_span_refs: int = 80
    span_penalty: float = 0.05
    passage_regions: int = 4
    passage_slack: int = 2
    ctc_backend: str = "torch"     # "numpy": no PyTorch import (lite runtime)
    # "full": original candidate builder (~1,500 candidates). "lean": 40 best
    # single verses by text score, spans around the best 10, length screen.
    cand_mode: str = "full"
    lean_singles: int = 40
    lean_span_refs: int = 10
    # "both": score plain and vowelled spellings; "auto": use the greedy
    # output to tell which mode the model is in on this clip
    vowel_mode: str = "both"
    name: str = field(default="")


# ---------------------------------------------------------------------------
# Text stores
# ---------------------------------------------------------------------------
_DB: dict[bool, QuranDB] = {}
_SP = None
_VOCAB = None
_INDEX: dict[bool, "PassageIndex"] = {}


def _fix_text(t: str | None) -> str | None:
    if t is None:
        return None
    t = t.replace("ۥ", "").replace("ۦ", "")
    return " ".join(w for w in t.split() if w not in ("۞", "۩"))


def db(fixed: bool = False) -> QuranDB:
    if fixed not in _DB:
        d = QuranDB()
        if fixed:
            for v in d.verses:
                v["text_clean"] = _fix_text(v["text_clean"])
                if v.get("text_clean_no_bsm"):
                    v["text_clean_no_bsm"] = _fix_text(v["text_clean_no_bsm"])
            d._build_trigram_index()
        _DB[fixed] = d
    return _DB[fixed]


def sp():
    global _SP
    if _SP is None:
        _SP = tokenizer()
    return _SP


def vocab() -> dict:
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = json.load(open(REPO / "data" / "vocab.json"))
    return _VOCAB


_TOK_CACHE: dict[str, list[int]] = {}


def text_to_ids(text: str) -> list[int]:
    ids = _TOK_CACHE.get(text)
    if ids is None:
        ids = sp().encode_as_ids(text)
        _TOK_CACHE[text] = ids
    return ids


def greedy_decode(lp: np.ndarray) -> str:
    ids = lp.argmax(-1)
    toks, prev = [], -1
    v = vocab()
    for i in ids:
        i = int(i)
        if i != prev and i != BLANK_ID:
            toks.append(v.get(str(i), ""))
        prev = i
    return normalize_arabic("".join(toks).replace("▁", " ").strip())


# ---------------------------------------------------------------------------
# Original candidate builder (logic of experiments/c2c-direct/run.py)
# ---------------------------------------------------------------------------
def _span_len(c):
    return (c.get("ayah_end") or c["ayah"]) - c["ayah"] + 1


def _rng(c):
    return (c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"])


def _add(out, seen, cand):
    c = dict(cand)
    c["ayah_end"] = c.get("ayah_end") or c["ayah"]
    if not c.get("ctc_text"):
        c["ctc_text"] = c.get("text_clean") or ""
    key = (c["surah"], c["ayah"], c["ayah_end"], c.get("w0"), c.get("w1"))
    if key not in seen and c["ctc_text"].strip():
        seen.add(key)
        out.append(c)


def _make_span(d, surah, start, end):
    chunk = [d.get_verse(surah, a) for a in range(start, end + 1)]
    if any(v is None for v in chunk):
        return None
    first = chunk[0].get("text_clean_no_bsm") or chunk[0]["text_clean"]
    text = " ".join([first] + [v["text_clean"] for v in chunk[1:]])
    return {"surah": surah, "ayah": start, "ayah_end": end, "text_clean": text,
            "ctc_text": text, "score": 0.0}


def base_match(transcript: str, cfg: Config):
    return db(cfg.text_fix).match_verse(transcript, threshold=0.0, max_span=cfg.max_span,
                                        return_top_k=cfg.top_text)


def build_candidates_lean(transcript: str, base, cfg: Config) -> list[dict]:
    """Same three text retrievers as the original, but only the strongest
    singles are kept and spans are built around the top few of them."""
    d = db(cfg.text_fix)
    singles: dict[tuple, tuple[float, dict]] = {}

    def offer(v, s):
        k = (v["surah"], v["ayah"])
        if k not in singles or s > singles[k][0]:
            singles[k] = (s, v)

    if base:
        for ru in base.get("runners_up", []):
            v = d.get_verse(ru["surah"], ru["ayah"])
            if v:
                offer(v, ru.get("score", 0.0))
    for v in d.search(transcript, top_k=cfg.lean_singles):
        offer(v, v["score"])
    norm = normalize_arabic(transcript)
    spaceless = norm.replace(" ", "")
    scored = []
    for v in d.verses:
        scored.append((max(ratio(norm, v["text_clean"]),
                           ratio(spaceless, v["text_clean"].replace(" ", ""))), v))
    scored.sort(key=lambda x: x[0], reverse=True)
    for s, v in scored[:cfg.lean_singles]:
        offer(v, s)
    ranked = sorted(singles.values(), key=lambda x: -x[0])[:cfg.lean_singles]
    out, seen = [], set()
    if base:
        _add(out, seen, base)
    n = max(1, len(norm))
    for s, v in ranked:
        c = dict(v); c["score"] = s
        if len(c["text_clean"]) <= 3 * n + 20:
            _add(out, seen, c)
    for s, v in ranked[:cfg.lean_span_refs]:
        surah, ayah = v["surah"], v["ayah"]
        max_ayah = len(d.get_surah(surah))
        for start in range(max(1, ayah - cfg.max_span + 1), min(ayah, max_ayah) + 1):
            for end in range(max(ayah, start + 1), min(max_ayah, start + cfg.max_span - 1) + 1):
                span = _make_span(d, surah, start, end)
                if span and len(span["text_clean"]) <= 2 * n + 20:
                    _add(out, seen, span)
    return out


def build_candidates(transcript: str, base, cfg: Config) -> list[dict]:
    if cfg.cand_mode == "lean":
        return build_candidates_lean(transcript, base, cfg)
    d = db(cfg.text_fix)
    out, seen, single_refs = [], set(), []
    if base:
        _add(out, seen, base)
        single_refs.append((base["surah"], base["ayah"]))
        for ru in base.get("runners_up", []):
            v = d.get_verse(ru["surah"], ru["ayah"])
            if v:
                c = dict(v); c["score"] = ru.get("score", 0.0)
                _add(out, seen, c)
                single_refs.append((c["surah"], c["ayah"]))
    for v in d.search(transcript, top_k=cfg.top_text):
        _add(out, seen, v)
        single_refs.append((v["surah"], v["ayah"]))
    norm = normalize_arabic(transcript)
    spaceless = norm.replace(" ", "")
    scored = []
    for v in d.verses:
        s = max(ratio(norm, v["text_clean"]),
                ratio(spaceless, v["text_clean"].replace(" ", "")))
        scored.append((s, v))
    for s, v in sorted(scored, key=lambda x: x[0], reverse=True)[:cfg.top_text]:
        c = dict(v); c["score"] = s
        _add(out, seen, c)
        single_refs.append((c["surah"], c["ayah"]))
    for surah, ayah in single_refs[:cfg.top_span_refs]:
        max_ayah = len(d.get_surah(surah))
        for start in range(max(1, ayah - cfg.max_span + 1), min(ayah, max_ayah) + 1):
            for end in range(max(ayah, start + 1), min(max_ayah, start + cfg.max_span - 1) + 1):
                span = _make_span(d, surah, start, end)
                if span:
                    _add(out, seen, span)
    return out


# ---------------------------------------------------------------------------
# Word-position passage index
# ---------------------------------------------------------------------------
class PassageIndex:
    """The Quran as one word sequence; word i maps to (surah, ayah). Also holds
    each word in standard spelling (plain and vowelled) for CTC targets."""

    def __init__(self, fixed: bool):
        d = db(fixed)
        self.words, self.ref = [], []
        self.std = {False: [], True: []}
        self.verse_start, self.verse_end, self.surah_range = {}, {}, {}
        for v in d.verses:
            key = (v["surah"], v["ayah"])
            ws = (v.get("text_clean_no_bsm") or v["text_clean"]).split()
            if fixed:
                for vow in (False, True):
                    sw = orthography.verse_words(v, vow)
                    assert len(sw) == len(ws), key
                    self.std[vow].extend(sw)
            s0 = self.surah_range.get(v["surah"], (len(self.words), None))[0]
            self.verse_start[key] = len(self.words)
            self.words.extend(ws)
            self.ref.extend([key] * len(ws))
            self.verse_end[key] = len(self.words) - 1
            self.surah_range[v["surah"]] = (s0, len(self.words))
        self.n = len(self.words)
        self.unigram = defaultdict(list)
        self.bigram = defaultdict(list)
        for i, w in enumerate(self.words):
            self.unigram[w].append(i)
            if i + 1 < self.n:
                self.bigram[(w, self.words[i + 1])].append(i)

    def surah_of(self, i: int) -> int:
        return self.ref[i][0]


def passage_index(fixed: bool) -> PassageIndex:
    if fixed not in _INDEX:
        _INDEX[fixed] = PassageIndex(fixed)
    return _INDEX[fixed]


def _sellers_end(t: np.ndarray, r: np.ndarray) -> tuple[int, int]:
    """Edit distance of all of t against the best substring of r (free start
    and end in r). Returns (end_exclusive, distance)."""
    m = len(r)
    prev = np.zeros(m + 1, dtype=np.int32)
    idx = np.arange(m + 1, dtype=np.int32)
    c = np.empty(m + 1, dtype=np.int32)
    for i in range(1, len(t) + 1):
        c[0] = i
        np.minimum(prev[:-1] + (r != t[i - 1]), prev[1:] + 1, out=c[1:])
        prev = idx + np.minimum.accumulate(c - idx)
    end = int(np.argmin(prev))
    return end, int(prev[end])


def align_region(trans_chars: str, w0: int, w1: int, idx: PassageIndex):
    words = idx.words[w0:w1]
    rchars, rword = [], []
    for k, w in enumerate(words):
        rchars.extend(w)
        rword.extend([w0 + k] * len(w))
    if not rchars or not trans_chars:
        return None
    alphabet = {ch: i for i, ch in enumerate(sorted(set(rchars) | set(trans_chars)))}
    r = np.array([alphabet[c] for c in rchars], dtype=np.int32)
    t = np.array([alphabet[c] for c in trans_chars], dtype=np.int32)
    end, dist = _sellers_end(t, r)
    rev_end, _ = _sellers_end(t[::-1], r[:end][::-1])
    start = end - rev_end
    if end <= start:
        return None
    return rword[start], rword[end - 1], dist


def passage_regions(transcript: str, cfg: Config) -> list[tuple]:
    """Aligned (surah, first_word, last_word, edit_distance) for the best seed
    clusters, strongest first."""
    idx = passage_index(cfg.text_fix)
    tw = transcript.split()
    if len(tw) < 2:
        return []
    votes = []
    for j in range(len(tw)):
        if j + 1 < len(tw):
            hits = idx.bigram.get((tw[j], tw[j + 1]), [])
            if 0 < len(hits) <= 200:
                w = math.log(idx.n / len(hits))
                votes.extend((p - j, w, p) for p in hits)
        hits = idx.unigram.get(tw[j], [])
        if 0 < len(hits) <= 30:
            w = 0.5 * math.log(idx.n / len(hits))
            votes.extend((p - j, w, p) for p in hits)
    if not votes:
        return []
    votes.sort()
    tol = max(4, int(0.25 * len(tw)))
    clusters, cur = [], [votes[0]]
    for v in votes[1:]:
        if v[0] - cur[-1][0] <= tol and idx.surah_of(v[2]) == idx.surah_of(cur[-1][2]):
            cur.append(v)
        else:
            clusters.append(cur); cur = [v]
    clusters.append(cur)
    clusters.sort(key=lambda c: -sum(x[1] for x in c))
    trans_chars = transcript.replace(" ", "")
    out = []
    for cl in clusters[:cfg.passage_regions]:
        diag = int(np.median([x[0] for x in cl]))
        surah = idx.surah_of(cl[0][2])
        s0, s1 = idx.surah_range[surah]
        w0, w1 = max(s0, diag - 8), min(s1, diag + len(tw) + 8)
        if w1 <= w0:
            continue
        al = align_region(trans_chars, w0, w1, idx)
        if al:
            out.append((surah, al[0], al[1], al[2] / max(1, len(trans_chars))))
    return out


def passage_candidates(regions, cfg: Config) -> list[dict]:
    idx = passage_index(cfg.text_fix)
    out = []
    k = cfg.passage_slack
    for surah, a, b, cer in regions:
        s0, s1 = idx.surah_range[surah]
        for aa in range(max(s0, a - k), min(b, a + k) + 1):
            for bb in range(max(aa, b - k), min(s1 - 1, b + k) + 1):
                text = " ".join(idx.words[aa:bb + 1])
                out.append({"surah": surah, "ayah": idx.ref[aa][1], "ayah_end": idx.ref[bb][1],
                            "ctc_text": text, "text_clean": text, "score": 0.0,
                            "w0": aa, "w1": bb, "passage": True, "align_cer": cer})
    return out


# ---------------------------------------------------------------------------
# CTC scoring
# ---------------------------------------------------------------------------
_CLASSES = None


def classes():
    """Merge vocabulary tokens that normalise to the same string. Returns
    (token->class array, number of classes, blank class id, piece->class)."""
    global _CLASSES
    if _CLASSES is None:
        v = vocab()
        key_to_c, tok_c = {}, np.zeros(1025, dtype=np.int64)
        blank_like = []
        for i in range(1024):
            p = v[str(i)]
            lead = p.startswith("▁")
            n = normalize_arabic(p.replace("▁", "")).replace(" ", "")
            if i == 0:
                n = "<unk>"
            if not n and not lead:
                blank_like.append(i)          # vowel marks only
                continue
            if n and all(ch in ".،؟!:؛,?" for ch in n):
                blank_like.append(i)          # punctuation
                continue
            key = ("▁" if lead else "") + n
            tok_c[i] = key_to_c.setdefault(key, len(key_to_c))
        nb = len(key_to_c)
        for i in blank_like + [BLANK_ID]:
            tok_c[i] = nb
        A = np.zeros((1025, nb + 1), dtype=np.float32)
        A[np.arange(1025), tok_c] = 1.0
        _CLASSES = (tok_c, nb + 1, nb, A)
    return _CLASSES


def merged_logprobs(lp: np.ndarray) -> np.ndarray:
    _, _, _, A = classes()
    P = np.exp(lp.astype(np.float64))
    return np.log(np.maximum(P @ A.astype(np.float64), 1e-37)).astype(np.float32)


def ctc_min_frames(ids) -> int:
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


def vowel_options(lp: np.ndarray, cfg: Config) -> tuple[bool, ...]:
    """Which spellings to score. The greedy output shows whether the model is
    writing vowel marks on this clip (it switches between the two styles)."""
    if cfg.vowel_mode != "auto":
        return (False, True)
    ids = lp.argmax(-1)
    v = vocab()
    raw = "".join(v.get(str(int(i)), "") for i in ids if int(i) != BLANK_ID)
    letters = sum(1 for ch in raw if "ء" <= ch <= "ي")
    marks = sum(1 for ch in raw if "ً" <= ch <= "ْ")
    frac = marks / max(1, letters)
    if frac >= 0.25:
        return (True,)
    if frac <= 0.03:
        return (False,)
    return (False, True)


def _ortho_targets(c: dict, cfg: Config, vowels=(False, True)) -> list[list[int]]:
    """Class-id targets for a candidate: standard spelling with and without
    vowels, and with an optional basmala when it starts a surah's first verse."""
    idx = passage_index(True)
    tok_c, _, blank_c, _ = classes()
    if "w0" in c and c.get("w0") is not None:
        w0, w1 = c["w0"], c["w1"]
    else:
        w0 = idx.verse_start[(c["surah"], c["ayah"])]
        w1 = idx.verse_end[(c["surah"], c.get("ayah_end") or c["ayah"])]
    bsm_opts = [False]
    if c["ayah"] == 1 and c["surah"] not in (1, 9) and w0 == idx.verse_start[(c["surah"], 1)]:
        bsm_opts.append(True)
    out = []
    for vow in vowels:
        body = " ".join(idx.std[vow][w0:w1 + 1])
        for bsm in bsm_opts:
            text = (orthography.BASMALA[vow] + " " + body) if bsm else body
            ids = [int(tok_c[t]) for t in text_to_ids(text)]
            ids = [i for i in ids if i != blank_c]
            if ids:
                out.append(ids)
    return out


def ctc_rerank(lp: np.ndarray, candidates: list[dict], cfg: Config, batch: int = 64):
    T = lp.shape[0]
    if cfg.ctc_target == "ortho":
        em = merged_logprobs(lp)
        blank = classes()[2]
        vowels = vowel_options(lp, cfg)
    else:
        em, blank = lp, BLANK_ID
    jobs = []                       # (candidate index, target ids)
    for i, c in enumerate(candidates):
        c["ctc_loss"] = float("inf"); c["ctc_norm_loss"] = float("inf")
        c["final_score"] = -float("inf"); c["ctc_len"] = 0
        if cfg.ctc_target == "ortho":
            targets = _ortho_targets(c, cfg, vowels)
        else:
            targets = [text_to_ids(c["ctc_text"])]
        ok_any = False
        for ids in targets:
            ok = bool(ids) and (2 * len(ids) + 1 <= T if cfg.feasibility == "strict"
                                else ctc_min_frames(ids) <= T)
            if ok:
                jobs.append((i, ids)); ok_any = True
        c["feasible"] = ok_any
    if not jobs:
        return []
    used = sorted({t for _, ids in jobs for t in ids})
    remap = {t: k for k, t in enumerate(used)}
    small = np.ascontiguousarray(np.concatenate([em[:, used], em[:, [blank]]], axis=1))
    sb = len(used)
    if cfg.ctc_backend == "torch":
        import torch
        import torch.nn.functional as F
        lpt = torch.from_numpy(small).unsqueeze(1)
    else:
        batch = max(batch, 256)     # NumPy cost is mostly per-call overhead
    for s in range(0, len(jobs), batch):
        bj = jobs[s:s + batch]
        n = len(bj)
        if cfg.ctc_backend == "torch":
            targets = torch.tensor([remap[t] for _, ids in bj for t in ids], dtype=torch.long)
            tl = torch.tensor([len(ids) for _, ids in bj], dtype=torch.long)
            il = torch.full((n,), T, dtype=torch.long)
            losses = F.ctc_loss(lpt.expand(T, n, small.shape[1]), targets, il, tl,
                                blank=sb, reduction="none", zero_infinity=False).tolist()
        else:
            from lite_runtime import ctc_loss_numpy
            losses = ctc_loss_numpy(small, [[remap[t] for t in ids] for _, ids in bj], sb).tolist()
        for (i, ids), loss in zip(bj, losses):
            if not math.isfinite(loss):
                continue
            c = candidates[i]
            if loss < c["ctc_loss"]:
                c["ctc_loss"] = loss
                c["ctc_len"] = len(ids)
                c["ctc_norm_loss"] = loss / len(ids)
    for c in candidates:
        if math.isfinite(c["ctc_loss"]):
            if cfg.scoring == "raw":
                c["final_score"] = -c["ctc_loss"]
            else:
                c["final_score"] = -c["ctc_norm_loss"] - cfg.span_penalty * (_span_len(c) - 1)
    ranked = [c for c in candidates if math.isfinite(c["ctc_loss"])]
    ranked.sort(key=lambda c: c["final_score"], reverse=True)
    return ranked


# ---------------------------------------------------------------------------
# Full decode
# ---------------------------------------------------------------------------
def _empty(info):
    return {"surah": 0, "ayah": 0, "ayah_end": None, "score": 0.0, **info}


def decode(lp: np.ndarray, cfg: Config, trace: bool = False) -> dict:
    transcript = greedy_decode(lp)
    info = {"transcript": transcript, "T": int(lp.shape[0])}
    if not transcript.strip():
        return _empty(info)
    base = base_match(transcript, cfg)
    base_score = float(base.get("score", 0.0)) if base else 0.0
    info["base_score"] = base_score
    info["base_span"] = _span_len(base) if base else 0
    confident = base is not None and base_score >= cfg.threshold
    regions = None
    if confident and cfg.gate_check == "cap" and _span_len(base) >= cfg.max_span:
        confident = False
    if confident and cfg.gate_check == "agree":
        regions = passage_regions(transcript, cfg)
        if regions:
            idx = passage_index(cfg.text_fix)
            s, a, b, _ = regions[0]
            if (s, idx.ref[a][1], idx.ref[b][1]) != _rng(base):
                confident = False
    info["gate_open"] = not confident
    candidates = []
    if not (cfg.early_gate and confident):
        candidates = build_candidates(transcript, base, cfg)
        if cfg.passage and not confident:
            if regions is None:
                regions = passage_regions(transcript, cfg)
            candidates += passage_candidates(regions, cfg)
    info["n_candidates"] = len(candidates)
    if not candidates and not base:
        return _empty(info)
    ranked = ctc_rerank(lp, candidates, cfg) if not confident else []
    if ranked:
        best, source = ranked[0], "ctc"
        score = math.exp(-best["ctc_norm_loss"])
    elif base:
        best, source, score = base, "text", base_score
    else:
        return _empty(info)
    out = {"surah": best["surah"], "ayah": best["ayah"],
           "ayah_end": best.get("ayah_end") or best["ayah"], "score": score,
           "source": source, "passage": bool(best.get("passage")), **info}
    if ranked:
        out["best_loss"] = best["ctc_loss"]
        out["best_norm_loss"] = best["ctc_norm_loss"]
        out["best_len"] = best["ctc_len"]
        other = next((c for c in ranked[1:] if _rng(c) != _rng(best)), None)
        out["margin"] = (best["final_score"] - other["final_score"]) if other else 50.0
        out["margin_norm"] = (other["ctc_norm_loss"] - best["ctc_norm_loss"]) if other else 5.0
        out["n_ranked"] = len(ranked)
    if trace:
        out["_candidates"] = candidates
        out["_ranked"] = ranked
        out["_base"] = base
    return out
