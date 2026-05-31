# c2c-direct — Quran Verse Identifier

Our project. Speak a verse of the Quran → get the **surah and ayah** back
(e.g. `2:255`). Recognition runs on a CPU in under a second.

🌐 **Live web app:** https://c2c-direct-950188810770.me-central1.run.app
— tap the mic, recite a verse, see the match.

**c2c-direct** is our method and the name we use everywhere (the experiment, the
benchmark entry, the GCP project, and the Cloud Run service). It beats the upstream
`nvidia-fastconformer` baseline while staying under 250 MB and under 1 s on CPU.

> The `yazin/` folder is **not ours** — it's the upstream
> [offline-tarteel](https://github.com/yazinsai/offline-tarteel) project, kept
> locally (git-ignored) only so we can reproduce its baseline and compare against
> it. Our code never imports it.

---

## Results

| Test set | Samples | Recall | Precision | Accuracy | SeqAcc |
|---|---|---|---|---|---|
| v1 | 53 | **99.2 %** | 100 % | 98.1 % | 98.1 % |
| v2 (blind) | 43 | 95.3 % | 95.3 % | — | 95.3 % |
| v3 | 256 | **97.2 %** | 97.3 % | — | 96.5 % |
| Ahmad Neana (unseen reciter) | 231 | 93.9 % | 93.9 % | 93.9 % | 93.9 % |
| Mixed (50 personal + 50 pro) | 100 | 98.0 % | 97.5 % | 97.0 % | 97.0 % |
| Personal only (RetaSy) | 193 | 96.4 % | 96.1 % | 95.9 % | 95.9 % |

Baseline to beat (`nvidia-fastconformer`): ~95 % recall, 0.7 s, 115 MB. ✅ beaten on
every axis (~99 % v1, ~121 MB, ~0.3 s). Full write-up in
[`reports/Quran_Verse_Identifier_Report.pdf`](reports/Quran_Verse_Identifier_Report.pdf).

---

## Repo layout

```
.
├── experiments/
│   ├── c2c-direct/          ← THE METHOD (deployed). run.py
│   └── embedding-retrieval/    a research alternative that did NOT win (66.7%)
├── shared/                  framework: audio.py, normalizer.py, quran_db.py
├── benchmark/               scorer + runner + test_corpus_neana (231 verses)
├── compare/                 head-to-head: c2c-direct vs the baseline
├── tools/                   download_reciters.py (the 20-reciter dataset)
├── deploy/                  the Cloud Run web app  (see deploy/README.md)
├── data/                    quran.json, vocab.json, reciters/ (git-ignored, 25 GB)
├── reports/                 PDF write-up
└── yazin/                   upstream reference (git-ignored, never imported)
```

There are exactly **two** READMEs: this one (the whole project) and
[`deploy/README.md`](deploy/README.md) (just the web service / how to redeploy).

---

## Setup

Python **3.11** virtualenv at the repo root, `.venv` (NeMo does not support 3.13).
Always run with `./.venv/bin/python`.

```bash
# the venv already exists; to recreate from scratch:
/opt/homebrew/bin/python3.11 -m venv .venv
./.venv/bin/python -m pip install "numpy<2" faiss-cpu onnxruntime librosa \
    soundfile Levenshtein rapidfuzz datasets "nemo_toolkit[asr]"
```

The FastConformer model (~0.5 GB) downloads from Hugging Face on first run and is
cached by NeMo.

> **macOS gotchas the code already handles:** faiss must be imported *after*
> torch (or it segfaults), `KMP_DUPLICATE_LIB_OK=TRUE` is set, and inference runs
> on **CPU** (MPS is ~3.7× slower here for single clips).

---

## 1. Run the benchmark

Score an experiment on a corpus. Metrics: recall / precision / sequence accuracy.

```bash
# the winning method on the shipped unseen-reciter corpus (231 verses)
./.venv/bin/python -m benchmark.runner --experiment c2c-direct --corpus test_corpus_neana

# the research alternative
./.venv/bin/python -m benchmark.runner --experiment embedding-retrieval --corpus test_corpus_neana
```

Results are written to `benchmark/results/<timestamp>_<experiment>_<corpus>.json`.
Only `test_corpus_neana` ships here; the **v1 / v2 / v3** corpora belong to the
upstream project and live under `yazin/benchmark/` (git-ignored).

## 2. Compare against the baseline

`compare/` runs **c2c-direct** vs the upstream **nvidia-fastconformer** on identical
samples and reports **Recall / Precision / Accuracy / SeqAcc** plus a head-to-head.
Each side runs in its own subprocess (their `shared` packages would otherwise clash).

```bash
# v1 corpus + a 100-sample mix of personal (crowdsourced) and professional reciters
./.venv/bin/python compare/run_comparison.py --tests v1 mixed100
```

`--tests` accepts:

| Token | Meaning |
|---|---|
| `v1` | the upstream 53-sample v1 corpus (mixed, includes multi-verse spans) |
| `mixed<N>` | cached corpus of N samples, 50 % personal + 50 % professional |
| `personal<N>` | cached corpus of N personal (RetaSy crowdsourced) recitations |
| `pro<N>` | cached corpus of N professional reciter clips |
| `<int>` | N random professional clips (no caching) |

Cached corpora must be **built once** first (they live under `compare/corpus_*`):

```bash
# build then test (example: 200 mixed = 100 personal + 100 professional)
./.venv/bin/python compare/build_mixed_corpus.py --n 200
./.venv/bin/python compare/run_comparison.py --tests mixed200

# personal-only (RetaSy caps at ~193 usable Hafs clips)
./.venv/bin/python compare/build_mixed_corpus.py --personal 193
./.venv/bin/python compare/run_comparison.py --tests personal193
```

`build_mixed_corpus.py` flags: `--n` (total, split 50/50), `--personal`,
`--professional`, `--seed`. Results save to `compare/results_<test>_seed<seed>.json`.

> Single-verse corpora make Recall = Precision = Accuracy = SeqAcc by construction;
> the four metrics only diverge on multi-verse corpora like `v1`.

## 3. The 20-reciter dataset (optional, ~25 GB)

Only needed for `pro`/`mixed` comparisons and for embedding-retrieval indexing.

```bash
./.venv/bin/python tools/download_reciters.py
```

Pulls full-Quran recitations for 20 distinct Hafs reciters from EveryAyah into the
git-ignored `data/reciters/<reciter>/`. Resumable, disk-guarded, can't hang.

## 4. The web app (local + deploy)

The live app records audio in the browser and sends it to a FastAPI server that runs
c2c-direct. To run it locally:

```bash
cd deploy/app
# the server needs the model baked in; copy it from the HF cache once:
cp ~/.cache/huggingface/hub/models--nvidia--stt_ar_fastconformer_*/snapshots/*/*.nemo model/model.nemo
PORT=8099 ../../.venv/bin/python server.py
# open http://localhost:8099
```

Endpoints: `GET /` (web UI), `POST /identify` (multipart audio → verse JSON),
`GET /health`. To rebuild and redeploy to Cloud Run, see
**[`deploy/README.md`](deploy/README.md)**.

---

## How c2c-direct works

```
audio → FastConformer CTC log-probs → greedy transcript
      → build Quran candidate verses/spans (text retrieval)
      → re-rank candidates by forced CTC score of the audio against each text
      → emit best surah:ayah (or ayah range)
```

When the greedy transcript is a confident text match it's trusted directly; when it
isn't, a shortlist of candidate verses is re-scored by how well the audio's CTC
log-probabilities support each candidate's exact text
(`torch.nn.functional.ctc_loss`). This repairs the hard cases — multi-verse spans
and noisy decodes — without regressing the easy ones. No leakage: candidates come
only from the decoded audio, never the manifest, filename, or ground truth.

`embedding-retrieval` (the alternative) skips text decoding and does FAISS nearest-
verse search on a mean-pooled CTC vector. Zero-training it hits 66.7 % recall — far
above the upstream's prior embedding attempts (0 %) — but a single pooled vector
can't split multi-verse clips, so it doesn't beat the baseline. Kept for the
write-up and future streaming/contrastive work.

## Experiment interface

Every experiment under `experiments/` exports:

```python
def predict(audio_path: str) -> dict:
    # {"surah": int, "ayah": int, "ayah_end": int|None,
    #  "score": float, "transcript": str, "candidates": [...]}
    # no match -> surah=0, ayah=0, score=0.0

def model_size() -> int:   # deployable size in bytes
```
