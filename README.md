# TrueVerse - Quran verse identifier

you recite a verse, it tells you which one (surah:ayah, like 2:255). runs on cpu, under a second.

local app: http://localhost:8080 (tap mic, recite, done)

three versions, each named after the trick it adds:

| version | what it does | where |
|---|---|---|
| **v1-textmatch** | transcript -> fuzzy text match. Yazin's system (https://github.com/yazinsai/tilawa) | `v1-textmatch/` (git-ignored, not ours) |
| **v2-c2c** | v1 + ctc rescoring of candidate verses when the text match is shaky | `experiments/v2-c2c/`, the deployed app |
| **v3-passage** | v2 + scoring in the model's own spelling, word-level passages, answer verifier | `experiments/v3-passage/`, `research/` |

our code never imports `v1-textmatch/`, we just keep it to reproduce v1 and compare.

## numbers

v2-c2c on the earlier test sets (Sets A, B, C are the upstream test sets):

| test set | samples | recall | precision | accuracy | seqacc |
|---|---|---|---|---|---|
| Set A | 53 | **99.2%** | 100% | 98.1% | 98.1% |
| Set B (blind) | 43 | 95.3% | 95.3% | - | 95.3% |
| Set C | 256 | **97.2%** | 97.3% | - | 96.5% |
| Ahmad Neana (unseen reciter) | 231 | 93.9% | 93.9% | 93.9% | 93.9% |
| mixed (50 personal + 50 pro) | 100 | 98.0% | 97.5% | 97.0% | 97.0% |
| personal only (RetaSy) | 193 | 96.4% | 96.1% | 95.9% | 95.9% |

v1-textmatch got ~95% recall on Set A, v2-c2c ~99%.

v3-passage (final report, `reports/final_report/`), exact verse range, on 15 reciters never used for tuning:

| test | v2-c2c | v3-passage |
|---|---|---|
| 570 clips: whole verses, verse boundaries, 7-12 verse passages | 61.2% | **98.1%** |
| 375 harder clips: fragments, first few seconds, noise, tempo | 70.7% | **86.4%** |
| 776 real recordings (Sets A-C, Neana, personal) | 95.6% | 96.0% |

int8 onnx version of v3: 127mb model, no pytorch, 1.6s to first answer. everything to rerun it is in `research/README.md`.

## whats where

```
.
├── experiments/
│   ├── v2-c2c/              the deployed method
│   ├── v3-passage/          the final report's method
│   └── embedding-retrieval/    the other idea we tried, didnt win (66.7%)
├── shared/                  audio.py, normalizer.py, quran_db.py
├── benchmark/               scorer + runner + the Neana test set (231 verses)
├── compare/                 v2-c2c vs v1-textmatch, head to head
├── research/                final report experiments (v3-passage)
├── tools/                   download_reciters.py (the 20 reciter dataset)
├── deploy/                  the local web app (see deploy/README.md)
├── data/                    quran.json, vocab.json, reciters/ (git-ignored, 25gb)
├── reports/                 the pdfs
└── v1-textmatch/            upstream repo (git-ignored, not ours)
```

readmes: this one, `deploy/README.md` for the local web service, `research/README.md` for the final report.

## setup

python 3.11 venv at the root (`.venv`). nemo doesnt work on 3.13 so dont bother trying. always use `./.venv/bin/python`.

```bash
# venv already exists. if you need to rebuild it:
/opt/homebrew/bin/python3.11 -m venv .venv
./.venv/bin/python -m pip install "numpy<2" faiss-cpu onnxruntime librosa \
    soundfile Levenshtein rapidfuzz datasets "nemo_toolkit[asr]"
```

the fastconformer model (~0.5gb) downloads from huggingface the first time, then its cached.

mac stuff the code already deals with: import faiss AFTER torch or it segfaults, we set KMP_DUPLICATE_LIB_OK=TRUE, and everything runs on cpu because mps is somehow 3.7x slower for single clips.

## 1. run the benchmark

```bash
# the winning method on the Neana set
./.venv/bin/python -m benchmark.runner --experiment v2-c2c --corpus test_corpus_neana

# the other one
./.venv/bin/python -m benchmark.runner --experiment embedding-retrieval --corpus test_corpus_neana
```

output goes to `benchmark/results/<timestamp>_<experiment>_<corpus>.json`. only `test_corpus_neana` is in our repo. Sets A, B and C are upstream's, they live in `v1-textmatch/benchmark/` (git-ignored).

## 2. compare v2-c2c vs v1-textmatch

`compare/` runs v2-c2c vs v1-textmatch on the exact same samples, prints recall/precision/accuracy/seqacc + a head to head. each side runs in its own subprocess otherwise the two `shared` packages clash.

```bash
# Set A + a 100 sample mix of personal and pro reciters
./.venv/bin/python compare/run_comparison.py --tests set_a mixed100
```

`--tests` takes:

| token | what |
|---|---|
| `set_a` | Set A, 53 samples (mixed, has multi-verse spans) |
| `mixed<N>` | N samples, half personal half pro |
| `personal<N>` | N personal (RetaSy crowdsourced) clips |
| `pro<N>` | N pro reciter clips |
| `<int>` | N random pro clips, not cached |

the cached ones need building first (they go in `compare/corpus_*`):

```bash
# build then run. example: 200 mixed = 100 personal + 100 pro
./.venv/bin/python compare/build_mixed_corpus.py --n 200
./.venv/bin/python compare/run_comparison.py --tests mixed200

# personal only. RetaSy only has ~193 usable Hafs clips so dont ask for more
./.venv/bin/python compare/build_mixed_corpus.py --personal 193
./.venv/bin/python compare/run_comparison.py --tests personal193
```

`build_mixed_corpus.py` flags: `--n` (total, split 50/50), `--personal`, `--professional`, `--seed`. results land in `compare/results_<test>_seed<seed>.json`.

note: on single-verse sets recall = precision = accuracy = seqacc, they're the same number. the four only split apart on multi-verse sets like Set A.

## 3. the 20 reciter dataset (~25gb, optional)

only needed for `pro`/`mixed` compares and for embedding-retrieval indexing.

```bash
./.venv/bin/python tools/download_reciters.py
```

grabs the full quran for 20 different Hafs reciters off EveryAyah into `data/reciters/<reciter>/` (git-ignored). it resumes if it dies, watches disk space, and wont hang.

## 4. the web app

it records you in the browser and identifies live - every ~1.6s it reruns v2-c2c on everything you've said so far, so the match shows up and then grows as you keep going (36:1 then 36:1-2 then 36:1-5). every update has the full audio so accuracy doesnt drop. naive chunk-by-chunk streaming would tank it, we dont do that. one final pass when you stop.

run it locally:

```bash
cd deploy/app
PORT=8080 ../../.venv/bin/python server.py
# go to http://localhost:8080
```

endpoints: `GET /` (the ui), `POST /identify` (audio in, verse json out), `GET /health`. `deploy/app/model/model.nemo` is already present locally, so no network connection is required for normal identification.

## how v2-c2c works

```
audio -> fastconformer ctc log-probs -> greedy transcript
      -> pull candidate verses/spans by text
      -> rescore each candidate with forced ctc on the audio
      -> spit out the best surah:ayah (or a range)
```

if the greedy transcript is a confident text match we just trust it. if its not, we take a shortlist of candidate verses and rescore them by how well the audio's ctc log-probs back each one's exact text (`torch.nn.functional.ctc_loss`). thats what fixes the hard cases - multi-verse spans, messy decodes - without breaking the easy ones. no cheating: candidates come from the decoded audio only, never the manifest/filename/answer.

`embedding-retrieval` (the loser) skips text entirely, does faiss nearest-verse on a mean-pooled ctc vector. zero training it got 66.7% which is way better than the upstream embedding tries (0%), so the signal is real, but one pooled vector cant split multi-verse clips so it never beat v1-textmatch. kept it for the writeup and maybe future streaming work.

## experiment interface

every experiment in `experiments/` exports:

```python
def predict(audio_path: str) -> dict:
    # {"surah": int, "ayah": int, "ayah_end": int|None,
    #  "score": float, "transcript": str, "candidates": [...]}
    # no match -> surah=0, ayah=0, score=0.0

def model_size() -> int:   # size in bytes
```

## how v3-passage differs

- scores candidates against the text in the model's own spelling (standard arabic, with or without vowel marks), not the uthmani spelling. the old score was mostly measuring spelling.
- candidates can start and end at any word, so mid-verse starts and passages longer than 6 verses work.
- the quick text match is only trusted when a word-level aligner lands on the same verses.
- a trained verifier says when to hold back an answer ("keep reciting").
