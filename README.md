# c2c-direct - Quran verse identifier

you recite a verse, it tells you which one (surah:ayah, like 2:255). runs on cpu, under a second.

live demo: https://c2c-direct-950188810770.me-central1.run.app (tap mic, recite, done)

c2c-direct is our thing. same name everywhere - the experiment, the benchmark, the google cloud project, the service. it beats the nvidia-fastconformer baseline and stays under 250mb / 1s on cpu.

heads up: the `yazin/` folder is NOT ours. its the upstream offline-tarteel repo (https://github.com/yazinsai/offline-tarteel), we just keep it around to reproduce its baseline and compare. our code never imports it. its git-ignored.

## numbers

| test set | samples | recall | precision | accuracy | seqacc |
|---|---|---|---|---|---|
| v1 | 53 | **99.2%** | 100% | 98.1% | 98.1% |
| v2 (blind) | 43 | 95.3% | 95.3% | - | 95.3% |
| v3 | 256 | **97.2%** | 97.3% | - | 96.5% |
| Ahmad Neana (unseen reciter) | 231 | 93.9% | 93.9% | 93.9% | 93.9% |
| mixed (50 personal + 50 pro) | 100 | 98.0% | 97.5% | 97.0% | 97.0% |
| personal only (RetaSy) | 193 | 96.4% | 96.1% | 95.9% | 95.9% |

baseline we had to beat (nvidia-fastconformer): ~95% recall, 0.7s, 115mb. we beat it on everything - ~99% on v1, ~121mb, ~0.3s. full writeup is in `reports/Quran_Verse_Identifier_Report.pdf`.

## whats where

```
.
├── experiments/
│   ├── c2c-direct/          the actual method (this is what's deployed)
│   └── embedding-retrieval/    the other idea we tried, didnt win (66.7%)
├── shared/                  audio.py, normalizer.py, quran_db.py
├── benchmark/               scorer + runner + the Neana test set (231 verses)
├── compare/                 us vs the baseline, head to head
├── tools/                   download_reciters.py (the 20 reciter dataset)
├── deploy/                  the web app on cloud run (see deploy/README.md)
├── data/                    quran.json, vocab.json, reciters/ (git-ignored, 25gb)
├── reports/                 the pdf
└── yazin/                   upstream repo (git-ignored, not ours)
```

two readmes only: this one, and `deploy/README.md` for the web service.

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
./.venv/bin/python -m benchmark.runner --experiment c2c-direct --corpus test_corpus_neana

# the other one
./.venv/bin/python -m benchmark.runner --experiment embedding-retrieval --corpus test_corpus_neana
```

output goes to `benchmark/results/<timestamp>_<experiment>_<corpus>.json`. only `test_corpus_neana` is in our repo. the v1/v2/v3 sets are upstream's, they live in `yazin/benchmark/` (git-ignored).

## 2. compare vs the baseline

`compare/` runs us vs nvidia-fastconformer on the exact same samples, prints recall/precision/accuracy/seqacc + a head to head. each side runs in its own subprocess otherwise the two `shared` packages clash.

```bash
# v1 + a 100 sample mix of personal and pro reciters
./.venv/bin/python compare/run_comparison.py --tests v1 mixed100
```

`--tests` takes:

| token | what |
|---|---|
| `v1` | the upstream 53 sample set (mixed, has multi-verse spans) |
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

note: on single-verse sets recall = precision = accuracy = seqacc, they're the same number. the four only split apart on multi-verse sets like v1.

## 3. the 20 reciter dataset (~25gb, optional)

only needed for `pro`/`mixed` compares and for embedding-retrieval indexing.

```bash
./.venv/bin/python tools/download_reciters.py
```

grabs the full quran for 20 different Hafs reciters off EveryAyah into `data/reciters/<reciter>/` (git-ignored). it resumes if it dies, watches disk space, and wont hang.

## 4. the web app

it records you in the browser and identifies live - every ~1.6s it reruns c2c-direct on everything you've said so far, so the match shows up and then grows as you keep going (36:1 then 36:1-2 then 36:1-5). every update has the full audio so accuracy doesnt drop. naive chunk-by-chunk streaming would tank it, we dont do that. one final pass when you stop.

run it locally:

```bash
cd deploy/app
# server needs the model baked in, copy it from the hf cache once:
cp ~/.cache/huggingface/hub/models--nvidia--stt_ar_fastconformer_*/snapshots/*/*.nemo model/model.nemo
PORT=8099 ../../.venv/bin/python server.py
# go to http://localhost:8099
```

endpoints: `GET /` (the ui), `POST /identify` (audio in, verse json out), `GET /health`. for rebuilding + redeploying to cloud run see `deploy/README.md`.

## how c2c-direct actually works

```
audio -> fastconformer ctc log-probs -> greedy transcript
      -> pull candidate verses/spans by text
      -> rescore each candidate with forced ctc on the audio
      -> spit out the best surah:ayah (or a range)
```

if the greedy transcript is a confident text match we just trust it. if its not, we take a shortlist of candidate verses and rescore them by how well the audio's ctc log-probs back each one's exact text (`torch.nn.functional.ctc_loss`). thats what fixes the hard cases - multi-verse spans, messy decodes - without breaking the easy ones. no cheating: candidates come from the decoded audio only, never the manifest/filename/answer.

`embedding-retrieval` (the loser) skips text entirely, does faiss nearest-verse on a mean-pooled ctc vector. zero training it got 66.7% which is way better than the upstream embedding tries (0%), so the signal is real, but one pooled vector cant split multi-verse clips so it never beat the baseline. kept it for the writeup and maybe future streaming work.

## experiment interface

every experiment in `experiments/` exports:

```python
def predict(audio_path: str) -> dict:
    # {"surah": int, "ayah": int, "ayah_end": int|None,
    #  "score": float, "transcript": str, "candidates": [...]}
    # no match -> surah=0, ayah=0, score=0.0

def model_size() -> int:   # size in bytes
```
