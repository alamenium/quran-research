# deploy/ — Cloud Run service for c2c-direct

The live Quran verse identifier: **https://c2c-direct-950188810770.me-central1.run.app**

A FastAPI app that records audio in the browser (recovered Tarteel UI), sends it to
the server, runs the **c2c-direct** method, and returns the surah:ayah with the
Arabic text.

## ⚠️ This folder contains COPIES (intentional, but read this)

To keep the Docker image self-contained, `deploy/app/` carries its own copies of
code that also lives at the repo root. **Editing the root does NOT update the
deployed service** until you re-copy and rebuild:

| In `deploy/app/` | Copied from | Difference |
|---|---|---|
| `ctc_direct.py` | `experiments/c2c-direct/run.py` | only the 3 path constants (PROJECT_ROOT, model dir, vocab) point at the flat container layout |
| `shared/` | repo-root `shared/` | identical |
| `data/quran.json`, `data/vocab.json` | repo-root `data/` | identical |
| `model/model.nemo` | HF cache (`~/.cache/huggingface/.../*.nemo`, ~438 MB) | git-ignored; re-copy before each build |
| `static/` | the deploy-only web UI (recovered Tarteel design) | not in the repo root |

## Re-sync + redeploy

```bash
cd deploy

# 1. refresh the copied code if the experiment/shared changed
cp ../experiments/c2c-direct/run.py app/ctc_direct.py   # then re-fix the 3 path lines
cp ../shared/*.py app/shared/
cp ../data/quran.json ../data/vocab.json app/data/

# 2. the model is git-ignored — copy it in before building
cp ~/.cache/huggingface/hub/models--nvidia--stt_ar_fastconformer_*/snapshots/*/*.nemo app/model/model.nemo

# 3. build + deploy (me-central1)
gcloud builds submit --tag me-central1-docker.pkg.dev/c2c-direct-project/c2c-direct/app:vN .
gcloud run deploy c2c-direct \
    --image me-central1-docker.pkg.dev/c2c-direct-project/c2c-direct/app:vN \
    --region me-central1 --memory 4Gi --cpu 2 --allow-unauthenticated --port 8080
```

## Layout

```
deploy/
├── Dockerfile          # python:3.11-slim + ffmpeg, installs requirements, copies app/
├── README.md           # this file
└── app/
    ├── server.py       # FastAPI: GET / (UI), POST /identify, GET /health
    ├── ctc_direct.py   # the c2c-direct method (copy of the experiment, paths adapted)
    ├── shared/         # audio, normalizer, quran_db
    ├── data/           # quran.json, vocab.json
    ├── model/          # model.nemo (git-ignored, ~438 MB — baked into the image)
    └── static/         # the web UI: index.html, style.css, app.js
```
