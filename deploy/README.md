# deploy/ - the cloud run web service

live: https://c2c-direct-950188810770.me-central1.run.app

fastapi app. records you in the browser, sends the audio to the server, runs c2c-direct, sends back the surah:ayah + arabic text.

## heads up: this folder has COPIES

to keep the docker image self-contained, `deploy/app/` has its own copies of code that also lives at the repo root. so editing the root does NOT change the deployed service until you re-copy and rebuild.

| in `deploy/app/` | copy of | whats different |
|---|---|---|
| `ctc_direct.py` | `experiments/c2c-direct/run.py` | just the 3 path constants, pointed at the flat container layout |
| `shared/` | root `shared/` | same |
| `data/quran.json`, `data/vocab.json` | root `data/` | same |
| `model/model.nemo` | hf cache (`~/.cache/huggingface/.../*.nemo`, ~438mb) | git-ignored, re-copy before each build |
| `static/` | the web ui, only here | not at the root |

## re-sync + redeploy

```bash
cd deploy

# 1. refresh the copied code if the experiment or shared changed
cp ../experiments/c2c-direct/run.py app/ctc_direct.py   # then re-fix the 3 path lines
cp ../shared/*.py app/shared/
cp ../data/quran.json ../data/vocab.json app/data/

# 2. model is git-ignored, copy it in before building
cp ~/.cache/huggingface/hub/models--nvidia--stt_ar_fastconformer_*/snapshots/*/*.nemo app/model/model.nemo

# 3. build + deploy (me-central1)
gcloud builds submit --tag me-central1-docker.pkg.dev/c2c-direct-project/c2c-direct/app:vN .
gcloud run deploy c2c-direct \
    --image me-central1-docker.pkg.dev/c2c-direct-project/c2c-direct/app:vN \
    --region me-central1 --memory 4Gi --cpu 2 --allow-unauthenticated --port 8080
```

## layout

```
deploy/
├── Dockerfile          # python:3.11-slim + ffmpeg, installs reqs, copies app/
├── README.md           # this
└── app/
    ├── server.py       # fastapi: GET / (ui), POST /identify, GET /health
    ├── ctc_direct.py   # the method (copy of the experiment, paths adapted)
    ├── shared/         # audio, normalizer, quran_db
    ├── data/           # quran.json, vocab.json
    ├── model/          # model.nemo (git-ignored, ~438mb, baked into the image)
    └── static/         # the web ui: index.html, style.css, app.js
```
