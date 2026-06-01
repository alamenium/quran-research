# fastapi server for c2c-direct. recite a verse, get surah:ayah back.
#
# Production endpoints (always on - this is what ships to Cloud Run):
#   POST /identify  -> audio in, verse json out (with the per-ayah verses list)
#   GET  /          -> the web ui
#   GET  /health    -> is the model loaded yet
#
# Local-only endpoints (active only when run from the repo checkout, i.e. when
# yazin/ + .venv are present next to deploy/; they 404 in the container):
#   GET  /local/status        -> what local features are available + locked
#   POST /compare             -> run OURS + the yazin baseline concurrently
#   POST /local/batch         -> start a batch comparison (v1 / personal / pro)
#   GET  /local/batch/{id}    -> poll a batch job's progress + results
#
# The local features exist so the same front end you deploy can also be driven
# locally for comparison/eval. They never touch the production code path.
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

import ctc_direct
from shared.quran_db import QuranDB

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

# --------------------------------------------------------------------------
# Local-mode detection. In the container the layout is flat (/app/...) with no
# repo around it, so REPO/yazin/.venv won't exist and LOCAL stays False -> the
# extra endpoints are disabled and the UI hides the local panel.
# --------------------------------------------------------------------------
REPO = APP_DIR.parent.parent
VENV_PY = REPO / ".venv" / "bin" / "python"
YAZIN_RUN = REPO / "yazin" / "experiments" / "nvidia-fastconformer" / "run.py"
SERVE_WORKER = REPO / "compare" / "serve_worker.py"
RUN_COMPARISON = REPO / "compare" / "run_comparison.py"
RECITERS_DIR = REPO / "data" / "reciters"
V1_MANIFEST = REPO / "yazin" / "benchmark" / "test_corpus" / "manifest.json"
PERSONAL_CORPUS = REPO / "compare" / "corpus_personal_193"

LOCAL = YAZIN_RUN.exists() and VENV_PY.exists() and SERVE_WORKER.exists()

app = FastAPI(title="c2c-direct", description="Quran verse identifier (FastConformer CTC-direct)")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_db = None
# one model, on cpu. the live ui fires overlapping requests so lock around
# inference or they thrash. each call is quick anyway (~0.3-1s).
_infer_lock = threading.Lock()
_ours_size = None  # cached deployable size of our model


def db():
    global _db
    if _db is None:
        _db = QuranDB()
    return _db


def ours_model_size() -> int:
    global _ours_size
    if _ours_size is None:
        try:
            _ours_size = int(ctc_direct.model_size())
        except Exception:
            _ours_size = 0
    return _ours_size


@app.on_event("startup")
def _warm():
    # load the model now at startup, not on the first request
    try:
        ctc_direct._ensure_loaded()
        print("[startup] model loaded, ready")
    except Exception as e:  # noqa: BLE001
        print(f"[startup] model load failed: {e}")
    if LOCAL:
        print(f"[startup] LOCAL mode: compare + batch tests enabled (repo={REPO})")


@app.get("/health")
def health():
    loaded = ctc_direct._model is not None
    return {"status": "ok", "model_loaded": loaded, "local": LOCAL}


# --------------------------------------------------------------------------
# Turn a raw prediction into the shape the UI renders.
# --------------------------------------------------------------------------
def build_match(s, a, a_end, sc):
    # turn a (surah, ayah[, end]) span into something the ui can show:
    # each ayah's text + the surah names. None if the verses arent real.
    a_end = a_end or a
    rows = [db().get_verse(s, x) for x in range(a, a_end + 1)]
    rows = [v for v in rows if v]
    if not rows:
        return None
    f = rows[0]
    return {
        "surah": s, "ayah": a,
        "ayah_end": a_end if a_end != a else None,
        "surah_name": f.get("surah_name", ""),
        "surah_name_en": f.get("surah_name_en", ""),
        "score": round(float(sc), 3),
        "verses": [{"ayah": v["ayah"], "text_uthmani": v.get("text_uthmani", "")}
                   for v in rows],
    }


def shape_prediction(result: dict) -> dict:
    # our ctc_direct.predict() output -> {found, top match, candidates, transcript}
    surah = result.get("surah", 0)
    ayah = result.get("ayah", 0)
    if surah == 0:
        return {"found": False, "transcript": result.get("transcript", ""), "candidates": []}

    top = build_match(surah, ayah, result.get("ayah_end"), result.get("score", 0.0))
    if top is None:
        return {"found": False, "transcript": result.get("transcript", ""), "candidates": []}

    # the alternatives for ambiguous cases. predict() already puts the winner
    # first in candidates so skip it here, dont want it shown twice.
    top_key = (surah, ayah, top["ayah_end"] or ayah)
    candidates = []
    for c in result.get("candidates", []):
        key = (c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"])
        if key == top_key:
            continue
        m = build_match(c["surah"], c["ayah"], c.get("ayah_end"), c.get("score", 0.0))
        if m:
            candidates.append(m)

    return {
        "found": True,
        **top,
        "transcript": result.get("transcript", ""),
        "candidates": candidates,
    }


def shape_baseline(raw: dict) -> dict:
    # yazin baseline output -> same shape (no candidates, it only emits a top-1)
    surah = raw.get("surah", 0)
    ayah = raw.get("ayah", 0)
    if not surah:
        return {"found": False, "transcript": raw.get("transcript", ""),
                "candidates": [], "error": raw.get("error")}
    m = build_match(surah, ayah, raw.get("ayah_end"), raw.get("score", 0.0))
    if m is None:
        return {"found": False, "transcript": raw.get("transcript", ""), "candidates": []}
    return {"found": True, **m, "transcript": raw.get("transcript", ""), "candidates": []}


async def _read_to_tempfile(audio: UploadFile) -> str:
    suffix = Path(audio.filename or "rec.webm").suffix or ".webm"
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        return tmp.name


@app.post("/identify")
async def identify(audio: UploadFile = File(...)):
    tmp_path = await _read_to_tempfile(audio)
    try:
        with _infer_lock:
            result = ctc_direct.predict(tmp_path)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"inference error: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return JSONResponse(shape_prediction(result))


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


# ==========================================================================
# Local-only features below. All of these raise 404 when LOCAL is False.
# ==========================================================================

def _require_local():
    if not LOCAL:
        raise HTTPException(404, "local-only feature (run from the repo checkout)")


class BaselineWorker:
    """Persistent yazin-baseline subprocess. Loads NeMo once, answers identify
    requests over a pipe. Lives in its own process so its `shared` package never
    clashes with ours (which is imported in-process)."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()  # one pipe -> serialize requests
        self.model_size = None
        self.load_error = None

    def _spawn(self):
        self.proc = subprocess.Popen(
            [str(VENV_PY), str(SERVE_WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        cfg = {"project_root": str(REPO / "yazin"), "run_py": str(YAZIN_RUN)}
        self.proc.stdin.write(json.dumps(cfg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()  # blocks until model loaded (~30s)
        if not line:
            self.proc = None
            self.load_error = "baseline worker exited during load"
            return
        evt = json.loads(line)
        if evt.get("event") == "error":
            self.proc = None
            self.load_error = evt.get("msg", "baseline load error")
            return
        self.model_size = evt.get("model_size")
        self.load_error = None

    def _ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self._spawn()
        if self.proc is None:
            raise RuntimeError(self.load_error or "baseline unavailable")

    def identify(self, path: str) -> dict:
        with self.lock:
            self._ensure()
            self.proc.stdin.write(json.dumps({"id": "c", "path": path}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            self.proc = None
            raise RuntimeError("baseline worker died mid-request")
        return json.loads(line)

    @property
    def loaded(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


_baseline = BaselineWorker() if LOCAL else None


def reciters_status() -> dict:
    # the 20 professional reciters are a big (~25GB) download. report whether
    # they're present so the UI can lock the "professional" test if not.
    if not RECITERS_DIR.is_dir():
        return {"available": False, "count": 0}
    have = [d for d in RECITERS_DIR.iterdir()
            if d.is_dir() and next(d.glob("*.mp3"), None) is not None]
    return {"available": len(have) > 0, "count": len(have)}


@app.get("/local/status")
def local_status():
    if not LOCAL:
        return {"local": False}
    return {
        "local": True,
        "baseline": {
            "available": True,
            "loaded": _baseline.loaded,
            "load_error": _baseline.load_error,
            "model_size": _baseline.model_size,
        },
        "ours_model_size": ours_model_size() if ctc_direct._model is not None else None,
        "reciters": reciters_status(),
        "corpora": {
            "v1": V1_MANIFEST.exists(),
            "personal193": (PERSONAL_CORPUS / "manifest.json").exists(),
        },
    }


def _emissions(d: dict) -> list:
    if not d.get("found"):
        return []
    end = d.get("ayah_end") or d["ayah"]
    return [(d["surah"], x) for x in range(d["ayah"], end + 1)]


@app.post("/compare")
async def compare(audio: UploadFile = File(...)):
    _require_local()
    tmp_path = await _read_to_tempfile(audio)
    loop = asyncio.get_running_loop()

    def run_ours():
        with _infer_lock:
            return ctc_direct.predict(tmp_path)

    def run_yazin():
        return _baseline.identify(tmp_path)

    try:
        ours_raw, yazin_res = await asyncio.gather(
            loop.run_in_executor(None, run_ours),
            loop.run_in_executor(None, run_yazin),
            return_exceptions=True,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if isinstance(ours_raw, Exception):
        raise HTTPException(500, f"ours inference error: {ours_raw}")
    ours = shape_prediction(ours_raw)

    if isinstance(yazin_res, Exception):
        yazin = {"found": False, "transcript": "", "candidates": [],
                 "error": str(yazin_res)[:200]}
    else:
        yazin = shape_baseline(yazin_res)

    oe, ye = _emissions(ours), _emissions(yazin)
    agreement = {
        "match": bool(oe) and oe == ye,
        "overlap": len(set(oe) & set(ye)),
        "ours_n": len(oe),
        "yazin_n": len(ye),
    }
    return {
        "ours": ours,
        "yazin": yazin,
        "agreement": agreement,
        "model_size": {"ours": ours_model_size(), "yazin": _baseline.model_size},
    }


# --------------------------------------------------------------------------
# Batch comparison jobs. Each wraps compare/run_comparison.py --json in a
# subprocess and streams its events into an in-memory job record the UI polls.
# --------------------------------------------------------------------------
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _handle_event(job: dict, evt: dict):
    kind = evt.get("event")
    if kind == "test_start":
        job["desc"] = evt.get("desc", "")
        job["total"] = evt.get("n", 0)
        job["impls"] = evt.get("impls", [])
    elif kind == "impl_start":
        job["current_impl"] = evt.get("impl")
    elif kind == "progress":
        job["progress"][evt["impl"]] = {"done": evt["done"], "total": evt["total"]}
    elif kind == "impl_done":
        p = job["progress"].setdefault(evt["impl"], {})
        p["done"] = p.get("total", job.get("total", 0))
        p["time_s"] = evt.get("time_s")
    elif kind == "test_done":
        job["result"] = evt
    elif kind == "all_done":
        job["state"] = "done"
    elif kind == "error":
        job["state"] = "error"
        job["error"] = evt.get("msg", "error")


def _run_batch(job_id: str, test_token: str, seed: int):
    job = _jobs[job_id]
    cmd = [str(VENV_PY), str(RUN_COMPARISON),
           "--tests", test_token, "--seed", str(seed), "--json"]
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, cwd=str(REPO),
        )
    except Exception as e:  # noqa: BLE001
        job["state"] = "error"
        job["error"] = f"failed to start runner: {e}"
        return
    job["state"] = "running"
    for line in proc.stdout:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        _handle_event(job, evt)
    rc = proc.wait()
    if job["state"] not in ("done", "error"):
        if rc == 0:
            job["state"] = "done"
        else:
            job["state"] = "error"
            job["error"] = job.get("error") or f"runner exited rc={rc}"


# UI test name -> run_comparison token (+ whether it needs the reciter download)
def _resolve_test(spec: dict) -> tuple[str, str]:
    name = spec.get("test")
    if name == "v1":
        if not V1_MANIFEST.exists():
            raise HTTPException(400, "v1 corpus not found")
        return "v1", "v1 corpus (53 clips, personal + professional)"
    if name == "personal193":
        if not (PERSONAL_CORPUS / "manifest.json").exists():
            raise HTTPException(400, "personal-193 corpus not built")
        return "personal193", "193 personal (RetaSy crowdsourced) clips"
    if name == "pro":
        if not reciters_status()["available"]:
            raise HTTPException(423, "professional reciters not downloaded")
        n = int(spec.get("n", 50))
        n = max(1, min(n, 2000))
        return str(n), f"{n} random clips from the professional reciters"
    raise HTTPException(400, f"unknown test: {name}")


@app.post("/local/batch")
def start_batch(spec: dict):
    _require_local()
    token, desc = _resolve_test(spec)
    with _jobs_lock:
        # one heavy run at a time - each loads both models, RAM adds up fast
        if any(j["state"] == "running" for j in _jobs.values()):
            raise HTTPException(409, "a batch run is already in progress")
        job_id = uuid.uuid4().hex[:12]
        _jobs[job_id] = {
            "id": job_id, "state": "starting", "test": spec.get("test"),
            "desc": desc, "token": token, "progress": {}, "result": None,
            "error": None, "started": time.time(),
        }
    threading.Thread(target=_run_batch, args=(job_id, token, int(spec.get("seed", 0))),
                     daemon=True).start()
    return {"job_id": job_id, "desc": desc}


@app.get("/local/batch/{job_id}")
def batch_status(job_id: str):
    _require_local()
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "no such job")
    return {
        "id": job["id"], "state": job["state"], "test": job["test"],
        "desc": job["desc"], "progress": job["progress"],
        "result": job["result"], "error": job["error"],
        "elapsed": round(time.time() - job["started"], 1),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    host = os.getenv("HOST", "0.0.0.0")
    if LOCAL:
        print(f"\n  c2c-direct local server -> http://localhost:{port}\n"
              f"  (compare + batch tests enabled)\n")
    uvicorn.run(app, host=host, port=port)
