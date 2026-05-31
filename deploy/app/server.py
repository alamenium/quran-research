# fastapi server for c2c-direct. recite a verse, get surah:ayah back.
#   POST /identify  -> audio in, verse json out (with the per-ayah verses list)
#   GET  /          -> the web ui
#   GET  /health    -> is the model loaded yet
import os
import tempfile
import threading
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
app = FastAPI(title="c2c-direct", description="Quran verse identifier (FastConformer CTC-direct)")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_db = None
# one model, on cpu. the live ui fires overlapping requests so lock around
# inference or they thrash. each call is quick anyway (~0.3-1s).
_infer_lock = threading.Lock()


def db():
    global _db
    if _db is None:
        _db = QuranDB()
    return _db


@app.on_event("startup")
def _warm():
    # load the model now at startup, not on the first request
    try:
        ctc_direct._ensure_loaded()
        print("[startup] model loaded, ready")
    except Exception as e:  # noqa: BLE001
        print(f"[startup] model load failed: {e}")


@app.get("/health")
def health():
    loaded = ctc_direct._model is not None
    return {"status": "ok", "model_loaded": loaded}


@app.post("/identify")
async def identify(audio: UploadFile = File(...)):
    suffix = Path(audio.filename or "rec.webm").suffix or ".webm"
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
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

    surah = result.get("surah", 0)
    ayah = result.get("ayah", 0)
    if surah == 0:
        return JSONResponse({"found": False, "transcript": result.get("transcript", "")})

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

    top = build_match(surah, ayah, result.get("ayah_end"), result.get("score", 0.0))
    if top is None:
        return JSONResponse({"found": False, "transcript": result.get("transcript", "")})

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


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
