"""FastAPI service for c2c-direct: speak a Quran verse -> get surah:ayah back.

POST /identify  (multipart audio file)  -> {surah, ayah, ayah_end, surah_name,
                                            surah_name_en, text, score, transcript}
GET  /          -> mic-record web UI
GET  /health    -> readiness probe
"""
import os
import tempfile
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


def db():
    global _db
    if _db is None:
        _db = QuranDB()
    return _db


@app.on_event("startup")
def _warm():
    # Trigger the heavy NeMo model load at startup, not on first request.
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

    def enrich(s, a, a_end):
        """Build a display record (surah names + concatenated text) for a span."""
        a_end = a_end or a
        vs = [db().get_verse(s, x) for x in range(a, a_end + 1)]
        vs = [v for v in vs if v]
        f = vs[0] if vs else {}
        return {
            "surah": s, "ayah": a,
            "ayah_end": a_end if a_end != a else None,
            "surah_name": f.get("surah_name", ""),
            "surah_name_en": f.get("surah_name_en", ""),
            "text": " ".join(v.get("text_uthmani", "") for v in vs),
        }

    top = enrich(surah, ayah, result.get("ayah_end"))

    # Pass through the ranked alternatives (de-duped, skip the top one).
    candidates = []
    seen = {(surah, ayah, top["ayah_end"] or ayah)}
    for c in result.get("candidates", []):
        key = (c["surah"], c["ayah"], c.get("ayah_end") or c["ayah"])
        if key in seen:
            continue
        seen.add(key)
        rec = enrich(c["surah"], c["ayah"], c.get("ayah_end"))
        rec["score"] = round(float(c.get("score", 0.0)), 3)
        candidates.append(rec)

    return {
        "found": True,
        **top,
        "score": round(float(result.get("score", 0.0)), 3),
        "transcript": result.get("transcript", ""),
        "candidates": candidates,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
