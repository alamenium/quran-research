# Persistent single-model worker for the local compare UI.
#
# worker.py is batch (read all samples, process, exit). This one stays alive: it
# loads ONE implementation's run.py once (the slow NeMo load happens a single
# time) and then answers identify requests as they arrive, one per line.
#
# Why a separate long-lived process: ours and v1-textmatch/ both ship a top-level
# `shared` package, so they can't be imported into the same interpreter. The
# local server imports OUR model in-process and talks to THIS worker (loaded with
# v1-textmatch's project root on the path) over a pipe, so the two never collide.
#
# Same stdout/stderr trick as worker.py: NeMo + run.py print to stdout, which
# would corrupt our JSON, so we dup the real stdout to a private channel and
# point fd 1 at stderr. Results go out the private channel; noise goes to stderr.
#
# Protocol (all JSON lines):
#   stdin  line 1 : {"project_root": "...", "run_py": "..."}   (config)
#   stdout line 1 : {"event": "ready", "model_size": <int>}    (after model load)
#   stdin  line N : {"id": "...", "path": "/abs/clip.mp3"}     (one request)
#   stdout line N : {"id": "...", "surah": .., "ayah": .., "ayah_end": .., ...}
#   EOF on stdin  -> exit
import importlib.util
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")


def main():
    # Carve out a private results channel (dup of real stdout), then redirect
    # fd 1 -> fd 2 so any print()/NeMo log lands on stderr, not in our results.
    results = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = os.fdopen(1, "w", closefd=False)

    cfg = json.loads(sys.stdin.readline())
    project_root = cfg["project_root"]
    run_py = cfg["run_py"]

    sys.path.insert(0, project_root)
    print(f"LOAD start run_py={run_py}", file=sys.stderr, flush=True)

    # Import run.py and force the model to load now (so the first real request is
    # fast). If anything here fails, report it back instead of dying silently -
    # otherwise the server blocks forever waiting for the ready line.
    size = 0
    try:
        spec = importlib.util.spec_from_file_location("impl_run", run_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "_ensure_loaded"):
            mod._ensure_loaded()
        if hasattr(mod, "model_size"):
            size = int(mod.model_size())
    except Exception as e:  # noqa: BLE001
        results.write(json.dumps({"event": "error", "msg": str(e)[:500]}) + "\n")
        results.flush()
        return

    results.write(json.dumps({"event": "ready", "model_size": size}) + "\n")
    results.flush()
    print("READY", file=sys.stderr, flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = req.get("id", "")
        try:
            r = mod.predict(req["path"])
            out = {
                "id": rid,
                "surah": int(r.get("surah", 0)),
                "ayah": int(r.get("ayah", 0)),
                "ayah_end": r.get("ayah_end"),
                "score": float(r.get("score", 0.0) or 0.0),
                "transcript": r.get("transcript", ""),
            }
        except Exception as e:  # noqa: BLE001
            out = {"id": rid, "surah": 0, "ayah": 0, "ayah_end": None,
                   "score": 0.0, "transcript": "", "error": str(e)[:200]}
        results.write(json.dumps(out, ensure_ascii=False) + "\n")
        results.flush()

    results.close()


if __name__ == "__main__":
    main()
