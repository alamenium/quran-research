"""One runtime, one fresh process: cold start, warm latency, peak memory and
the on-disk size of everything the process imported.

    ./.venv/bin/python research/bench_worker.py <runtime> <clips.json> <out.json>

runtime:
  nemo_original   NeMo/PyTorch encoder + original c2c-direct decoder
  nemo_final      NeMo/PyTorch encoder + final decoder
  lite_fp32       NumPy front end + ONNX fp32 encoder + final decoder (NumPy CTC)
  lite_int8c      same with the int8 encoder (MatMul + Conformer conv quantised)
  lite_int8m      same with the int8 encoder (MatMul only)
"""
from __future__ import annotations

import time

T_PROC = time.perf_counter()

import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def site_footprint() -> dict:
    """Bytes on disk of every top-level package directory (or single-file
    module) in site-packages that this process imported."""
    import site
    roots = [Path(p).resolve() for p in site.getsitepackages()]
    seen, total, per = set(), 0, {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        for r in roots:
            try:
                rel = p.relative_to(r)
            except ValueError:
                continue
            top = r / rel.parts[0]
            if top in seen:
                break
            seen.add(top)
            size = (sum(x.stat().st_size for x in top.rglob("*") if x.is_file())
                    if top.is_dir() else top.stat().st_size)
            # compiled libraries some wheels keep in a sibling ".dylibs" folder
            for extra in (r / f"{rel.parts[0]}.libs", r / f"{rel.parts[0]}/.dylibs"):
                if extra.is_dir() and extra not in seen:
                    seen.add(extra)
                    size += sum(x.stat().st_size for x in extra.rglob("*") if x.is_file())
            per[rel.parts[0]] = size
            total += size
            break
    return {"total_bytes": total, "top": sorted(per.items(), key=lambda x: -x[1])[:15]}


def main(runtime, clips_path, out_path):
    clips = json.load(open(clips_path))
    t0 = time.perf_counter()
    if runtime.startswith("nemo"):
        import torch
        torch.set_num_threads(4)
        from common import MODEL_PATH, load_audio, load_model, logprobs_from_audio
        load_model()
        encode = logprobs_from_audio
        loader = load_audio
        model_bytes = MODEL_PATH.stat().st_size
    else:
        import lite_runtime as L
        variant = runtime.split("_", 1)[1]
        lm = L.LiteModel(variant, threads=4)
        encode = lm.logprobs
        loader = L.load_audio_lite
        model_bytes = (L.LITE / f"fastconformer_ctc_{variant}.onnx").stat().st_size
    import decoder
    from configs import CONFIGS, FINAL
    cfg = CONFIGS["original"] if runtime == "nemo_original" else CONFIGS[FINAL]
    if runtime.startswith("lite"):
        import dataclasses
        cfg = dataclasses.replace(cfg, ctc_backend="numpy")
    decoder.db(cfg.text_fix)
    if cfg.passage or cfg.ctc_target == "ortho" or cfg.gate_check == "agree":
        decoder.passage_index(cfg.text_fix)
    decoder.sp(); decoder.vocab()
    if cfg.ctc_target == "ortho":
        decoder.classes()
    t_ready = time.perf_counter()

    rows = []
    for i, c in enumerate(clips):
        a = time.perf_counter()
        audio = loader(c["path"])
        b = time.perf_counter()
        lp = encode(audio)
        e = time.perf_counter()
        r = decoder.decode(lp, cfg)
        d = time.perf_counter()
        rows.append({"id": c["id"], "corpus": c["corpus"], "audio_s": len(audio) / 16000,
                     "load_s": b - a, "encoder_s": e - b, "decode_s": d - e, "total_s": d - a,
                     "source": r.get("source"),
                     "pred": [r["surah"], r["ayah"], r.get("ayah_end")]})
        if i == 0:
            t_first = time.perf_counter()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    if sys.platform != "darwin":
        peak *= 1024
    json.dump({
        "runtime": runtime,
        "import_and_load_s": t_ready - t0,
        "process_to_ready_s": t_ready - T_PROC,
        "process_to_first_answer_s": t_first - T_PROC,
        "peak_rss_bytes": peak,
        "model_bytes": model_bytes,
        "site_packages": site_footprint(),
        "rows": rows,
    }, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
