"""Check that decoder.decode(lp, Config()) reproduces the original
experiments/v2-c2c/run.py prediction on every cached clip, and that the
SentencePiece tokenizer extracted from the .nemo matches NeMo's tokenizer.

The original module is imported unchanged; only its audio->log-prob function
is replaced by a cache lookup so both see identical acoustic evidence.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, get_logprobs, load_corpus, load_model, write_json, RESULTS  # noqa: E402
import decoder  # noqa: E402


def main(corpora):
    model = load_model()
    spec = importlib.util.spec_from_file_location("orig", REPO / "experiments" / "v2-c2c" / "run.py")
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    orig._model = model
    orig._db = decoder.db()
    orig._vocab = decoder.vocab()
    orig._ensure_loaded = lambda: None
    current = {}
    orig._ctc_logprobs = lambda path: current["lp"]

    # tokenizer agreement on every verse text
    mism = 0
    for v in decoder.db().verses:
        for t in (v["text_clean"], v.get("text_clean_no_bsm") or ""):
            if t and model.tokenizer.text_to_ids(t) != decoder.text_to_ids(t):
                mism += 1
    print("tokenizer mismatches:", mism)

    report = {"tokenizer_mismatches": mism, "corpora": {}}
    for name in corpora:
        same = diff = 0
        diffs = []
        for s in load_corpus(name):
            lp = get_logprobs(s)
            current["lp"] = lp
            a = orig.predict(s["path"])
            b = decoder.decode(lp, decoder.Config())
            ka = (a["surah"], a["ayah"], a.get("ayah_end") or a["ayah"])
            kb = (b["surah"], b["ayah"], b.get("ayah_end") or b["ayah"])
            if ka == kb:
                same += 1
            else:
                diff += 1
                diffs.append({"id": s["id"], "orig": ka, "reimpl": kb})
        print(f"{name}: identical {same}, different {diff}")
        report["corpora"][name] = {"identical": same, "different": diff, "diffs": diffs}
    write_json(RESULTS / "reproduction_check.json", report)


if __name__ == "__main__":
    main(sys.argv[1:] or ["set_a", "set_b", "set_c", "neana", "personal193", "mixed100"])
