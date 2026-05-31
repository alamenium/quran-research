# our own scorer. same scoring as the upstream runner (score_sequence + turning
# a predict result into verse emissions) but doesnt import yazins stuff. tiny on
# purpose, no deps.
from __future__ import annotations


def predict_to_emissions(predict_result: dict) -> list[dict]:
    # predict() gives {surah, ayah, ayah_end, score, ...}. a span turns into one
    # emission per verse. surah==0 means nothing matched.
    if not predict_result or predict_result.get("surah", 0) == 0:
        return []
    surah = predict_result["surah"]
    start = predict_result["ayah"]
    end = predict_result.get("ayah_end") or start
    score = predict_result.get("score", 0.0)
    return [{"surah": surah, "ayah": a, "score": score} for a in range(start, end + 1)]


def score_sequence(expected: list[dict], predicted: list[dict]) -> dict:
    # ordered match -> recall/precision/seqacc. a predicted verse counts if it
    # matches an expected one in the right order. same greedy thing the upstream
    # runner does.
    if not expected:
        return {"recall": 1.0, "precision": 1.0, "sequence_accuracy": 1.0}
    if not predicted:
        return {"recall": 0.0, "precision": 0.0, "sequence_accuracy": 0.0}

    pred = [(p["surah"], p["ayah"]) for p in predicted]
    exp = [(e["surah"], e["ayah"]) for e in expected]

    matched = 0
    pred_idx = 0
    matched_pred = set()
    for e in exp:
        for j in range(pred_idx, len(pred)):
            if pred[j] == e:
                matched += 1
                matched_pred.add(j)
                pred_idx = j + 1
                break

    return {
        "recall": matched / len(exp),
        "precision": len(matched_pred) / len(pred),
        "sequence_accuracy": 1.0 if pred == exp else 0.0,
    }


# old name, kept so ported code still imports fine
_predict_to_emissions = predict_to_emissions
