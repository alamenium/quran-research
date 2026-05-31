"""Self-contained sequence scorer for the `ours/` project.

Mirrors the scoring contract of the upstream offline-tarteel benchmark runner
(score_sequence + predict-result -> verse emissions) so our experiments can be
evaluated without importing Yazin's framework. Kept deliberately tiny and
dependency-free.
"""
from __future__ import annotations


def predict_to_emissions(predict_result: dict) -> list[dict]:
    """Expand a predict() dict into individual verse emissions.

    predict() returns {surah, ayah, ayah_end, score, ...}. A span (ayah_end set)
    expands to one emission per verse. surah==0 means no match -> no emissions.
    """
    if not predict_result or predict_result.get("surah", 0) == 0:
        return []
    surah = predict_result["surah"]
    start = predict_result["ayah"]
    end = predict_result.get("ayah_end") or start
    score = predict_result.get("score", 0.0)
    return [{"surah": surah, "ayah": a, "score": score} for a in range(start, end + 1)]


def score_sequence(expected: list[dict], predicted: list[dict]) -> dict:
    """Ordered subsequence match -> {recall, precision, sequence_accuracy}.

    A predicted verse is a recall hit if it matches an expected verse in the
    correct relative order (same greedy algorithm as the upstream runner).
    """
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


# Aliases matching the upstream private names, so code ported from the runner
# keeps working unchanged.
_predict_to_emissions = predict_to_emissions
