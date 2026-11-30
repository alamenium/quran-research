"""Text equivalence between verse ranges.

Some verses are word-for-word identical (55:13 and 30 other refrains of
Surat al-Rahman, 26:122 and 26:159, 109:3 and 109:5, 2:1 and 30:1 after the
basmala). From an isolated clip no system can tell them apart, so besides the
strict upstream metric the report gives a text-equivalent one: an answer
counts when its range has exactly the same words as the labelled range.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import decoder


@lru_cache(maxsize=None)
def range_text(surah: int, a: int, b: int) -> str:
    d = decoder.db(True)
    parts = []
    for k, ay in enumerate(range(a, b + 1)):
        v = d.get_verse(surah, ay)
        if v is None:
            return ""
        parts.append((v.get("text_clean_no_bsm") or v["text_clean"]) if k == 0 else
                     (v.get("text_clean_no_bsm") or v["text_clean"]))
    return " ".join(parts)


@lru_cache(maxsize=1)
def _single_index():
    idx = defaultdict(list)
    for v in decoder.db(True).verses:
        idx[range_text(v["surah"], v["ayah"], v["ayah"])].append((v["surah"], v["ayah"]))
    return idx


def same_text_locations(surah: int, a: int, b: int) -> list[tuple[int, int]]:
    """Other single verses with identical words (only for one-verse answers)."""
    if a != b:
        return []
    return [r for r in _single_index()[range_text(surah, a, a)] if r != (surah, a)]


def equivalent(expected: list[tuple], pred: dict) -> bool:
    if not pred or not pred.get("surah"):
        return False
    s, a = pred["surah"], pred["ayah"]
    b = pred.get("ayah_end") or a
    if not expected or any(e[0] != expected[0][0] for e in expected):
        return False
    es, ea, eb = expected[0][0], expected[0][1], expected[-1][1]
    if [tuple(e) for e in expected] != [(es, x) for x in range(ea, eb + 1)]:
        return False
    return range_text(s, a, b) == range_text(es, ea, eb) != ""
