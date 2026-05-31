"""Build the verse subset map for the embedding-retrieval experiment.

The "subset problem": some ayahs are verbatim text-subsets of longer ayahs.
If a user recites a short portion that is contained inside several verses, all
of those verses are valid candidates and must be returned (ranked), not
suppressed. We precompute, for every verse, the set of *supersets* (verses that
contain this verse's text as a contiguous run of words) and the set of exact
*duplicates* (verses with identical normalized text).

Definition (matches the brief, word-level): verse A is a subset-match of verse B
if A's normalized word sequence appears as a contiguous sub-sequence of B's
normalized word sequence. Normalization is shared.normalizer.normalize_arabic,
applied to `text_clean` -- identical to what QuranDB stores in v["normalized"].

Index order == quran.json order == the FAISS index row order, so the integer
keys here line up 1:1 with the verse index used everywhere else.

Output: subset_map.json next to this file.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from shared.quran_db import QuranDB
from shared.normalizer import normalize_arabic

OUT_PATH = Path(__file__).resolve().parent / "subset_map.json"


def build():
    db = QuranDB()
    verses = db.verses
    n = len(verses)

    # QuranDB does not precompute a "normalized" field; it stores BOM-stripped
    # text_clean and normalizes the *query* at match time. For the subset map we
    # normalize every verse's text_clean explicitly (per the brief).
    keys = [f"{v['surah']}:{v['ayah']}" for v in verses]
    words = [normalize_arabic(v["text_clean"]).split() for v in verses]
    wlen = [len(w) for w in words]

    # Inverted index: word -> sorted list of verse indices containing it.
    inv = defaultdict(list)
    for i, ws in enumerate(words):
        for w in set(ws):
            inv[w].append(i)

    def is_contiguous_sub(a, b):
        """True if list a is a contiguous sublist of list b."""
        la, lb = len(a), len(b)
        if la == 0 or la > lb:
            return False
        first = a[0]
        for start in range(lb - la + 1):
            if b[start] == first and b[start:start + la] == a:
                return True
        return False

    supersets = defaultdict(list)   # i -> [j, ...]  verse i is contained in verse j (strictly longer)
    duplicates = defaultdict(list)  # i -> [j, ...]  identical normalized text (same length)

    for i in range(n):
        wi = words[i]
        if not wi:
            continue
        # Prune: candidate supersets must contain EVERY word of A; use A's rarest
        # word to get the smallest candidate set, then verify.
        rarest = min(wi, key=lambda w: len(inv[w]))
        cand = inv[rarest]
        for j in cand:
            if j == i:
                continue
            if wlen[j] > wlen[i]:
                if is_contiguous_sub(wi, words[j]):
                    supersets[i].append(j)
            elif wlen[j] == wlen[i] and words[j] == wi:
                duplicates[i].append(j)

    # Stats (ASCII only -- avoid printing Arabic to the terminal).
    n_with_super = sum(1 for i in range(n) if supersets.get(i))
    n_with_dup = sum(1 for i in range(n) if duplicates.get(i))
    short = [i for i in range(n) if wlen[i] <= 4]
    short_with_super = sum(1 for i in short if supersets.get(i))
    super_counts = sorted((len(v) for v in supersets.values()), reverse=True)

    out = {
        "n_verses": n,
        "definition": "word-level contiguous sub-sequence on normalize_arabic(text_clean)",
        "keys": keys,                       # index -> "surah:ayah"
        "word_len": wlen,                   # index -> normalized word count
        "supersets": {str(i): v for i, v in supersets.items()},
        "duplicates": {str(i): v for i, v in duplicates.items()},
        "stats": {
            "verses_with_supersets": n_with_super,
            "verses_with_duplicates": n_with_dup,
            "short_verses_le4_words": len(short),
            "short_verses_le4_with_supersets": short_with_super,
            "max_supersets_for_one_verse": super_counts[0] if super_counts else 0,
            "top10_superset_counts": super_counts[:10],
        },
    }
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    print(f"verses: {n}")
    print(f"verses that are a subset of >=1 longer verse: {n_with_super} "
          f"({100*n_with_super/n:.1f}%)")
    print(f"verses with >=1 exact duplicate: {n_with_dup} ({100*n_with_dup/n:.1f}%)")
    print(f"short verses (<=4 words): {len(short)}; of those, "
          f"{short_with_super} ({100*short_with_super/max(1,len(short)):.1f}%) "
          f"are subsets of a longer verse")
    print(f"max supersets for a single verse: {out['stats']['max_supersets_for_one_verse']}")
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size/1024:.0f} KB)")
    return out


if __name__ == "__main__":
    build()
