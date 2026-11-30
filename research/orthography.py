"""Uthmani script -> the standard (imla'i) spelling the acoustic model emits.

The FastConformer was trained on standard Arabic orthography. It writes
"العالمين", "الصلاة", "على", "أمة", and on some clips it also emits full
vowel marks. The project's matching text (text_clean) is normalised Uthmani:
"العلمين", "الصلوه", "علي", "امه". Scoring a candidate with CTC against that
string mostly measures the spelling gap, not the audio.

to_standard(uthmani, vowels) rewrites one Uthmani word sequence:
  * alef wasla -> alef; hamza above / madda composed with NFC
  * superscript (dagger) alef -> alef, except in words that keep it in
    standard spelling (al-rahman, dhalika, hadha, ula'ika, lakin, ilah)
  * waw + dagger alef -> alef (al-salah, al-zakah, al-hayah)
  * word-initial vocative ya + dagger alef -> "يا " (separate word)
  * hamza on the line followed by alef -> alef with madda
  * small waw / small yeh (pronoun lengthening) removed, small high yeh -> yeh
  * pause, sajdah, hizb and other Quranic annotation marks removed
With vowels=False all harakat are removed as well.
"""
from __future__ import annotations

import re
import unicodedata

HARAKAT = "ًٌٍَُِّْ"
DAGGER = "ٰ"
_DROP = re.compile("[ۖ-ۜ۞ۣ۟۠ۡۢۤ"
                   "ۥۦۨ۩۪-ۭـ﻿]")
_HAR = re.compile(f"[{HARAKAT}]")
# skeletons (letters + dagger, harakat removed) of words written WITHOUT the alef
_KEEP_DAGGER = re.compile(
    "^(?:[وفبلك]{0,2})(?:ال)?(?:"
    "رحمٰن|"            # al-rahman
    "هٰذ|هٰؤلا|هٰكذا|هٰٓ?ان|"   # hadha family
    "ذٰل|"               # dhalika family
    "اولٰئ|أولٰئ|"  # ula'ika
    "لٰكن|"              # lakin
    "[إا]لٰه"            # ilah
    ")")


def _word(w: str, vowels: bool) -> str:
    w = w.replace("ٱ", "ا")                     # alef wasla
    w = w.replace("ۧ", "ي")                     # small high yeh -> yeh
    w = _DROP.sub("", w)
    skel = _HAR.sub("", w).replace("ٓ", "").replace("ٔ", "")
    prefix = ""
    # vocative ya: "يَٰٓأَيُّهَا" -> "يا أيها", "يَٰقَوْمِ" -> "يا قوم"
    m = re.match(f"^ي[{HARAKAT}]*{DAGGER}ٓ?", w)
    if m and len(skel) > 2:
        prefix = "يَا" if vowels else "يا"
        w = w[m.end():]
        skel = skel[2:]
    if _KEEP_DAGGER.match(skel):
        w = w.replace(DAGGER, "")
    else:
        # salah, zakah, hayah, riba: waw is only a seat for the long a
        w = re.sub(f"\u0648([{HARAKAT}]*){DAGGER}(?=[{HARAKAT}]*(?:\u0629|\u0627?$))", "\u0627", w)
        w = re.sub(f"\u0649([{HARAKAT}]*){DAGGER}", "\u0649\\1", w)  # musa, 'ala
        w = w.replace(DAGGER, "\u0627")
    # hamza on the line + alef -> alef with madda (aamanu, al-qur'an, al-akhirin)
    w = re.sub(f"\u0621([{HARAKAT}]*)\u0627\u0653?", "\u0622", w)
    w = w.replace("\u0653", "")          # remaining madd marks only lengthen
    # Uthmani dotless yeh that is a real yeh (fi, alladhi, al-hayy)
    w = re.sub(f"(\u0650)\u0649", "\\1\u064A", w)
    w = re.sub(f"\u0649(?=[{HARAKAT}])", "\u064A", w)
    w = unicodedata.normalize("NFC", w)
    if not vowels:
        w = _HAR.sub("", w)
    out = (prefix + " " + w) if prefix else w
    return out.strip()


def to_standard(uthmani: str, vowels: bool = False) -> list[str]:
    """Return one standard-spelling string per Uthmani word (a vocative ya can
    make an entry contain a space)."""
    out = []
    for w in uthmani.split():
        s = _word(w, vowels)
        if s:                       # pause marks are space-separated "words"
            out.append(s)
    return out


_BSM_UTH_WORDS = 4


def verse_words(v: dict, vowels: bool) -> list[str]:
    """Standard-spelling words of a verse, basmala stripped from verse 1 of
    every surah except al-Fatiha and at-Tawbah (same rule as text_clean_no_bsm)."""
    words = to_standard(v["text_uthmani"].lstrip("﻿"), vowels)
    if v.get("text_clean_no_bsm"):
        words = words[_BSM_UTH_WORDS:]
    return words


BASMALA = {False: "بسم الله الرحمن الرحيم",
           True: "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ"}
