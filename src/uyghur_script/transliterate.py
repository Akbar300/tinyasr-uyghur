"""Deterministic bidirectional UEY (ug-Arab) <-> Strict ULY 2008 (ug-Latn) converter.

Implements the official 2008 Uyghur Latin Yëziqi (ULY) standard:
- Vowels: ``a, e, o, u, ö, ü, ë, i`` (never ``ä``, ``é``, ``ǒ``).
- Strict digraph disambiguation via ASCII apostrophe ``'``:
  ``n'g`` vs ``ng``, ``n'gh`` vs ``ng'h``, ``g'h`` vs ``gh``,
  ``s'h`` vs ``sh``, ``z'h`` vs ``zh``.
- Word-medial hamza ``ئ`` preserved as ``'`` (vowel and post-consonant hiatus).
- Exact round-trip bijection for canonical lowercase native UEY sentences.
"""

from __future__ import annotations

import unicodedata

from .normalize import UEY_HAMZA, UEY_LETTERS, normalize_uey

UEY_TO_ULY_MAP: dict[str, str] = {
    # 8 Vowels
    "\u0627": "a",   # ا
    "\u06D5": "e",   # ە
    "\u06D0": "ë",   # ې
    "\u0649": "i",   # ى
    "\u0648": "o",   # و
    "\u06C7": "u",   # ۇ
    "\u06C6": "ö",   # ۆ
    "\u06C8": "ü",   # ۈ
    # 24 Consonants
    "\u0628": "b",   # ب
    "\u067E": "p",   # پ
    "\u062A": "t",   # ت
    "\u062C": "j",   # ج
    "\u0686": "ch",  # چ
    "\u062E": "x",   # خ
    "\u062F": "d",   # د
    "\u0631": "r",   # ر
    "\u0632": "z",   # ز
    "\u0698": "zh",  # ژ
    "\u0633": "s",   # س
    "\u0634": "sh",  # ش
    "\u063A": "gh",  # غ
    "\u0641": "f",   # ف
    "\u0642": "q",   # ق
    "\u0643": "k",   # ك
    "\u06AF": "g",   # گ
    "\u06AD": "ng",  # ڭ
    "\u0644": "l",   # ل
    "\u0645": "m",   # م
    "\u0646": "n",   # ن
    "\u06BE": "h",   # ھ
    "\u06CB": "w",   # ۋ
    "\u064A": "y",   # ي
}

# Adjacent UEY pairs whose concatenated ULY outputs would collide with a digraph.
_DISAMBIGUATE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("\u0646", "\u06AF"),  # ن + گ -> n'g  (vs ڭ -> ng)
        ("\u0646", "\u063A"),  # ن + غ -> n'gh (vs ڭ + ھ -> ng'h)
        ("\u06AF", "\u06BE"),  # گ + ھ -> g'h  (vs غ -> gh)
        ("\u0633", "\u06BE"),  # س + ھ -> s'h  (vs ش -> sh)
        ("\u0632", "\u06BE"),  # ز + ھ -> z'h  (vs ژ -> zh)
        ("\u06AD", "\u06BE"),  # ڭ + ھ -> ng'h (vs ن + غ -> n'gh)
    }
)

_UEY_PUNCT_TO_ULY: dict[str, str] = {
    "،": ",",
    "؟": "?",
    "؛": ";",
}

_ULY_DIGRAPHS_TO_UEY: dict[str, str] = {
    "ch": "\u0686",  # چ
    "gh": "\u063A",  # غ
    "ng": "\u06AD",  # ڭ
    "sh": "\u0634",  # ش
    "zh": "\u0698",  # ژ
}

_ULY_VOWELS_TO_UEY: dict[str, str] = {
    "a": "\u0627",  # ا
    "e": "\u06D5",  # ە
    "ë": "\u06D0",  # ې
    "i": "\u0649",  # ى
    "o": "\u0648",  # و
    "u": "\u06C7",  # ۇ
    "ö": "\u06C6",  # ۆ
    "ü": "\u06C8",  # ۈ
}

_ULY_CONSONANTS_TO_UEY: dict[str, str] = {
    "b": "\u0628",  # ب
    "p": "\u067E",  # پ
    "t": "\u062A",  # ت
    "j": "\u062C",  # ج
    "x": "\u062E",  # خ
    "d": "\u062F",  # د
    "r": "\u0631",  # ر
    "z": "\u0632",  # ز
    "s": "\u0633",  # س
    "f": "\u0641",  # ف
    "q": "\u0642",  # ق
    "k": "\u0643",  # ك
    "g": "\u06AF",  # گ
    "l": "\u0644",  # ل
    "m": "\u0645",  # م
    "n": "\u0646",  # ن
    "h": "\u06BE",  # ھ
    "w": "\u06CB",  # ۋ
    "v": "\u06CB",  # informal v -> ۋ
    "y": "\u064A",  # ي
}

_LEGACY_ULY_TRANSLATE = str.maketrans(
    {
        "é": "ë",
        "É": "Ë",
        "ä": "e",
        "Ä": "E",
        "ǒ": "ö",
        "Ǒ": "Ö",
        "\u2019": "'",  # right single quotation mark ’
        "\u2018": "'",  # left single quotation mark ‘
        "\u02BB": "'",  # modifier letter turned comma ʻ
        "\u02BC": "'",  # modifier letter apostrophe ʼ
        "`": "'",
    }
)


def normalize_legacy_uly_to_2008(text: str) -> str:
    """Convert pre-2008 ULY (e.g. ``é``, ``ä``, curly apostrophes) to Strict ULY 2008."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    return s.translate(_LEGACY_ULY_TRANSLATE)


def uey_to_uly(text: str, *, normalize: bool = True) -> str:
    """Convert Uyghur Arabic (UEY) text to Strict ULY 2008 (ug-Latn)."""
    if not text:
        return ""

    s = normalize_uey(text) if normalize else text
    out: list[str] = []
    n = len(s)

    for i, ch in enumerate(s):
        at_start = (i == 0) or (s[i - 1] not in UEY_LETTERS)

        if ch == UEY_HAMZA:
            if not at_start:
                out.append("'")
            continue

        if ch in UEY_TO_ULY_MAP:
            out.append(UEY_TO_ULY_MAP[ch])
            if i + 1 < n and (ch, s[i + 1]) in _DISAMBIGUATE_PAIRS:
                out.append("'")
            continue

        if ch in _UEY_PUNCT_TO_ULY:
            out.append(_UEY_PUNCT_TO_ULY[ch])
            continue

        out.append(ch)

    return "".join(out)


def uly_to_uey(text: str) -> str:
    """Convert Strict ULY 2008 (or legacy pre-2008 ULY) text to canonical UEY (ug-Arab)."""
    if not text:
        return ""

    s = normalize_legacy_uly_to_2008(text).lower()
    out: list[str] = []
    n = len(s)
    i = 0
    at_start = True

    while i < n:
        ch = s[i]

        if ch == "'":
            nxt = s[i + 1] if i + 1 < n else ""
            if not at_start and nxt in _ULY_VOWELS_TO_UEY:
                # Word-medial hiatus apostrophe before a vowel -> hamza ئ.
                out.append(UEY_HAMZA)
                # Vowel immediately follows; prevent double hamza insertion.
                at_start = False
            # Otherwise it is either a digraph disambiguator (n'g, s'h, etc.)
            # or a leading/trailing apostrophe; consume without emitting.
            i += 1
            continue

        # Check 2-letter digraphs first.
        if i + 1 < n:
            pair = s[i : i + 2]
            if pair in _ULY_DIGRAPHS_TO_UEY:
                out.append(_ULY_DIGRAPHS_TO_UEY[pair])
                at_start = False
                i += 2
                continue

        if ch in _ULY_VOWELS_TO_UEY:
            if at_start:
                out.append(UEY_HAMZA)
            out.append(_ULY_VOWELS_TO_UEY[ch])
            at_start = False
            i += 1
            continue

        if ch in _ULY_CONSONANTS_TO_UEY:
            out.append(_ULY_CONSONANTS_TO_UEY[ch])
            at_start = False
            i += 1
            continue

        # Non-letter (space, punctuation, digits, etc.)
        out.append(ch)
        at_start = True
        i += 1

    return normalize_uey("".join(out))
