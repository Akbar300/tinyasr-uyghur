"""Canonical Uyghur Arabic (UEY / ug-Arab) normalizer and validator.

Enforces the exact 32-letter + hamza UEY inventory, decomposes Arabic
Presentation Forms-A/B, protects TinyASR's ``"`` (<eou>) token by mapping
paired quotes to ``«...»``, repairs missing word-initial hamza before vowels,
and validates transcripts against Cyrillic, CJK, Latin, and non-Uyghur Arabic
contamination.
"""

from __future__ import annotations

import re
import unicodedata

UEY_HAMZA: str = "\u0626"  # ئ
UEY_VOWELS: frozenset[str] = frozenset(
    "\u0627"  # ا (a)
    "\u06D5"  # ە (e)
    "\u06D0"  # ې (ë)
    "\u0649"  # ى (i)  -- dotless; NEVER merge with U+064A (ي / y)
    "\u0648"  # و (o)
    "\u06C7"  # ۇ (u)
    "\u06C6"  # ۆ (ö)
    "\u06C8"  # ۈ (ü)
)
UEY_CONSONANTS: frozenset[str] = frozenset(
    "\u0628"  # ب (b)
    "\u067E"  # پ (p)
    "\u062A"  # ت (t)
    "\u062C"  # ج (j)
    "\u0686"  # چ (ch)
    "\u062E"  # خ (x)
    "\u062F"  # د (d)
    "\u0631"  # ر (r)
    "\u0632"  # ز (z)
    "\u0698"  # ژ (zh)
    "\u0633"  # س (s)
    "\u0634"  # ش (sh)
    "\u063A"  # غ (gh)
    "\u0641"  # ف (f)
    "\u0642"  # ق (q)
    "\u0643"  # ك (k)
    "\u06AF"  # گ (g)
    "\u06AD"  # ڭ (ng)
    "\u0644"  # ل (l)
    "\u0645"  # م (m)
    "\u0646"  # ن (n)
    "\u06BE"  # ھ (h)
    "\u06CB"  # ۋ (w)
    "\u064A"  # ي (y)  -- two dots below; consonant /j/
)
UEY_LETTERS: frozenset[str] = UEY_VOWELS | UEY_CONSONANTS | {UEY_HAMZA}
UEY_PUNCTUATION: frozenset[str] = frozenset("،؟؛.!:—-…«»")

_ASCII_DIGITS: frozenset[str] = frozenset("0123456789")

# Explicit overrides for Uyghur presentation forms where standard NFKC maps
# to ambiguous Arabic HEH (U+0647) instead of canonical Uyghur AE / HEH DOACHASHMEE.
_PRESENTATION_FORM_OVERRIDES: dict[str, str] = {
    "\uFEE9": "\u06D5",  # HEH isolated -> ە
    "\uFEEA": "\u06D5",  # HEH final    -> ە
    "\uFEEB": "\u06BE",  # HEH initial  -> ھ
    "\uFEEC": "\u06BE",  # HEH medial   -> ھ
    "\uFEFF": "",        # BOM / ZWNBSP
}

# Invisible / noise characters and Arabic diacritics to strip.
_STRIP_CHARS: frozenset[str] = frozenset(
    [
        "\u200B",  # ZWSP
        "\u200C",  # ZWNJ
        "\u200D",  # ZWJ
        "\u200E",  # LRM
        "\u200F",  # RLM
        "\u202A",  # LRE
        "\u202B",  # RLE
        "\u202C",  # PDF
        "\u202D",  # LRO
        "\u202E",  # RLO
        "\u2060",  # WJ
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
        "\u061C",  # ALM
        "\u0640",  # Tatweel / Kashida
        "\u00AD",  # Soft hyphen
        "\uFEFF",  # BOM
        "\u0670",  # Superscript Alef
    ]
    + [chr(cp) for cp in range(0x064B, 0x0660)]  # Arabic harakat / diacritics
    + [chr(cp) for cp in range(0x06D6, 0x06EE)]  # Quranic / Arabic annotations
)

# Keyboard lookalikes and Arabic/Persian digits -> canonical UEY / ASCII.
# Note: U+064A (ي, consonant y) is intentionally NOT in this map.
_CHAR_MAP: dict[str, str] = {
    "\u06A9": "\u0643",  # ک (Keheh) -> ك (Kaf)
    "\u06CC": "\u0649",  # ی (Farsi Yeh) -> ى (Uyghur vowel i)
    "\u06C0": "\u06D5",  # ۀ (Heh with Yeh above) -> ە
    "\u0629": "\u06D5",  # ة (Teh Marbuta) -> ە
    "\u2013": "-",       # En-dash -> hyphen
    # Arabic-Indic digits (٠..٩)
    "\u0660": "0",
    "\u0661": "1",
    "\u0662": "2",
    "\u0663": "3",
    "\u0664": "4",
    "\u0665": "5",
    "\u0666": "6",
    "\u0667": "7",
    "\u0668": "8",
    "\u0669": "9",
    # Extended Arabic-Indic / Persian digits (۰..۹)
    "\u06F0": "0",
    "\u06F1": "1",
    "\u06F2": "2",
    "\u06F3": "3",
    "\u06F4": "4",
    "\u06F5": "5",
    "\u06F6": "6",
    "\u06F7": "7",
    "\u06F8": "8",
    "\u06F9": "9",
}

_TRANSLATE_TABLE = str.maketrans(
    {**{ch: "" for ch in _STRIP_CHARS}, **_CHAR_MAP}
)

_RE_PAIRED_CURLY_QUOTES = re.compile(r"\u201C([^\u201C\u201D]+)\u201D")
_RE_PAIRED_LOW_QUOTES = re.compile(r"\u201E([^\u201E\u201C\u201D]+)[\u201C\u201D]")
_RE_PAIRED_STRAIGHT_QUOTES = re.compile(r'"([^"]+)"')
_RE_STRAY_QUOTES = re.compile(r'["\u201C\u201D\u201E]')
_RE_NON_NUMERIC_COMMA = re.compile(r"(?<!\d),(?!\d)|(?<=\d),(?!\d)|(?<!\d),(?=\d)")
_RE_MULTI_HAMZA = re.compile(r"\u0626{2,}")
_RE_INITIAL_BARE_VOWEL = re.compile(
    r"(^|[\s\-—«])([\u0627\u06D5\u06D0\u0649\u0648\u06C7\u06C6\u06C8])"
)
_RE_WHITESPACE = re.compile(r"\s+")


def _decompose_presentation_forms(text: str) -> str:
    """Decompose Arabic Presentation Forms-A (FB50..FDFF) and Forms-B (FE70..FEFF)."""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if ch in _PRESENTATION_FORM_OVERRIDES:
            out.append(_PRESENTATION_FORM_OVERRIDES[ch])
        elif (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def normalize_uey(
    text: str,
    *,
    repair_initial_hamza: bool = True,
    normalize_quotes: bool = True,
) -> str:
    """Normalize raw Uyghur Arabic text into canonical UEY (ug-Arab).

    Parameters
    ----------
    text:
        Input transcript string.
    repair_initial_hamza:
        If True (default), prepend ``ئ`` (U+0626) to any Uyghur word starting
        with a bare vowel (at string start or after whitespace, ``-``, ``—``,
        or ``«``) and collapse repeated ``ئئ+`` to ``ئ``.
    normalize_quotes:
        If True (default), convert paired straight/curly double quotes to
        ``«...»`` and strip stray ``"`` so literal ASCII ``"`` (<eou> in
        TinyASR ``v5tok.py``) never appears in normalized transcripts.
    """
    if not text:
        return ""

    # 1. Decompose Arabic Presentation Forms-A/B per character, then NFC.
    s = _decompose_presentation_forms(text)
    s = unicodedata.normalize("NFC", s)

    # 2. Strip invisible noise / harakat and map keyboard lookalikes & digits.
    s = s.translate(_TRANSLATE_TABLE)

    # 3. Unambiguous hamza + Arabic HEH -> hamza + Uyghur AE.
    s = s.replace("\u0626\u0647", "\u0626\u06D5")

    # 4. Quotation normalization (<eou> safety for TinyASR v5tok.py).
    if normalize_quotes:
        s = _RE_PAIRED_CURLY_QUOTES.sub(r"«\1»", s)
        s = _RE_PAIRED_LOW_QUOTES.sub(r"«\1»", s)
        s = _RE_PAIRED_STRAIGHT_QUOTES.sub(r"«\1»", s)
        s = _RE_STRAY_QUOTES.sub("", s)

    # 5. Punctuation normalization.
    s = _RE_NON_NUMERIC_COMMA.sub("،", s)
    s = s.replace("?", "؟").replace(";", "؛")

    # 6. Collapse whitespace and trim.
    s = _RE_WHITESPACE.sub(" ", s).strip()

    # 7. Mandatory word-initial vowel hamza repair.
    if repair_initial_hamza:
        s = _RE_MULTI_HAMZA.sub(UEY_HAMZA, s)
        s = _RE_INITIAL_BARE_VOWEL.sub(r"\1" + UEY_HAMZA + r"\2", s)

    return s


def _classify_invalid_char(ch: str) -> str:
    """Classify a disallowed character into a structured rejection reason."""
    cp = ord(ch)
    if (
        (0x0400 <= cp <= 0x052F)
        or (0x2DE0 <= cp <= 0x2DFF)
        or (0xA640 <= cp <= 0xA69F)
    ):
        return "cyrillic"
    if (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x3000 <= cp <= 0x303F)
        or (0xF900 <= cp <= 0xFAFF)
        or (0xFF00 <= cp <= 0xFFEF)
    ):
        return "cjk"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F):
        return "latin"
    if (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    ):
        return "non_uyghur_arabic"
    return "unknown_char"


def validate_uey_transcript(
    text: str,
    allow_digits: bool = True,
    allow_latin: bool = False,
) -> tuple[bool, str]:
    """Validate that ``text`` is a clean canonical UEY (ug-Arab) transcript.

    Returns ``(True, "ok")`` only if ``text`` is non-empty, contains at least
    one canonical UEY letter, and every character belongs to the 33-character
    UEY inventory, allowed punctuation, space, or permitted digits/Latin.
    """
    if not text or not text.strip():
        return False, "empty"

    has_uyghur_letter = False
    n = len(text)

    for idx, ch in enumerate(text):
        if ch in UEY_LETTERS:
            has_uyghur_letter = True
            continue
        if ch == " " or ch in UEY_PUNCTUATION:
            continue
        if ch in _ASCII_DIGITS:
            if allow_digits:
                continue
            return False, "unknown_char"
        if (
            ch == ","
            and allow_digits
            and 0 < idx < n - 1
            and text[idx - 1] in _ASCII_DIGITS
            and text[idx + 1] in _ASCII_DIGITS
        ):
            continue

        reason = _classify_invalid_char(ch)
        if reason == "latin" and allow_latin:
            continue
        return False, reason

    if not has_uyghur_letter:
        return False, "empty"

    return True, "ok"


def is_valid_uey_transcript(
    text: str,
    allow_digits: bool = True,
    allow_latin: bool = False,
) -> bool:
    """Boolean wrapper around :func:`validate_uey_transcript`."""
    ok, _ = validate_uey_transcript(
        text, allow_digits=allow_digits, allow_latin=allow_latin
    )
    return ok
