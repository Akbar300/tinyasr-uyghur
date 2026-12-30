"""Comprehensive test suite for uyghur_script (normalize, transliterate, metrics)."""

from __future__ import annotations

import pytest

from uyghur_script import (
    UEY_CONSONANTS,
    UEY_HAMZA,
    UEY_LETTERS,
    UEY_VOWELS,
    compute_cer_wer,
    compute_punct_f1,
    is_valid_uey_transcript,
    normalize_legacy_uly_to_2008,
    normalize_uey,
    strip_punct_for_eval,
    uey_to_uly,
    uly_to_uey,
    validate_uey_transcript,
)


# ---------------------------------------------------------------------------
# 1. Inventory & Canonical Normalization
# ---------------------------------------------------------------------------


def test_uey_inventory_sizes():
    assert UEY_HAMZA == "\u0626"
    assert len(UEY_VOWELS) == 8
    assert len(UEY_CONSONANTS) == 24
    assert len(UEY_LETTERS) == 33
    assert UEY_VOWELS.isdisjoint(UEY_CONSONANTS)


def test_yeh_vs_alef_maksura_vs_e_preserved():
    # ي (U+064A, consonant y) MUST NEVER be mapped to ى (U+0649, vowel i).
    # ې (U+06D0, vowel ë) MUST stay distinct.
    word = "يېڭى"  # yëngi
    norm = normalize_uey(word)
    assert norm == "\u064A\u06D0\u06AD\u0649"
    assert uey_to_uly(norm) == "yëngi"


def test_farsi_yeh_and_keheh_mapped_without_touching_uyghur_yeh():
    # ی (U+06CC) -> ى (U+0649); ک (U+06A9) -> ك (U+0643); ي (U+064A) untouched.
    raw = "\u064A\u0627\u062E\u0634\u06CC \u06A9\u06CC\u062A\u0627\u0628"
    norm = normalize_uey(raw)
    assert norm == "ياخشى كىتاب"
    assert norm[0] == "\u064A"
    assert norm[4] == "\u0649"
    assert norm[6] == "\u0643"


def test_presentation_forms_a_and_b_decomposed():
    # FBAA -> ھ, FEFB -> لا, FBE8 -> ى, FBEC -> ئە, FBF9 -> ئى
    assert normalize_uey("\uFBAA\u0627\u06CB\u0627") == "ھاۋا"
    assert normalize_uey("\uFEFB\u0632\u0649\u0645") == "لازىم"
    assert normalize_uey("\u0628\uFBE8\u0644\u0649\u0645") == "بىلىم"
    assert normalize_uey("\uFBEC\u0644\u06D5\u0645") == "ئەلەم"
    assert normalize_uey("\uFBF9\u0634") == "ئىش"


def test_presentation_forms_heh_overrides():
    # FEE9/FEEA (isolated/final HEH) -> ە ; FEEB/FEEC (initial/medial HEH) -> ھ
    assert normalize_uey("\uFEEB\u06D5\u0645\u0645\uFEEA") == "ھەممە"
    assert normalize_uey("\u0634\uFEEC\u06D5\u0631") == "شھەر"
    assert normalize_uey("\u0626\uFEE9\u0644\uFEE9\u0645") == "ئەلەم"


def test_unambiguous_hamza_heh_mapped_to_ae():
    assert normalize_uey("\u0626\u0647\u0633\u0633\u0627\u0644\u0627\u0645") == "ئەسسالام"


def test_heh_with_yeh_above_and_teh_marbuta_mapped_to_ae():
    assert normalize_uey("ئان\u06C0 مەكت\u0629پ") == "ئانە مەكتەپ"


def test_invisible_noise_and_harakat_stripped():
    raw = "\uFEFF\u200Eس\u0640ال\u064Eام\u200C\u200D دۇ\u064Fنيا\u202B"
    assert normalize_uey(raw) == "سالام دۇنيا"


def test_arabic_and_persian_digits_normalized():
    assert normalize_uey("٢٠٢٦-يىلى ۰۵-ئاي") == "2026-يىلى 05-ئاي"


def test_paired_quotes_converted_to_guillemets_and_stray_stripped():
    # TinyASR v5tok.py reserves ASCII " (U+0022) for <eou>.
    assert normalize_uey('ئۇ "ياخشىمۇسىز؟" دېدى.') == "ئۇ «ياخشىمۇسىز؟» دېدى."
    assert normalize_uey("ئۇ \u201Cسالام\u201D دېدى.") == "ئۇ «سالام» دېدى."
    assert normalize_uey("ئۇ \u201Eسالام\u201C دېدى.") == "ئۇ «سالام» دېدى."
    # Stray unmatched quote is stripped completely.
    cleaned = normalize_uey('بۇ "سىناق')
    assert '"' not in cleaned
    assert cleaned == "بۇ سىناق"


def test_punctuation_and_whitespace_normalization():
    raw = "  ياخشىمۇسىز,   قانداق   ئەھۋالىڭىز?  بىز;  ئوقۇغۇچى.  "
    assert normalize_uey(raw) == "ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟ بىز؛ ئوقۇغۇچى."


def test_numeric_comma_preserved_inside_digits():
    norm = normalize_uey("1,000 ئادەم, يەنە 2,500 كىشى.")
    assert norm == "1,000 ئادەم، يەنە 2,500 كىشى."
    assert validate_uey_transcript(norm) == (True, "ok")


def test_mandatory_initial_hamza_repair_and_dedup():
    assert normalize_uey("ئۇيغۇر") == "ئۇيغۇر"
    assert normalize_uey("ۇيغۇر ايلار ەلەم") == "ئۇيغۇر ئايلار ئەلەم"
    assert normalize_uey("«اۋاز» ۋە قايتا-اۋاز") == "«ئاۋاز» ۋە قايتا-ئاۋاز"
    assert normalize_uey("ئئۇيغۇر") == "ئۇيغۇر"


# ---------------------------------------------------------------------------
# 2. Validation Guardrails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟", (True, "ok")),
        ("2026-يىلى «ئۇيغۇر» تىلى.", (True, "ok")),
        ("", (False, "empty")),
        ("   ", (False, "empty")),
        ("، ؟ .", (False, "empty")),
        ("Уйғур тили", (False, "cyrillic")),
        ("سالام 维吾尔语", (False, "cjk")),
        ("سالام Uyghur", (False, "latin")),
        ("مرحبا", (False, "non_uyghur_arabic")),
        ("تەقۋا ه", (False, "non_uyghur_arabic")),
        ("ث ح ذ ص ض ط ظ ع ؤ إ أ آ", (False, "non_uyghur_arabic")),
        ("سالام 😀", (False, "unknown_char")),
    ],
)
def test_validate_uey_transcript(text, expected):
    assert validate_uey_transcript(text) == expected
    assert is_valid_uey_transcript(text) is expected[0]


def test_validate_uey_allow_flags():
    assert validate_uey_transcript("2026 يىل", allow_digits=False) == (
        False,
        "unknown_char",
    )
    assert validate_uey_transcript("2026 يىل", allow_digits=True) == (True, "ok")
    assert validate_uey_transcript("سالام ASR", allow_latin=True) == (True, "ok")
    assert validate_uey_transcript("سالام ASR", allow_latin=False) == (False, "latin")


# ---------------------------------------------------------------------------
# 3. UEY <-> Strict ULY 2008 Transliteration & Bijection
# ---------------------------------------------------------------------------


def test_strict_uly_2008_vowels_never_legacy():
    uey = "ئا ئە ئې ئى ئو ئۇ ئۆ ئۈ"
    uly = uey_to_uly(uey)
    assert uly == "a e ë i o u ö ü"
    for forbidden in ("ä", "é", "ǒ"):
        assert forbidden not in uly
    assert uly_to_uey(uly) == uey


def test_legacy_uly_normalization_to_2008():
    legacy = "Yéngi äsirdiki täläp’ler wä bögün’ki éhtiyaj."
    assert (
        normalize_legacy_uly_to_2008(legacy)
        == "Yëngi esirdiki telep'ler we bögün'ki ëhtiyaj."
    )
    # Combining accents (NFD) also normalize cleanly.
    nfd = "ye\u0301ngi"
    assert normalize_legacy_uly_to_2008(nfd) == "yëngi"


@pytest.mark.parametrize(
    "uey,uly",
    [
        ("كۈنگە", "kün'ge"),
        ("باشلانغان", "bashlan'ghan"),
        ("ئۈزگھەن", "üzg'hen"),
        ("ئىسھاق", "is'haq"),
        ("مەسھۇر", "mes'hur"),
        ("ئەزھەر", "ez'her"),
        ("بىڭھە", "bing'he"),
        ("يېڭى", "yëngi"),
        ("غەلبە", "ghelbe"),
        ("شەھەر", "sheher"),
        ("ژۇرنال", "zhurnal"),
        ("چاي", "chay"),
    ],
)
def test_digraph_disambiguation_roundtrip(uey, uly):
    assert uey_to_uly(uey) == uly
    assert uly_to_uey(uly) == uey


@pytest.mark.parametrize(
    "uey,uly",
    [
        ("سائەت", "sa'et"),
        ("ئائىلە", "a'ile"),
        ("مەسئۇل", "mes'ul"),
        ("قەتئىي", "qet'iy"),
        ("سۈرئەت", "sür'et"),
        ("ئاسارئەتىقىلەر", "asar'etiqiler"),
    ],
)
def test_hiatus_words_roundtrip(uey, uly):
    assert uey_to_uly(uey) == uly
    assert uly_to_uey(uly) == uey


@pytest.mark.parametrize(
    "uey",
    [
        "بۈگۈن ھاۋا ناھايىتى ياخشى، بىز مەكتەپكە بارىمىز.",
        "ئۇيغۇر تىلىنى قوغداش ۋە تەرەققىي قىلدۇرۇش ھەر بىر كىشىنىڭ مەسئۇلىيىتى.",
        "ئاسارئەتىقىلەرنى كۆرۈش ئۈچۈن مۇزېيغا باردۇق، قانداق ئويلايسىز؟",
        "ئىسھاق بىلەن ئەزھەر سائەت ئوندا كۈنگە قاراپ يولغا چىقتى.",
        "بۇ خىزمەت قەتئىي سۈرئەت ۋە ئائىلە قوللىشىنى تەلەپ قىلىدۇ!",
        "ئۇ «ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟» دەپ سورىدى؛ بىز كۈلدۇق.",
    ],
)
def test_full_sentence_bijection(uey):
    uly = uey_to_uly(uey)
    recovered = uly_to_uey(uly)
    assert recovered == normalize_uey(uey)


def test_uly_to_uey_handles_uppercase_and_legacy_forms():
    assert uly_to_uey("Yéngi A’ilä, Qät’iy!") == "يېڭى ئائىلە، قەتئىي!"


def test_triple_cluster_n_g_h_roundtrip():
    uey = "ئانگھە"
    uly = uey_to_uly(uey)
    assert uly == "an'g'he"
    assert uly_to_uey(uly) == uey


# ---------------------------------------------------------------------------
# 4. ASR Metrics (CER, WER, Punctuation F1)
# ---------------------------------------------------------------------------


def test_strip_punct_for_eval():
    s = "«ياخشىمۇسىز»، قانداق ئەھۋالىڭىز؟ — ياخشى!"
    assert strip_punct_for_eval(s) == "ياخشىمۇسىز قانداق ئەھۋالىڭىز ياخشى"


def test_cer_wer_exact_match():
    refs = ["ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟", "بۈگۈن ھاۋا ياخشى."]
    hyps = ["ياخشىمۇسىز قانداق ئەھۋالىڭىز", "بۈگۈن ھاۋا ياخشى"]
    res = compute_cer_wer(refs, hyps, strip_punct=True)
    assert res["cer"] == 0.0
    assert res["wer"] == 0.0
    assert res["char_edits"] == 0
    assert res["word_edits"] == 0
    assert res["num_utterances"] == 2


def test_cer_wer_with_punct_kept():
    res = compute_cer_wer(["سالام، دۇنيا."], ["سالام دۇنيا"], strip_punct=False)
    assert res["char_deletions"] == 2
    assert res["cer"] == pytest.approx(2 / len("سالام، دۇنيا."))
    assert res["wer"] == 1.0  # both tokens differ when punctuation is attached


def test_cer_wer_substitutions_insertions_deletions():
    refs = ["بىر ئىككى ئۈچ"]
    hyps = ["بىر تۆت ئۈچ بەش"]  # 1 sub (ئىككى->تۆت), 1 ins (بەش)
    res = compute_cer_wer(refs, hyps)
    assert res["word_substitutions"] == 1
    assert res["word_insertions"] == 1
    assert res["word_deletions"] == 0
    assert res["word_ref_total"] == 3
    assert res["wer"] == pytest.approx(2 / 3)


def test_cer_wer_empty_reference_edge_cases():
    assert compute_cer_wer([""], [""])["cer"] == 0.0
    assert compute_cer_wer([""], [""])["wer"] == 0.0
    assert compute_cer_wer([""], ["سالام"])["cer"] == 1.0
    assert compute_cer_wer([""], ["سالام"])["wer"] == 1.0


def test_cer_wer_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_cer_wer(["سالام"], ["سالام", "دۇنيا"])


def test_punct_f1_perfect_score():
    refs = ["ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟", "بۈگۈن ھاۋا ياخشى."]
    hyps = ["ياخشىمۇسىز، قانداق ئەھۋالىڭىز؟", "بۈگۈن ھاۋا ياخشى."]
    res = compute_punct_f1(refs, hyps)
    assert res["micro"]["f1"] == 1.0
    assert res["macro_f1"] == 1.0
    for mark in ("،", "؟", "."):
        assert res["per_mark"][mark]["f1"] == 1.0


def test_punct_f1_missing_and_spurious_marks():
    # Ref has 1 comma and 1 period. Hyp drops comma, keeps period, adds spurious question mark.
    refs = ["بۈگۈن، ھاۋا ياخشى."]
    hyps = ["بۈگۈن ھاۋا؟ ياخشى."]
    res = compute_punct_f1(refs, hyps)
    assert res["per_mark"]["،"]["fn"] == 1
    assert res["per_mark"]["،"]["f1"] == 0.0
    assert res["per_mark"]["؟"]["fp"] == 1
    assert res["per_mark"]["؟"]["f1"] == 0.0
    assert res["per_mark"]["."]["tp"] == 1
    assert res["per_mark"]["."]["f1"] == 1.0
    # Micro: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    assert res["micro"]["f1"] == pytest.approx(0.5)
    assert res["macro_f1"] == pytest.approx(1 / 3)


def test_punct_f1_handles_word_insertion_alignment():
    # Even when hyp inserts an extra word, aligned punctuation on matching words scores cleanly.
    refs = ["ياخشىمۇسىز، بۈگۈن ھاۋا ياخشى."]
    hyps = ["ياخشىمۇسىز، بۈگۈن بەك ھاۋا ياخشى."]
    res = compute_punct_f1(refs, hyps)
    assert res["per_mark"]["،"]["tp"] == 1
    assert res["per_mark"]["."]["tp"] == 1
    assert res["micro"]["f1"] == 1.0
    assert res["macro_f1"] == 1.0
