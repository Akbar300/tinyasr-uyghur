import json
import pathlib
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ITN_MODULE = REPO_ROOT / "web" / "uyghur_itn.js"

NODE_BIN = shutil.which("node")


def _run_itn_cases(cases: list[str]) -> list[str]:
    if not NODE_BIN:
        pytest.skip("node is not installed")
    script = (
        f"import {{ normalizeUyghurItn }} from {json.dumps(ITN_MODULE.as_uri())};\n"
        "const inputs = JSON.parse(process.argv[1]);\n"
        "console.log(JSON.stringify(inputs.map(s => normalizeUyghurItn(s))));\n"
    )
    proc = subprocess.run(
        [NODE_BIN, "--input-type=module", "-e", script, json.dumps(cases, ensure_ascii=False)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_years_and_compound_cardinals():
    cases = [
        ("ئىككى مىڭ يىگىرمە ئالتە", "2026"),
        ("ئىككى مىڭ يىگىرمە ئالتە.", "2026."),
        ("بىر مىڭ توققۇز يۈز توقسان سەككىز", "1998"),
        ("ئون بىر", "11"),
        ("يىگىرمە تۆت", "24"),
        ("ئىككى يۈز ئەللىك", "250"),
        ("ئون بەش مىڭ ئۈچ يۈز", "15300"),
        ("ئىككى مىليون بەش يۈز مىڭ", "2500000"),
    ]
    got = _run_itn_cases([src for src, _ in cases])
    for (src, expected), actual in zip(cases, got):
        assert actual == expected, f"{src!r} -> {actual!r} (expected {expected!r})"


def test_percentages_and_units():
    cases = [
        ("ئەللىك پىرسەنت", "50%"),
        ("ئەللىك پىرسەنت،", "50%،"),
        ("بىر پىرسەنت", "1%"),
        ("نۆل پىرسەنت", "0%"),
        ("يۈز پىرسەنت.", "100%."),
        ("يىگىرمە بەش پىرسەنت ئۆستى.", "25% ئۆستى."),
        ("سائەت ئۈچ", "سائەت 3"),
        ("سائەت بىر", "سائەت 1"),
        ("بەش مىنۇت كۈتۈڭ.", "5 مىنۇت كۈتۈڭ."),
        ("ئۈچ دوللار", "3 دوللار"),
        ("بىر كىلومېتىر", "1 كىلومېتىر"),
    ]
    got = _run_itn_cases([src for src, _ in cases])
    for (src, expected), actual in zip(cases, got):
        assert actual == expected, f"{src!r} -> {actual!r} (expected {expected!r})"


def test_ordinals():
    cases = [
        ("يىگىرمە بىرىنچى ئەسىر", "21-ئەسىر"),
        ("ئىككى مىڭ يىگىرمە ئالتىنچى يىلى", "2026-يىلى"),
        ("بىرىنچى دەرس", "1-دەرس"),
        ("ئۈچىنچى بەت", "3-بەت"),
        # Standalone prose ordinal without numeric cue stays untouched:
        ("ئۇ بىرىنچى بولدى.", "ئۇ بىرىنچى بولدى."),
    ]
    got = _run_itn_cases([src for src, _ in cases])
    for (src, expected), actual in zip(cases, got):
        assert actual == expected, f"{src!r} -> {actual!r} (expected {expected!r})"


def test_prose_safety_never_corrupts_ordinary_words():
    cases = [
        # Standalone "بىر" meaning "a/one" in prose must remain text
        ("مەن بىر ئوقۇغۇچى.", "مەن بىر ئوقۇغۇچى."),
        ("بىر كۈنى ئۇ كەلدى.", "بىر كۈنى ئۇ كەلدى."),
        ("بىر كىتاب ئوقۇدۇم.", "بىر كىتاب ئوقۇدۇم."),
        # Standalone "يۈز" meaning "face" must remain text
        ("يۈز يۇيۇش كېرەك.", "يۈز يۇيۇش كېرەك."),
        # Adjacent unrelated units must NOT sum (e.g. "بىر ئىككى" != "3")
        ("بىر ئىككى ئۈچ", "بىر ئىككى ئۈچ"),
    ]
    got = _run_itn_cases([src for src, _ in cases])
    for (src, expected), actual in zip(cases, got):
        assert actual == expected, f"{src!r} -> {actual!r} (expected {expected!r})"


def test_punctuation_and_guillemet_spacing_and_newlines():
    cases = [
        ("ياخشىمۇسىز ؟", "ياخشىمۇسىز؟"),
        ("مەن ، سەن ، ئۇ .", "مەن، سەن، ئۇ."),
        ("« ئانا تىل »", "«ئانا تىل»"),
        ("سالام،ياخشىمۇسىز؟قانداق ئەھۋالىڭىز؟", "سالام، ياخشىمۇسىز؟ قانداق ئەھۋالىڭىز؟"),
        ("بىرىنچى قۇر .\n\nئىككى مىڭ يىگىرمە ئالتە .", "بىرىنچى قۇر.\n\n2026."),
    ]
    got = _run_itn_cases([src for src, _ in cases])
    for (src, expected), actual in zip(cases, got):
        assert actual == expected, f"{src!r} -> {actual!r} (expected {expected!r})"
