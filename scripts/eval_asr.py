#!/usr/bin/env python3
"""Dual-metric ASR evaluation and Markdown/JSON report generator for Uyghur (ug-Arab).

Evaluates hypothesis transcripts against reference transcripts and outputs:
1. Normalized (punctuation-stripped) CER & WER
2. Punctuated CER & WER + Punctuation Precision / Recall / F1 (``،``, ``؟``, ``.``)
3. Side-by-side sample table showing Reference (UEY), Hypothesis (UEY), and
   deterministic Strict ULY 2008 (``uey_to_uly(hyp)``).

Optionally executes a compiled ``dkaraush/tinyasr`` CLI binary over the reference
WAVs via ``--tinyasr-cli-cmd`` and caches predictions to ``--hyp-jsonl``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import unicodedata
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Attempt to import canonical uyghur_script package; fall back to compatible
# standalone helpers if run before src/uyghur_script is installed/present.
try:  # pragma: no cover - exercised when src/uyghur_script is present
    from uyghur_script import normalize_uey, uey_to_uly  # type: ignore
except Exception:  # noqa: BLE001
    normalize_uey = None  # type: ignore
    uey_to_uly = None  # type: ignore

try:  # pragma: no cover
    from uyghur_script.metrics import (  # type: ignore
        compute_cer_wer as _pkg_compute_cer_wer,
        compute_punct_f1 as _pkg_compute_punct_f1,
        strip_punct_for_eval as _pkg_strip_punct_for_eval,
    )
except Exception:  # noqa: BLE001
    _pkg_compute_cer_wer = None
    _pkg_compute_punct_f1 = None
    _pkg_strip_punct_for_eval = None


# ---------------------------------------------------------------------------
# Compatible standalone fallbacks (exact Uyghur UEY / ULY 2008 spec)
# ---------------------------------------------------------------------------

_INVISIBLE_RE = re.compile(r"[\u200c\u200d\u200e\u200f\u202a-\u202e\u0640\ufeff]")
_HARAKAT_RE = re.compile(r"[\u064b-\u065f\u0670]")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[\u060c\u061f\u061b.,!?:;—–\-«»\"'()\[\]{}…]")

_UEY_VOWELS = frozenset("اەىېوۇۆۈ")
_UEY_LETTERS = frozenset("اەبپتجچخدرزژسشغفقكگڭلمنھئوۇۆۈۋېىي")

_UEY_TO_ULY_SINGLE: dict[str, str] = {
    "ا": "a",
    "ە": "e",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ج": "j",
    "چ": "ch",
    "خ": "x",
    "د": "d",
    "ر": "r",
    "ز": "z",
    "ژ": "zh",
    "س": "s",
    "ش": "sh",
    "غ": "gh",
    "ف": "f",
    "ق": "q",
    "ك": "k",
    "گ": "g",
    "ڭ": "ng",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ھ": "h",
    "و": "o",
    "ۇ": "u",
    "ۆ": "ö",
    "ۈ": "ü",
    "ۋ": "w",
    "ې": "ë",
    "ى": "i",
    "ي": "y",
    "،": ",",
    "؟": "?",
    "؛": ";",
}

_PUNCT_MARKS = ("،", "؟", ".")


def _fallback_normalize_uey(text: str) -> str:
    s = unicodedata.normalize("NFC", text)
    s = _INVISIBLE_RE.sub("", s)
    s = _HARAKAT_RE.sub("", s)
    # Canonical Uyghur lookalike mappings
    s = s.replace("\u06cc", "\u0649")  # Farsi Yeh -> Uyghur i (ى)
    s = s.replace("\u06a9", "\u0643")  # Keheh -> Kaf (ك)
    s = s.replace("\u06c0", "\u06d5").replace("\u0629", "\u06d5")
    s = s.replace("\u0647", "\u06d5")  # Legacy Heh -> Ae (ە) in basic fallback
    # Normalize ASCII punct to Arabic-script Uyghur punct
    s = s.replace(",", "،").replace("?", "؟").replace(";", "؛")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _fallback_uey_to_uly(text: str) -> str:
    s = _normalize_uey(text)
    out: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        prev_is_letter = i > 0 and s[i - 1] in _UEY_LETTERS

        if ch == "ئ":
            # Drop word-initial hamza; preserve word-medial hiatus as apostrophe
            if prev_is_letter and i + 1 < n and s[i + 1] in _UEY_VOWELS:
                out.append("'")
            i += 1
            continue

        # Strict ULY 2008 digraph disambiguation
        if i + 1 < n:
            nxt = s[i + 1]
            if ch == "ن" and nxt == "گ":
                out.append("n'g")
                i += 2
                continue
            if ch == "ن" and nxt == "غ":
                out.append("n'gh")
                i += 2
                continue
            if ch == "ڭ" and nxt == "ھ":
                out.append("ng'h")
                i += 2
                continue
            if ch == "گ" and nxt == "ھ":
                out.append("g'h")
                i += 2
                continue
            if ch == "س" and nxt == "ھ":
                out.append("s'h")
                i += 2
                continue
            if ch == "ز" and nxt == "ھ":
                out.append("z'h")
                i += 2
                continue

        out.append(_UEY_TO_ULY_SINGLE.get(ch, ch))
        i += 1
    return "".join(out)


def _normalize_uey(text: str) -> str:
    if normalize_uey is not None:
        return normalize_uey(text)
    return _fallback_normalize_uey(text)


def _uey_to_uly(text: str) -> str:
    if uey_to_uly is not None:
        return uey_to_uly(text)
    return _fallback_uey_to_uly(text)


def strip_punct_for_eval(text: str) -> str:
    if _pkg_strip_punct_for_eval is not None:
        return _pkg_strip_punct_for_eval(text)
    s = _normalize_uey(text)
    s = _PUNCT_STRIP_RE.sub(" ", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    if ref == hyp:
        return 0
    m, n = len(ref), len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        r_i = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def compute_cer_wer(
    refs: list[str],
    hyps: list[str],
    *,
    strip_punct: bool = True,
) -> dict[str, float]:
    if _pkg_compute_cer_wer is not None:
        return _pkg_compute_cer_wer(refs, hyps, strip_punct=strip_punct)
    char_edits = 0
    char_total = 0
    word_edits = 0
    word_total = 0
    for r_raw, h_raw in zip(refs, hyps):
        r = strip_punct_for_eval(r_raw) if strip_punct else _WHITESPACE_RE.sub(" ", r_raw).strip()
        h = strip_punct_for_eval(h_raw) if strip_punct else _WHITESPACE_RE.sub(" ", h_raw).strip()
        r_chars = list(r)
        h_chars = list(h)
        char_edits += _levenshtein(r_chars, h_chars)
        char_total += len(r_chars)

        r_words = r.split()
        h_words = h.split()
        word_edits += _levenshtein(r_words, h_words)
        word_total += len(r_words)

    cer = (char_edits / char_total) if char_total > 0 else 0.0
    wer = (word_edits / word_total) if word_total > 0 else 0.0
    return {
        "cer": round(cer, 6),
        "wer": round(wer, 6),
        "char_edits": float(char_edits),
        "char_total": float(char_total),
        "word_edits": float(word_edits),
        "word_total": float(word_total),
    }


def compute_punct_f1(
    refs: list[str],
    hyps: list[str],
    marks: tuple[str, ...] = _PUNCT_MARKS,
) -> dict[str, Any]:
    if _pkg_compute_punct_f1 is not None:
        return _pkg_compute_punct_f1(refs, hyps)

    per_mark: dict[str, dict[str, float]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for mark in marks:
        tp = 0
        fp = 0
        fn = 0
        for r, h in zip(refs, hyps):
            r_cnt = Counter(ch for ch in r if ch == mark)[mark]
            h_cnt = Counter(ch for ch in h if ch == mark)[mark]
            matched = min(r_cnt, h_cnt)
            tp += matched
            fp += h_cnt - matched
            fn += r_cnt - matched
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_mark[mark] = {
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    return {
        "precision": round(micro_p, 6),
        "recall": round(micro_r, 6),
        "f1": round(micro_f1, 6),
        "per_mark": per_mark,
    }


# ---------------------------------------------------------------------------
# Manifest I/O and optional tinyasr CLI runner
# ---------------------------------------------------------------------------

def _open_text_read(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with _open_text_read(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _extract_id(row: dict[str, Any], idx: int) -> str:
    for key in ("id", "utt_id", "cut_id"):
        if key in row and row[key] is not None:
            return str(row[key])
    return f"utt_{idx:06d}"


def _extract_text(row: dict[str, Any]) -> str:
    if "text" in row and row["text"] is not None:
        return str(row["text"])
    # Lhotse Cut format fallback
    sups = row.get("supervisions")
    if isinstance(sups, list) and sups:
        return " ".join(str(s.get("text", "")) for s in sups).strip()
    return ""


def _extract_audio(row: dict[str, Any]) -> str:
    if "audio" in row and row["audio"]:
        return str(row["audio"])
    rec = row.get("recording")
    if isinstance(rec, dict):
        sources = rec.get("sources")
        if isinstance(sources, list) and sources:
            return str(sources[0].get("source", ""))
    return ""


def run_tinyasr_cli(
    ref_rows: list[dict[str, Any]],
    cmd_template: str,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run a compiled ``dkaraush/tinyasr`` CLI template over reference audio files."""
    cached: dict[str, str] = {}
    if cache_path is not None and cache_path.is_file():
        for row in load_jsonl(cache_path):
            cached[_extract_id(row, 0)] = _extract_text(row)

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(ref_rows):
        utt_id = _extract_id(row, idx)
        if utt_id in cached:
            results.append({"id": utt_id, "text": cached[utt_id]})
            continue
        audio_path = _extract_audio(row)
        if not audio_path:
            raise ValueError(f"Reference row {utt_id} has no 'audio' field for --tinyasr-cli-cmd")
        cmd_str = cmd_template.format(audio=shlex.quote(audio_path), id=shlex.quote(utt_id))
        proc = subprocess.run(
            cmd_str,
            shell=True,
            check=True,
            capture_output=True,
            text=True,
        )
        hyp_text = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        results.append({"id": utt_id, "text": hyp_text})

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return results


def run_tinyasr_ffi(
    ref_rows: list[dict[str, Any]],
    *,
    lib_path: Path,
    model_tzf: Path,
    vad_onnx: Path,
    lang: str = "ug",
    mode: str = "streaming_320ms",
    threads: int = 4,
    beam: int = 4,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Decode reference WAVs in-process via ``libtinyasr`` C API, loading the model ONCE."""
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from tinyasr_ffi import TinyAsrFFI

    cached: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.is_file():
        for row in load_jsonl(cache_path):
            cached[_extract_id(row, 0)] = row

    need_decode = any(_extract_id(row, idx) not in cached for idx, row in enumerate(ref_rows))
    results: list[dict[str, Any]] = []

    if not need_decode:
        for idx, row in enumerate(ref_rows):
            utt_id = _extract_id(row, idx)
            results.append(cached[utt_id])
        return results

    use_streaming = mode == "streaming_320ms" or "streaming" in mode.lower()
    with TinyAsrFFI(lib_path, model_tzf, vad_onnx, threads=threads) as ffi:
        for idx, row in enumerate(ref_rows):
            utt_id = _extract_id(row, idx)
            if utt_id in cached:
                results.append(cached[utt_id])
                continue
            audio_path = _extract_audio(row)
            if not audio_path:
                raise ValueError(f"Reference row {utt_id} has no 'audio' field for --libtinyasr")
            if use_streaming:
                out = ffi.transcribe_streaming(audio_path, lang=lang, chunk_samples=5120, beam=beam, low_cpu=1)
            else:
                out = ffi.transcribe_full_context(audio_path, lang=lang, beam=beam)
            results.append(
                {
                    "id": utt_id,
                    "text": out["text"],
                    "rtf": out["rtf"],
                    "elapsed_sec": out["elapsed_sec"],
                    "audio_sec": out["audio_sec"],
                }
            )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return results


def evaluate_predictions(
    ref_rows: list[dict[str, Any]],
    hyp_rows: list[dict[str, Any]],
    *,
    dataset_name: str,
    mode: str,
    max_samples: int = 15,
) -> dict[str, Any]:
    hyp_map = {_extract_id(r, i): _extract_text(r) for i, r in enumerate(hyp_rows)}

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    stripped_refs: list[str] = []
    stripped_hyps: list[str] = []
    samples: list[dict[str, str]] = []
    missing_hyps = 0

    for idx, row in enumerate(ref_rows):
        utt_id = _extract_id(row, idx)
        ref_raw = _extract_text(row)
        if utt_id not in hyp_map:
            missing_hyps += 1
            hyp_raw = ""
        else:
            hyp_raw = hyp_map[utt_id]

        ref_uey = _normalize_uey(ref_raw)
        hyp_uey = _normalize_uey(hyp_raw)
        norm_refs.append(ref_uey)
        norm_hyps.append(hyp_uey)
        stripped_refs.append(strip_punct_for_eval(ref_uey))
        stripped_hyps.append(strip_punct_for_eval(hyp_uey))

        if len(samples) < max_samples:
            samples.append(
                {
                    "id": utt_id,
                    "ref_uey": ref_uey,
                    "hyp_uey": hyp_uey,
                    "hyp_uly_2008": _uey_to_uly(hyp_uey),
                }
            )

    stripped_metrics = compute_cer_wer(stripped_refs, stripped_hyps, strip_punct=True)
    punctuated_metrics = compute_cer_wer(norm_refs, norm_hyps, strip_punct=False)
    punct_f1 = compute_punct_f1(norm_refs, norm_hyps)

    rtfs = [float(r["rtf"]) for r in hyp_rows if isinstance(r.get("rtf"), (int, float))]
    mean_rtf = round(sum(rtfs) / len(rtfs), 6) if rtfs else None

    result: dict[str, Any] = {
        "dataset": dataset_name,
        "mode": mode,
        "num_utterances": len(ref_rows),
        "missing_hypotheses": missing_hyps,
        "normalized_no_punct": stripped_metrics,
        "punctuated": punctuated_metrics,
        "punctuation_f1": punct_f1,
        "samples": samples,
    }
    if mean_rtf is not None:
        result["mean_rtf"] = mean_rtf
    return result


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render_markdown_report(report: dict[str, Any]) -> str:
    np_m = report["normalized_no_punct"]
    p_m = report["punctuated"]
    pf1 = report["punctuation_f1"]

    lines = [
        f"# TinyASR Uyghur Evaluation Report — `{report['dataset']}` (`{report['mode']}`)",
        "",
        f"- **Utterances:** {report['num_utterances']} (missing hypotheses: {report['missing_hypotheses']})",
    ]
    if report.get("mean_rtf") is not None:
        lines.append(f"- **Mean RTF:** `{report['mean_rtf']:.4f}`")
    lines.extend([
        "",
        "## 1. Accuracy Summary",
        "",
        "| Metric Suite | CER (%) | WER (%) |",
        "| :--- | ---: | ---: |",
        f"| **Normalized (Punctuation-Stripped)** | {np_m['cer'] * 100:.2f}% | {np_m['wer'] * 100:.2f}% |",
        f"| **Punctuated (Canonical UEY)** | {p_m['cer'] * 100:.2f}% | {p_m['wer'] * 100:.2f}% |",
        "",
        "## 2. Punctuation Metrics (`،`, `؟`, `.`)",
        "",
        "| Mark | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: |",
        f"| **Micro Overall** | {pf1['precision'] * 100:.2f}% | {pf1['recall'] * 100:.2f}% | {pf1['f1'] * 100:.2f}% |",
    ])
    for mark, stats in pf1.get("per_mark", {}).items():
        lines.append(
            f"| `{mark}` | {stats['precision'] * 100:.2f}% | {stats['recall'] * 100:.2f}% | {stats['f1'] * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Sample Predictions (UEY + Deterministic Strict ULY 2008)",
            "",
            "| ID | Reference (`UEY`) | Hypothesis (`UEY`) | Hypothesis (`Strict ULY 2008`) |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for sample in report.get("samples", []):
        lines.append(
            f"| `{_md_escape(sample['id'])}` "
            f"| {_md_escape(sample['ref_uey'])} "
            f"| {_md_escape(sample['hyp_uey'])} "
            f"| {_md_escape(sample['hyp_uly_2008'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dual-metric Uyghur ASR evaluator (UEY + ULY 2008).")
    p.add_argument("--ref-jsonl", type=Path, required=True, help="Ground-truth manifest JSONL(.gz).")
    p.add_argument("--hyp-jsonl", type=Path, default=None, help="Predictions JSONL(.gz) (or cache path for --libtinyasr / --tinyasr-cli-cmd).")
    p.add_argument(
        "--libtinyasr",
        type=Path,
        default=None,
        help="Path to compiled libtinyasr.so / libtinyasr.dylib for in-process C-API FFI decoding.",
    )
    p.add_argument("--model-tzf", type=Path, default=None, help="Path to .tzf or .tzf.gz model (used with --libtinyasr).")
    p.add_argument("--vad-onnx", type=Path, default=None, help="Path to silero_vad.onnx(.gz) (used with --libtinyasr).")
    p.add_argument("--lang", type=str, default="ug", help="Language code for --libtinyasr (default: ug).")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for --libtinyasr (default: 4).")
    p.add_argument("--beam", type=int, default=4, help="Beam width for full-context mode (default: 4).")
    p.add_argument(
        "--tinyasr-cli-cmd",
        type=str,
        default="",
        help="Optional CLI template to decode WAVs, e.g. 'tinyasr --model ug.tzf.gz --lang ug {audio}'.",
    )
    p.add_argument("--dataset-name", type=str, default="cv28_test", help="Dataset label for report.")
    p.add_argument(
        "--mode",
        type=str,
        default="streaming_320ms",
        help="Decoding mode label (e.g. streaming_320ms, full_context_beam4).",
    )
    p.add_argument("--max-samples", type=int, default=15, help="Max sample rows in Markdown report.")
    p.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path.")
    p.add_argument("--out-md", type=Path, default=None, help="Optional output Markdown report path.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.hyp_jsonl is None and not args.tinyasr_cli_cmd and args.libtinyasr is None:
        parser.error("Provide --hyp-jsonl, --libtinyasr, or --tinyasr-cli-cmd")

    ref_rows = load_jsonl(args.ref_jsonl)
    if args.libtinyasr is not None:
        if args.model_tzf is None or args.vad_onnx is None:
            parser.error("--libtinyasr requires both --model-tzf and --vad-onnx")
        hyp_rows = run_tinyasr_ffi(
            ref_rows,
            lib_path=args.libtinyasr,
            model_tzf=args.model_tzf,
            vad_onnx=args.vad_onnx,
            lang=args.lang,
            mode=args.mode,
            threads=args.threads,
            beam=args.beam,
            cache_path=args.hyp_jsonl,
        )
    elif args.tinyasr_cli_cmd:
        hyp_rows = run_tinyasr_cli(ref_rows, args.tinyasr_cli_cmd, cache_path=args.hyp_jsonl)
    else:
        hyp_rows = load_jsonl(args.hyp_jsonl)

    report = evaluate_predictions(
        ref_rows,
        hyp_rows,
        dataset_name=args.dataset_name,
        mode=args.mode,
        max_samples=args.max_samples,
    )
    md = render_markdown_report(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    print(
        f"[{report['dataset']} | {report['mode']}] "
        f"Stripped CER={report['normalized_no_punct']['cer']*100:.2f}% "
        f"WER={report['normalized_no_punct']['wer']*100:.2f}% | "
        f"Punct CER={report['punctuated']['cer']*100:.2f}% "
        f"WER={report['punctuated']['wer']*100:.2f}% | "
        f"Punct F1={report['punctuation_f1']['f1']*100:.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
