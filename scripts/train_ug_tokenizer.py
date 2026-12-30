#!/usr/bin/env python3
"""Train a SentencePiece BPE tokenizer for Uyghur (ug-Arab) and validate with TinyASR v5tok."""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import sentencepiece as spm

REPO_ROOT = Path(__file__).resolve().parent.parent
SUPPORT_DIR = REPO_ROOT / "upstream" / "TinyASR" / "train" / "support"

UG_OWN_CHARS = (
    "ئاەبپتجچخدرزژسشغفقكگڭلمنھوۇۆۈۋېىي،؛؟"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

UG_USER_DEFINED_SYMBOLS = [
    ",", ".", "?", "!", ":", "…", "—", "-", '"', "،", "؟", "؛"
]


def _resolve_support_dir(tinyasr_train_dir: Path | None = None) -> Path:
    if tinyasr_train_dir is not None:
        return Path(tinyasr_train_dir).resolve() / "support"
    env_dir = os.environ.get("TINYASR_TRAIN_DIR")
    if env_dir:
        return Path(env_dir).resolve() / "support"
    colab_dir = Path("/content/TinyASR/train/support")
    if colab_dir.exists():
        return colab_dir
    return SUPPORT_DIR


def _open_manifest_lines(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _extract_manifest_text(row: dict[str, Any]) -> str:
    if row.get("text"):
        return str(row["text"]).strip()
    sups = row.get("supervisions")
    if isinstance(sups, list) and sups:
        return " ".join(str(s.get("text", "")).strip() for s in sups if s.get("text")).strip()
    return ""


def _collect_lines(text_path: Path | None, manifests: list[Path] | None) -> list[str]:
    lines: list[str] = []
    if text_path is not None:
        for line in Path(text_path).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                lines.append(s)
    if manifests:
        for m in manifests:
            with _open_manifest_lines(Path(m)) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    s = _extract_manifest_text(row)
                    if s:
                        lines.append(s)
    return lines


def train_ug_tokenizer(
    tok_dir: Path,
    text_path: Path | None = None,
    manifests: list[Path] | None = None,
    eval_manifests: list[Path] | None = None,
    tinyasr_train_dir: Path | None = None,
    size: int = 1024,
    lang: str = "ug",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train SentencePiece BPE for Uyghur and verify 0 <unk> in both SP and v5tok."""
    tok_dir = Path(tok_dir).resolve()
    lang_dir = tok_dir / lang
    model_file = lang_dir / "tokenizer.model"

    if model_file.exists() and not overwrite:
        raise FileExistsError(
            f"Tokenizer already exists at {model_file}; pass --overwrite to replace it"
        )

    lines = _collect_lines(text_path, manifests)
    if not lines:
        raise ValueError("No non-empty training transcripts provided")

    lang_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        for line in lines:
            tf.write(line + "\n")
        tmp_text = Path(tf.name)

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_text),
            model_prefix=str(lang_dir / "tokenizer"),
            vocab_size=size,
            model_type="bpe",
            character_coverage=1.0,
            user_defined_symbols=UG_USER_DEFINED_SYMBOLS,
            normalization_rule_name="identity",
            byte_fallback=False,
            split_digits=True,
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
            max_sentence_length=4096,
        )
    finally:
        if tmp_text.exists():
            tmp_text.unlink()

    # Write own.json
    own_path = tok_dir / "own.json"
    own_path.write_text(
        json.dumps({lang: UG_OWN_CHARS}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Verify with raw SentencePieceProcessor
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    sp_unk = 0
    sp_total = 0
    num_words = 0
    num_chars = 0
    for line in lines:
        ids = sp.encode(line)
        sp_unk += ids.count(sp.unk_id())
        sp_total += len(ids)
        num_words += len(line.split())
        num_chars += len(line)

    if sp_unk > 0:
        raise RuntimeError(f"SentencePiece verification failed: {sp_unk}/{sp_total} <unk> tokens")

    # Verify with upstream v5tok.py
    support_dir = _resolve_support_dir(tinyasr_train_dir)
    if str(support_dir) not in sys.path:
        sys.path.insert(0, str(support_dir))
    os.environ["V5_LANGS"] = lang
    os.environ["V5_OWN_PIECES"] = lang
    os.environ["V5_TOK_SIZE"] = str(size)
    os.environ["V5_TOK_ALIAS"] = ""
    import v5tok

    importlib.reload(v5tok)
    tok = v5tok.Tokenizer(str(tok_dir))

    expected_vocab = 32 + size
    if tok.vocab_size != expected_vocab:
        raise RuntimeError(f"v5tok vocab_size mismatch: got {tok.vocab_size}, expected {expected_vocab}")

    v5_unk = 0
    v5_total = 0
    for line in lines:
        ids = tok.encode(line, lang)
        v5_unk += ids.count(2)
        v5_total += len(ids)

    if v5_unk > 0:
        raise RuntimeError(f"v5tok verification failed: {v5_unk}/{v5_total} <unk> (id=2) tokens")

    # Save tokens.json
    tokens_path = tok_dir / "tokens.json"
    tokens_path.write_text(
        json.dumps(list(tok.pieces), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Punctuation ID mapping
    punct_check = ["،", "؟", "؛", ",", ".", "?", "!", ":", "-", "«", "»"]
    punct_ids: dict[str, dict[str, int]] = {}
    for sym in punct_check:
        sp_id = int(sp.piece_to_id(sym))
        v5_encoded = tok.encode(sym, lang)
        punct_ids[sym] = {
            "sp_id": sp_id,
            "v5_ids": [int(x) for x in v5_encoded],
        }

    report: dict[str, Any] = {
        "lang": lang,
        "size": size,
        "vocab_size": tok.vocab_size,
        "num_lines": len(lines),
        "num_words": num_words,
        "num_chars": num_chars,
        "sp_total_tokens": sp_total,
        "sp_unk_count": sp_unk,
        "v5_total_tokens": v5_total,
        "v5_unk_count": v5_unk,
        "tokens_per_word": round(v5_total / max(num_words, 1), 4),
        "tokens_per_char": round(v5_total / max(num_chars, 1), 4),
        "punctuation_ids": punct_ids,
    }
    if eval_manifests:
        eval_lines = _collect_lines(None, eval_manifests)
        eval_sp_unk = 0
        eval_sp_total = 0
        eval_v5_unk = 0
        eval_v5_total = 0
        eval_words = 0
        eval_chars = 0
        for line in eval_lines:
            sp_ids = sp.encode(line)
            eval_sp_unk += sp_ids.count(sp.unk_id())
            eval_sp_total += len(sp_ids)
            v5_ids = tok.encode(line, lang)
            eval_v5_unk += v5_ids.count(2)
            eval_v5_total += len(v5_ids)
            eval_words += len(line.split())
            eval_chars += len(line)
        report["eval"] = {
            "num_lines": len(eval_lines),
            "num_words": eval_words,
            "num_chars": eval_chars,
            "sp_total_tokens": eval_sp_total,
            "sp_unk_count": eval_sp_unk,
            "v5_total_tokens": eval_v5_total,
            "v5_unk_count": eval_v5_unk,
            "v5_unk_rate": round(eval_v5_unk / max(eval_v5_total, 1), 6),
            "tokens_per_word": round(eval_v5_total / max(eval_words, 1), 4),
            "tokens_per_char": round(eval_v5_total / max(eval_chars, 1), 4),
        }
    report_path = tok_dir / "tokenizer_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", type=Path, default=None, help="Training-only UTF-8 text, one transcript per line")
    p.add_argument(
        "--manifests",
        "--train-manifests",
        dest="manifests",
        type=Path,
        nargs="*",
        default=None,
        help="Training JSONL or Lhotse CutSet .jsonl.gz manifest(s)",
    )
    p.add_argument(
        "--eval-manifests",
        type=Path,
        nargs="*",
        default=None,
        help="Held-out dev/test JSONL(.gz) manifest(s) for <unk> and fertility evaluation only",
    )
    p.add_argument(
        "--tok-dir",
        "--out-dir",
        dest="tok_dir",
        type=Path,
        required=True,
        help="Output tokenizer directory (creates <tok-dir>/<lang>/)",
    )
    p.add_argument(
        "--tinyasr-train-dir",
        type=Path,
        default=None,
        help="Optional path to TelegramMessenger/TinyASR/train (defaults to $TINYASR_TRAIN_DIR, /content/TinyASR/train, or upstream/TinyASR/train)",
    )
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--lang", default="ug")
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    if args.text is None and not args.manifests:
        p.error("Provide --text and/or --manifests (--train-manifests)")

    report = train_ug_tokenizer(
        tok_dir=args.tok_dir,
        text_path=args.text,
        manifests=args.manifests,
        eval_manifests=args.eval_manifests,
        tinyasr_train_dir=args.tinyasr_train_dir,
        size=args.size,
        lang=args.lang,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
