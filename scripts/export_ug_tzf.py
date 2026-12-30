#!/usr/bin/env python3
"""Patched TZF7 Zapformer exporter & round-trip verifier (supports .safetensors without PyTorch and .pt with PyTorch)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_TRAIN_DIR = REPO_ROOT / "upstream" / "TinyASR" / "train"


def _resolve_train_dir(tinyasr_train_dir: Path | None = None) -> Path:
    if tinyasr_train_dir is not None:
        return Path(tinyasr_train_dir).resolve()
    env_dir = os.environ.get("TINYASR_TRAIN_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    colab_dir = Path("/content/TinyASR/train")
    if colab_dir.exists():
        return colab_dir
    return UPSTREAM_TRAIN_DIR


def _ensure_train_on_syspath(tinyasr_train_dir: Path | None = None) -> Path:
    train_dir = _resolve_train_dir(tinyasr_train_dir)
    support_dir = train_dir / "support"
    for p in (str(support_dir), str(train_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return train_dir


class _NumpyTensorAdapter:
    """Minimal torch.Tensor-compatible wrapper over np.ndarray for upstream export_tzf_zapformer."""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def dtype(self):
        return self._arr.dtype

    def detach(self) -> "_NumpyTensorAdapter":
        return self

    def float(self) -> "_NumpyTensorAdapter":
        return _NumpyTensorAdapter(self._arr.astype(np.float32, copy=False))

    def cpu(self) -> "_NumpyTensorAdapter":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _unwrap_state_dict(raw_sd: dict[str, Any]) -> dict[str, _NumpyTensorAdapter]:
    """Strip DDP 'module.' prefix and unwrap QAT parametrizations."""
    out: dict[str, _NumpyTensorAdapter] = {}
    for k, v in raw_sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        if hasattr(v, "detach"):
            arr = v.detach().float().cpu().numpy()
        else:
            arr = np.asarray(v, dtype=np.float32)
        out[k] = _NumpyTensorAdapter(arr)
    return out


def load_model_state(ckpt_path: str | Path) -> dict[str, _NumpyTensorAdapter]:
    """Load .safetensors (via safetensors.numpy) or .pt (via lazy torch) into export-ready state dict."""
    path = Path(ckpt_path)
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        raw = load_file(str(path))
        return _unwrap_state_dict(raw)

    import torch

    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    raw = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    return _unwrap_state_dict(raw)


def _compress_gzip_deterministic(src_path: Path, dst_gz_path: Path) -> None:
    dst_gz_path.parent.mkdir(parents=True, exist_ok=True)
    data = src_path.read_bytes()
    with dst_gz_path.open("wb") as f_raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f_raw, compresslevel=9, mtime=0) as gz:
            gz.write(data)


def export_ug_tzf(
    ckpt_path: Path,
    tok_dir: Path,
    out_path: Path,
    langs: list[str] | None = None,
    tok_size: int = 1024,
    own_pieces: str = "",
    tok_alias: str = "",
    use_int8: bool = False,
    use_int4: bool = True,
    keep_uncompressed: bool = False,
    tinyasr_train_dir: Path | None = None,
) -> dict[str, Any]:
    """Export Zapformer checkpoint to TZF7 (.tzf / .tzf.gz) and verify via upstream model_io.read_tzf."""
    _ensure_train_on_syspath(tinyasr_train_dir)
    import model_io

    # Patch missing load_model_state expected by upstream export_tzf_zapformer.py:19
    model_io.load_model_state = load_model_state
    import export_tzf_zapformer

    if langs is None:
        langs = ["ug"]
    own = own_pieces or ",".join(langs)

    out_path = Path(out_path).resolve()
    want_gz = out_path.suffix == ".gz"
    tzf_path = out_path.with_suffix("") if want_gz else out_path
    gz_path = out_path if want_gz else Path(f"{out_path}.gz")

    export_tzf_zapformer.export_zap(
        ckpt_path=str(Path(ckpt_path).resolve()),
        tok_dir=str(Path(tok_dir).resolve()),
        out_path=str(tzf_path),
        langs=langs,
        tok_size=tok_size,
        own_pieces=own,
        tok_alias=tok_alias,
        use_int8=use_int8,
        use_int4=use_int4,
    )

    _compress_gzip_deterministic(tzf_path, gz_path)
    tzf_bytes = tzf_path.stat().st_size
    gz_bytes = gz_path.stat().st_size

    if want_gz and not keep_uncompressed and tzf_path.exists():
        tzf_path.unlink()

    verify_target = gz_path if gz_path.exists() else tzf_path
    meta, state = model_io.read_tzf(verify_target)

    if meta["format"] != "TZF7":
        raise AssertionError(f"Expected TZF7 format, got {meta['format']}")
    if meta["runtime_config"].get("arch") != 1:
        raise AssertionError(f"Expected runtime_config.arch == 1, got {meta['runtime_config'].get('arch')}")
    if meta["text_config"].get("lang.0") != langs[0]:
        raise AssertionError(f"Expected text_config['lang.0'] == {langs[0]!r}, got {meta['text_config'].get('lang.0')!r}")
    if not tok_alias:
        expected_tokens = 32 + tok_size * len(langs)
        if len(meta["tokens"]) != expected_tokens:
            raise AssertionError(f"Expected {expected_tokens} tokens, got {len(meta['tokens'])}")

    for k, arr in state.items():
        if not np.isfinite(arr).all():
            raise AssertionError(f"Non-finite values in exported tensor: {k}")

    storage_counts = Counter()
    for info in meta["tensor_storage"].values():
        if info["kind"] == "float32":
            storage_counts["float32"] += 1
        else:
            storage_counts[f"int{info['bits']}_g{info['group']}"] += 1

    return {
        "verified_path": str(verify_target),
        "format": meta["format"],
        "runtime_config": meta["runtime_config"],
        "text_config": meta["text_config"],
        "num_tokens": len(meta["tokens"]),
        "num_tensors": len(state),
        "storage_breakdown": dict(storage_counts),
        "tzf_bytes": tzf_bytes,
        "gz_bytes": gz_bytes,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", type=Path, nargs="?", default=None, help="Path to .pt or .safetensors checkpoint")
    ap.add_argument("tok_dir", type=Path, nargs="?", default=None, help="Tokenizer directory")
    ap.add_argument("out", type=Path, nargs="?", default=None, help="Output .tzf or .tzf.gz path")
    ap.add_argument("--checkpoint", "--ckpt", dest="ckpt_flag", type=Path, default=None, help="Path to .pt or .safetensors checkpoint")
    ap.add_argument("--tok-dir", dest="tok_dir_flag", type=Path, default=None, help="Tokenizer directory")
    ap.add_argument("--output", "--out", dest="out_flag", type=Path, default=None, help="Output .tzf or .tzf.gz path")
    ap.add_argument(
        "--tinyasr-train-dir",
        type=Path,
        default=None,
        help="Optional path to TelegramMessenger/TinyASR/train (defaults to $TINYASR_TRAIN_DIR, /content/TinyASR/train, or upstream/TinyASR/train)",
    )
    ap.add_argument("--langs", default="ug", help="Comma-separated language codes")
    ap.add_argument("--tok-size", type=int, default=1024)
    ap.add_argument("--own-pieces", default="")
    ap.add_argument("--tok-alias", default="")
    ap.add_argument("--int8", type=int, default=0)
    ap.add_argument("--int4", type=int, default=1)
    ap.add_argument("--keep-uncompressed", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)

    ckpt_path = args.ckpt_flag or args.ckpt
    tok_dir = args.tok_dir_flag or args.tok_dir
    out_path = args.out_flag or args.out
    if ckpt_path is None or tok_dir is None or out_path is None:
        ap.error("Provide checkpoint, tok_dir, and out (either positionally or via --checkpoint, --tok-dir, --output)")

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    report = export_ug_tzf(
        ckpt_path=ckpt_path,
        tok_dir=tok_dir,
        out_path=out_path,
        langs=langs,
        tok_size=args.tok_size,
        own_pieces=args.own_pieces,
        tok_alias=args.tok_alias,
        use_int8=bool(args.int8),
        use_int4=bool(args.int4),
        keep_uncompressed=args.keep_uncompressed,
        tinyasr_train_dir=args.tinyasr_train_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
