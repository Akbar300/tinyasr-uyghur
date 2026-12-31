#!/usr/bin/env python3
"""Surgical warm-start checkpoint builder: reshape donor Zapformer v10 (e.g. kk-ky) for Uyghur (ug)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_state_numpy(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return {k: np.array(v) for k, v in load_file(str(path)).items()}
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    out: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        out[k] = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return out


def _save_state(state: dict[str, np.ndarray], output: Path, step: int = 0) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".safetensors":
        from safetensors.numpy import save_file

        save_file({k: np.ascontiguousarray(v) for k, v in state.items()}, str(output))
        return
    import torch

    pt_state = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()}
    torch.save(
        {
            "model": pt_state,
            "batch_idx_train": int(step),
            "cur_epoch": 1,
            "best_train_epoch": 1,
            "best_valid_epoch": 1,
            "best_train_loss": float("inf"),
            "best_valid_loss": float("inf"),
        },
        str(output),
    )


def prepare_init_ckpt(
    donor_path: Path,
    output_path: Path,
    donor_vocab: int = 3104,
    tok_size: int = 1024,
    shared_size: int = 32,
    donor_lang_rows: list[int] | None = None,
    seed: int = 42,
    step: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Surgically reshape a donor Zapformer v10 checkpoint to target_vocab = shared_size + tok_size."""
    donor_path = Path(donor_path).resolve()
    output_path = Path(output_path).resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite")

    if donor_lang_rows is None:
        donor_lang_rows = [0, 1]
    if not donor_lang_rows:
        raise ValueError("donor_lang_rows must be non-empty")

    target_vocab = shared_size + tok_size
    if target_vocab <= shared_size or donor_vocab <= shared_size:
        raise ValueError("Vocab sizes must exceed shared_size")

    donor_sd = _load_state_numpy(donor_path)
    rng = np.random.default_rng(seed)

    new_sd: dict[str, np.ndarray] = {}
    copied_tensors: list[str] = []
    reshaped_vocab_tensors: dict[str, dict[str, Any]] = {}
    mapped_lang_tensors: list[str] = []

    for k, arr in donor_sd.items():
        if arr.shape == (1,) and k.rsplit(".", 1)[-1] in {
            "ballast_frames",
            "ballast_rms",
            "eps",
            "g",
            "offset",
            "scale",
        }:
            arr = arr.reshape(())
        if k in ("lang_embed.weight", "lang_dec.weight"):
            arr_f = arr.astype(np.float32, copy=False)
            out = np.zeros_like(arr_f, dtype=np.float32)
            out[0] = np.mean(arr_f[donor_lang_rows], axis=0, dtype=np.float32)
            new_sd[k] = out
            mapped_lang_tensors.append(k)
        elif arr.ndim in (1, 2) and arr.shape[0] == donor_vocab:
            arr_f = arr.astype(np.float32, copy=False)
            out_shape = (target_vocab,) + arr_f.shape[1:]
            out = np.empty(out_shape, dtype=np.float32)
            # Preserve shared rows 0..shared_size verbatim
            out[:shared_size] = arr_f[:shared_size]
            donor_tail = arr_f[shared_size:]
            if arr_f.ndim == 2:
                raw_std = float(np.std(donor_tail))
                clamped_std = float(np.clip(raw_std, 0.01, 0.10))
                out[shared_size:] = rng.normal(
                    loc=0.0,
                    scale=clamped_std,
                    size=(target_vocab - shared_size, arr_f.shape[1]),
                ).astype(np.float32)
                reshaped_vocab_tensors[k] = {
                    "donor_shape": list(arr.shape),
                    "target_shape": list(out.shape),
                    "donor_tail_std": round(raw_std, 6),
                    "init_std": round(clamped_std, 6),
                }
            else:
                bias_mean = float(np.mean(donor_tail))
                out[shared_size:] = bias_mean
                reshaped_vocab_tensors[k] = {
                    "donor_shape": list(arr.shape),
                    "target_shape": list(out.shape),
                    "init_bias_mean": round(bias_mean, 6),
                }
            new_sd[k] = out
        else:
            new_sd[k] = arr.astype(np.float32) if np.issubdtype(arr.dtype, np.floating) else arr.copy()
            copied_tensors.append(k)

    _save_state(new_sd, output_path, step=step)

    provenance = {
        "donor_path": str(donor_path),
        "output_path": str(output_path),
        "donor_vocab": donor_vocab,
        "shared_size": shared_size,
        "tok_size": tok_size,
        "target_vocab": target_vocab,
        "donor_lang_rows": donor_lang_rows,
        "seed": seed,
        "step": step,
        "num_total_tensors": len(new_sd),
        "num_copied_tensors": len(copied_tensors),
        "mapped_lang_tensors": mapped_lang_tensors,
        "reshaped_vocab_tensors": reshaped_vocab_tensors,
    }
    prov_path = Path(f"{output_path}.provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


DONOR_PRESETS: dict[str, dict[str, Any]] = {
    "kk-ky": {"donor_vocab": 3104, "donor_lang_rows": "0,1"},
    "tt-ba": {"donor_vocab": 3104, "donor_lang_rows": "0,1"},
    "tk": {"donor_vocab": 2080, "donor_lang_rows": "0"},
    "uz": {"donor_vocab": 4128, "donor_lang_rows": "1"},
    "fa": {"donor_vocab": 1056, "donor_lang_rows": "0"},
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor", type=Path, required=True, help="Donor .safetensors or .pt checkpoint")
    p.add_argument("--output", type=Path, required=True, help="Output .safetensors or .pt checkpoint")
    p.add_argument(
        "--donor-type",
        choices=sorted(DONOR_PRESETS.keys()),
        default=None,
        help="Optional donor preset setting --donor-vocab and --donor-lang-rows unless explicitly overridden",
    )
    p.add_argument("--donor-vocab", type=int, default=None)
    p.add_argument("--target-vocab", type=int, default=None, help="Optional total target vocab (sets tok_size = target_vocab - shared_size)")
    p.add_argument("--tok-size", type=int, default=1024)
    p.add_argument("--shared-size", type=int, default=32)
    p.add_argument("--donor-lang-rows", default=None, help="Comma-separated donor language rows to average into row 0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)

    preset = DONOR_PRESETS.get(args.donor_type) if args.donor_type else None
    donor_vocab = args.donor_vocab if args.donor_vocab is not None else (preset["donor_vocab"] if preset else 3104)
    donor_lang_rows_str = (
        args.donor_lang_rows
        if args.donor_lang_rows is not None
        else (preset["donor_lang_rows"] if preset else "0,1")
    )
    tok_size = (args.target_vocab - args.shared_size) if args.target_vocab is not None else args.tok_size

    rows = [int(x.strip()) for x in donor_lang_rows_str.split(",") if x.strip()]
    prov = prepare_init_ckpt(
        donor_path=args.donor,
        output_path=args.output,
        donor_vocab=donor_vocab,
        tok_size=tok_size,
        shared_size=args.shared_size,
        donor_lang_rows=rows,
        seed=args.seed,
        step=args.step,
        overwrite=args.overwrite,
    )
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
