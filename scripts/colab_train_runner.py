#!/usr/bin/env python3
"""Multi-session Colab L4 auto-resume launcher for TinyASR Zapformer v10.

Bypasses ``upstream/TinyASR/train/run.py:88``'s fatal empty-directory guard so
training and QAT can seamlessly auto-resume across Colab disconnects while
preserving full optimizer (ScaledAdam), scheduler (Eden), model_avg, and
GradScaler state via ``zapformer_v10/train.py:load_checkpoint_if_available()``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_DIR = REPO_ROOT / "upstream" / "TinyASR" / "train"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "zapformer_ug_c6.json"
DEFAULT_QAT_SCHEME = "all=4g64,join=8,dec=8,embed=8"

CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)\.pt$")


def find_latest_checkpoint(exp_dir: Path) -> tuple[int, Path] | None:
    """Return ``(step, path)`` for the highest valid ``checkpoint-<N>.pt`` in ``exp_dir``.

    Ignores step ``0`` and zero-byte/corrupt files. Returns ``None`` if no valid
    checkpoint exists.
    """
    if not exp_dir.exists() or not exp_dir.is_dir():
        return None
    best_step = 0
    best_path: Path | None = None
    for entry in exp_dir.iterdir():
        if not entry.is_file():
            continue
        match = CHECKPOINT_RE.match(entry.name)
        if not match:
            continue
        step = int(match.group(1))
        if step <= 0:
            continue
        try:
            if entry.stat().st_size <= 0:
                continue
        except OSError:
            continue
        if step > best_step:
            best_step = step
            best_path = entry
    if best_path is None:
        return None
    return best_step, best_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Auto-resuming Colab L4 launcher for TinyASR Zapformer v10 "
            "(supports fresh start, mid-run auto-resume, completed-run skip, and QAT)."
        )
    )
    p.add_argument(
        "--tinyasr-train-dir",
        type=Path,
        default=DEFAULT_TRAIN_DIR,
        help="Path to TelegramMessenger/TinyASR/train directory.",
    )
    p.add_argument(
        "--training-root",
        type=Path,
        default=None,
        help="Optional TinyASR support directory (defaults to <tinyasr-train-dir>/support).",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Recipe JSON config (default: configs/zapformer_ug_c6.json).",
    )
    p.add_argument(
        "--exp-dir",
        type=Path,
        required=True,
        help="Experiment directory (e.g. /content/drive/MyDrive/tinyasr-uyghur/exp/ug_zap_v10).",
    )
    p.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="Initial checkpoint (.safetensors or .pt) for fresh start, Stage 2, or QAT soup.",
    )
    p.add_argument("--tok-dir", type=Path, required=True, help="Tokenizer directory (containing ug/tokenizer.model and own.json).")
    p.add_argument("--mix", type=Path, required=True, help="Training mix JSON file.")
    p.add_argument("--dev", type=Path, required=True, help="Validation cuts manifest (.jsonl.gz).")
    p.add_argument("--langs", default="ug", help="Comma-separated language list (default: ug).")
    p.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES string (default: 0).")
    p.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="Initial step for Stage 2 or QAT (0 for Stage 1 fresh start).",
    )
    p.add_argument("--end-step", type=int, required=True, help="Target final training step.")
    p.add_argument("--cooldown", type=int, default=2500, help="Cooldown window in steps.")
    p.add_argument("--lr-scale", type=float, default=0.30, help="Value for --v5-lr-scale.")
    p.add_argument(
        "--max-duration",
        type=int,
        default=1000,
        help="Max audio seconds per batch (default: 1000 for Colab L4 24 GB VRAM).",
    )
    p.add_argument("--save-every", type=int, default=500, help="Checkpoint save interval in steps.")
    p.add_argument(
        "--pad-end",
        type=str,
        default="",
        help="Optional --v5-pad-end string, e.g. '0.5,0.2,1.0,/content/noise_wavs'.",
    )
    p.add_argument(
        "--bpe-dropout",
        type=float,
        default=0.0,
        help="Optional SentencePiece BPE dropout for V5_BPE_DROPOUT (default: 0.0).",
    )
    p.add_argument(
        "--v5-distill",
        type=int,
        default=0,
        help="Enable self-distillation to frozen starting checkpoint (0 or 1, default: 0).",
    )
    p.add_argument(
        "--v5-distill-weight",
        type=float,
        default=1.0,
        help="Weight for --v5-distill encoder loss (default: 1.0).",
    )
    p.add_argument(
        "--v5-distill-langs",
        type=str,
        default="",
        help="Comma-separated languages for --v5-distill (defaults to --langs when enabled).",
    )
    p.add_argument("--master-port", type=int, default=12355, help="DDP master port.")
    p.add_argument(
        "--qat",
        action="store_true",
        help="Enable INT4 group-64 QAT mode (all=4g64,join=8,dec=8,embed=8 + V5_FREEZE_DEC_JOIN=1).",
    )
    p.add_argument(
        "--qat-scheme",
        type=str,
        default=DEFAULT_QAT_SCHEME,
        help=f"QAT fake-quant scheme when --qat is set (default: {DEFAULT_QAT_SCHEME}).",
    )
    p.add_argument(
        "--icefall-root",
        type=Path,
        default=None,
        help="Optional path to k2-fsa/icefall checkout if not pip-installed.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned launch metadata and command without modifying disk or executing.",
    )
    return p


def _resolve_optional_path(value: Path | None) -> Path | None:
    if value is None:
        return None
    return value.expanduser().resolve()


def plan_launch(a: argparse.Namespace) -> dict[str, Any]:
    """Compute the exact launch plan, auto-resume state, env, and commands."""
    train_dir = a.tinyasr_train_dir.expanduser().resolve()
    training_root = (
        a.training_root.expanduser().resolve()
        if a.training_root is not None
        else (train_dir / "support").resolve()
    )
    config_path = a.config.expanduser().resolve()
    exp_dir = a.exp_dir.expanduser().resolve()
    tok_dir = a.tok_dir.expanduser().resolve()
    mix_path = a.mix.expanduser().resolve()
    dev_path = a.dev.expanduser().resolve()
    init_ckpt = _resolve_optional_path(a.init_ckpt)
    icefall_root = _resolve_optional_path(a.icefall_root)

    if a.start_step < 0 or a.end_step <= 0:
        raise ValueError("Require --start-step >= 0 and --end-step > 0")
    if a.start_step >= a.end_step:
        raise ValueError(f"Require --start-step ({a.start_step}) < --end-step ({a.end_step})")
    if not (0 < a.cooldown <= (a.end_step - a.start_step)):
        raise ValueError(
            f"Require 0 < --cooldown ({a.cooldown}) <= end_step - start_step ({a.end_step - a.start_step})"
        )
    if a.qat and a.start_step <= 0:
        raise ValueError("--qat mode requires a positive --start-step (e.g. the soup step)")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    recipe_name = str(config["recipe"])
    recipe_dir = train_dir / recipe_name
    train_py = recipe_dir / "train.py"
    ckpt_py = train_dir / "checkpoint.py"

    latest = find_latest_checkpoint(exp_dir)
    latest_step = latest[0] if latest is not None else None
    latest_path = latest[1] if latest is not None else None

    if latest_step is not None and latest_step >= a.end_step:
        return {
            "mode": "qat_complete" if a.qat else "complete",
            "should_skip": True,
            "reason": f"Already reached target step {latest_step} >= {a.end_step}; skipping training.",
            "exp_dir": str(exp_dir),
            "resume_step": latest_step,
            "latest_checkpoint": str(latest_path),
            "end_step": a.end_step,
            "checkpoint_prep_cmd": None,
            "command": None,
            "env": {},
            "cwd": str(train_dir),
        }

    # Base recipe args matching upstream/TinyASR/train/run.py
    train_args: dict[str, Any] = dict(config.get("args", {}))
    train_args.update(
        {
            "world-size": len([g for g in str(a.gpus).split(",") if g.strip()]),
            "master-port": a.master_port,
            "num-epochs": 1,
            "start-epoch": 1,
            "exp-dir": str(exp_dir),
            "v5-tok-dir": str(tok_dir),
            "v5-mix": str(mix_path),
            "v5-valid": str(dev_path),
            "manifest-dir": str(training_root / "data" / "fbank"),
            "v5-max-steps": a.end_step,
            "v5-steps-per-epoch": a.end_step,
            "v5-cooldown": f"{a.end_step - a.cooldown},{a.cooldown},1e-5",
            "v5-lr-scale": a.lr_scale,
            "max-duration": a.max_duration,
            "save-every-n": a.save_every,
            "v5-distill": int(a.v5_distill),
        }
    )
    if int(a.v5_distill):
        train_args["v5-distill-weight"] = float(a.v5_distill_weight)
        train_args["v5-distill-langs"] = str(a.v5_distill_langs).strip() or str(a.langs)
    if a.pad_end:
        train_args["v5-pad-end"] = a.pad_end

    checkpoint_prep_cmd: list[str] | None = None
    mode: str
    resume_step: int

    if a.qat:
        train_args["qat-scheme"] = a.qat_scheme
        if latest_step is not None and latest_step > a.start_step:
            mode = "qat_resume"
            resume_step = latest_step
            train_args["start-batch"] = latest_step
        else:
            mode = "qat_start"
            resume_step = a.start_step
            train_args["start-batch"] = a.start_step
            target_ckpt = exp_dir / f"checkpoint-{a.start_step}.pt"
            if not target_ckpt.is_file():
                if init_ckpt is None:
                    raise ValueError(
                        f"--qat fresh start requires --init-ckpt (soup_fp32.pt) because {target_ckpt} does not exist"
                    )
                checkpoint_prep_cmd = [
                    sys.executable,
                    str(ckpt_py),
                    str(init_ckpt),
                    "--output",
                    str(target_ckpt),
                    "--step",
                    str(a.start_step),
                ]
    else:
        if latest_step is not None and latest_step > a.start_step:
            mode = "resume"
            resume_step = latest_step
            train_args["start-batch"] = latest_step
            train_args.pop("v5-init", None)
        elif a.start_step > 0:
            # Stage 2 or continued stage starting from an existing step checkpoint
            mode = "stage_start"
            resume_step = a.start_step
            train_args["start-batch"] = a.start_step
            train_args.pop("v5-init", None)
            target_ckpt = exp_dir / f"checkpoint-{a.start_step}.pt"
            if not target_ckpt.is_file():
                if init_ckpt is None:
                    raise ValueError(
                        f"Starting at step {a.start_step} requires --init-ckpt when {target_ckpt} is absent"
                    )
                checkpoint_prep_cmd = [
                    sys.executable,
                    str(ckpt_py),
                    str(init_ckpt),
                    "--output",
                    str(target_ckpt),
                    "--step",
                    str(a.start_step),
                ]
        else:
            # Fresh Stage 1 start from step 0
            mode = "fresh_start"
            resume_step = 0
            train_args["start-batch"] = 0
            if init_ckpt is not None:
                init_out = exp_dir / "init.pt"
                train_args["v5-init"] = str(init_out)
                if not init_out.is_file():
                    checkpoint_prep_cmd = [
                        sys.executable,
                        str(ckpt_py),
                        str(init_ckpt),
                        "--output",
                        str(init_out),
                        "--step",
                        "0",
                    ]

    # Environment setup matching upstream/TinyASR/train/run.py
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in config.get("env", {}).items()})
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(a.gpus),
            "TRAINING_ROOT": str(training_root),
            "V5_RECIPE": recipe_name,
            "V5_LANGS": str(a.langs),
            "V5_TOK_DIR": str(tok_dir),
            "V5_TOK_SIZE": str(config.get("tokenizer_size", 1024)),
            "V5_OWN_PIECES": env.get("V5_OWN_PIECES", str(a.langs)),
            "V5_TOK_ALIAS": env.get("V5_TOK_ALIAS", ""),
            "V5_BPE_DROPOUT": str(a.bpe_dropout),
            "LHOTSE_DUR_TOL": "30.0",
            "NCCL_NVLS_ENABLE": "0",
            "OMP_NUM_THREADS": "1",
        }
    )
    if a.qat:
        env["V5_FREEZE_DEC_JOIN"] = "1"

    py_paths = [str(training_root), str(training_root / "tdt")]
    if icefall_root is not None:
        py_paths.insert(0, str(icefall_root))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(py_paths) + (os.pathsep + existing_pp if existing_pp else "")

    command = [sys.executable, str(train_py)]
    for k, v in train_args.items():
        command.extend(["--" + k, str(v)])

    return {
        "mode": mode,
        "should_skip": False,
        "reason": f"Launching mode={mode} from step={resume_step} to end_step={a.end_step}.",
        "exp_dir": str(exp_dir),
        "resume_step": resume_step,
        "latest_checkpoint": str(latest_path) if latest_path is not None else None,
        "end_step": a.end_step,
        "checkpoint_prep_cmd": checkpoint_prep_cmd,
        "command": command,
        "env": {
            k: v
            for k, v in env.items()
            if k.startswith(("V5_", "V9_", "CUDA_", "TRAINING_", "LHOTSE_", "NCCL_", "OMP_"))
            or k == "PYTHONPATH"
        },
        "full_env": env,
        "cwd": str(train_dir),
        "recipe_train_py": str(train_py),
        "training_root": str(training_root),
        "tok_dir": str(tok_dir),
        "mix": str(mix_path),
        "dev": str(dev_path),
    }


def _append_launch_history(exp_dir: Path, plan: dict[str, Any]) -> None:
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": plan["mode"],
        "resume_step": plan["resume_step"],
        "end_step": plan["end_step"],
        "latest_checkpoint": plan["latest_checkpoint"],
        "checkpoint_prep_cmd": plan["checkpoint_prep_cmd"],
        "command": plan["command"],
        "env": plan["env"],
    }
    history_path = exp_dir / "launch_history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_plan(plan: dict[str, Any], *, dry_run: bool = False) -> int:
    if plan["should_skip"]:
        print(plan["reason"], flush=True)
        return 0

    if dry_run:
        summary = {
            k: v
            for k, v in plan.items()
            if k not in {"full_env", "recipe_train_py", "training_root", "tok_dir", "mix", "dev"}
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if plan["checkpoint_prep_cmd"]:
            print("# PREP:", shlex.join(plan["checkpoint_prep_cmd"]), flush=True)
        print("# TRAIN:", shlex.join(plan["command"]), flush=True)
        return 0

    # Verify required dependencies exist before running
    required_paths = [
        Path(plan["recipe_train_py"]),
        Path(plan["tok_dir"]),
        Path(plan["mix"]),
        Path(plan["dev"]),
        Path(plan["training_root"]) / "v5tok.py",
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing training dependency: {path}")

    exp_dir = Path(plan["exp_dir"])
    exp_dir.mkdir(parents=True, exist_ok=True)

    if plan["checkpoint_prep_cmd"]:
        print("Preparing checkpoint:", shlex.join(plan["checkpoint_prep_cmd"]), flush=True)
        # --v5-distill checkpoints pickle the teacher model, so unpickling needs the recipe on PYTHONPATH
        prep_env = dict(plan["full_env"])
        prep_env["PYTHONPATH"] = str(Path(plan["recipe_train_py"]).parent) + os.pathsep + prep_env["PYTHONPATH"]
        subprocess.run(plan["checkpoint_prep_cmd"], check=True, env=prep_env)

    _append_launch_history(exp_dir, plan)
    print("Launching training:", shlex.join(plan["command"]), flush=True)
    subprocess.run(
        plan["command"],
        cwd=plan["cwd"],
        env=plan["full_env"],
        check=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = plan_launch(args)
    except ValueError as exc:
        parser.error(str(exc))
    return run_plan(plan, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
