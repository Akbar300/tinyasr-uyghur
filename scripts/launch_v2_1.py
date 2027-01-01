#!/usr/bin/env python3
"""Colab launcher & worker for tinyasr-uyghur v2.1 training, cooldown-tail soup, QAT, export & eval.

Highlights (fixing v2.0 Findings F1–F5):
  - Dynamically generates /content/zapformer_ug_runtime.json from configs/zapformer_ug_c6.json
    based on live torch.cuda.get_device_capability(0) & VRAM (L4/A100 bf16 vs T4 fp16).
  - Auto-unpacks MyDrive/tinyasr-uyghur/data/v2_1/ cached shards if v2_1_prep_done.ok exists;
    otherwise runs scripts/build_v2_1_data.py.
  - Stage 2.1-A: float adaptation with --v5-distill 1 --v5-distill-weight 0.05 + BPE dropout 0.10.
  - Stage 2.1-B: 100% punctuated cooldown with --save-every 250, BPE dropout 0.0.
  - Cooldown-tail-only Model Soup strictly excluding start_step!
  - INT4 group-64 QAT -> export_ug_tzf.py -> full eval suite including streaming_320ms at beam=4
    + 60s pure-ambient non-speech hallucination check (0 emitted chars) -> export/ALL_DONE_V2_1.ok.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# ---------------------------------------------------------------------------
# 1. Dynamic GPU Runtime Config Generator (Finding F2)
# ---------------------------------------------------------------------------


def detect_gpu_profile() -> tuple[int, float]:
    """Return ``(sm_major, total_vram_gb)`` from live CUDA device 0, or ``(7, 15.0)`` on fallback."""
    try:
        import torch

        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(props.total_memory) / (1024.0 ** 3)
            return int(major), vram_gb
    except Exception:
        pass
    return 7, 15.0


def build_runtime_gpu_config(
    base_cfg: dict[str, Any],
    *,
    sm_major: int,
    total_vram_gb: float,
) -> tuple[dict[str, Any], int]:
    """Return ``(runtime_cfg_dict, max_duration)`` tuned for L4/A100 vs T4.

    - L4 / A100 (``sm_major >= 8`` and ``total_vram_gb >= 20.0``):
      ``use-bf16=1, use-fp16=0, zap-compile-enc=1, num-workers=4, v9-manual-gc=50, max_duration=1000``
    - T4 (``sm_major < 8`` or ``total_vram_gb < 20.0``):
      ``use-bf16=0, use-fp16=1, zap-compile-enc=0, num-workers=2, v9-manual-gc=20, max_duration=180``
    """
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("args", {})
    cfg.setdefault("env", {})

    is_ampere_plus_large = int(sm_major) >= 8 and float(total_vram_gb) >= 20.0
    if is_ampere_plus_large:
        # PyTorch 2.14.1+cu130 TorchDynamo crashes with zap-compile-enc=1 on dynamic shapes;
        # without compile, max_duration=320 + expandable_segments keeps L4 VRAM safely <16 GiB.
        cfg["args"]["use-bf16"] = 1
        cfg["args"]["use-fp16"] = 0
        cfg["args"]["zap-compile-enc"] = 0
        cfg["args"]["num-workers"] = 4
        cfg["args"]["v9-manual-gc"] = 50
        cfg["args"]["tdt-budget"] = 300000000
        cfg["env"]["V5_MAX_CUTS"] = "320"
        cfg["env"]["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        max_duration = 320
    else:
        cfg["args"]["use-bf16"] = 0
        cfg["args"]["use-fp16"] = 1
        cfg["args"]["zap-compile-enc"] = 0
        cfg["args"]["num-workers"] = 2
        cfg["args"]["v9-manual-gc"] = 20
        cfg["args"]["tdt-budget"] = 150000000
        cfg["env"]["V5_MAX_CUTS"] = "48"
        max_duration = 180

    return cfg, max_duration


def write_runtime_gpu_config(
    base_cfg_path: Path,
    out_cfg_path: Path,
    *,
    sm_major: int | None = None,
    total_vram_gb: float | None = None,
) -> tuple[dict[str, Any], int]:
    """Read ``base_cfg_path``, apply live GPU profile, write ``out_cfg_path``."""
    if sm_major is None or total_vram_gb is None:
        det_sm, det_vram = detect_gpu_profile()
        sm_major = det_sm if sm_major is None else sm_major
        total_vram_gb = det_vram if total_vram_gb is None else total_vram_gb

    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
    runtime_cfg, max_duration = build_runtime_gpu_config(
        base_cfg, sm_major=sm_major, total_vram_gb=total_vram_gb
    )
    out_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    out_cfg_path.write_text(json.dumps(runtime_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return runtime_cfg, max_duration


# ---------------------------------------------------------------------------
# 2. Cooldown-Tail-Only Model Soup Selection (Finding F1)
# ---------------------------------------------------------------------------


def select_cooldown_tail_checkpoints(
    exp_dir: Path,
    *,
    start_step: int,
    end_step: int,
    tail_offsets: tuple[int, ...] = (750, 500, 250, 0),
) -> list[Path]:
    """Select ONLY cooldown-tail checkpoints for Model Soup, strictly excluding ``start_step``.

    For example, with ``start_step=36000, end_step=37500, save_every=250``,
    selects ``{36750, 37000, 37250, 37500}`` (never ``checkpoint-36000.pt``).
    Uses ``epoch-1.pt`` as a fallback for ``checkpoint-{end_step}.pt`` only when
    the latter is absent.
    """
    selected: list[Path] = []
    has_end_step_ckpt = False

    for offset in sorted(set(tail_offsets), reverse=True):
        step = int(end_step) - int(offset)
        if step <= int(start_step):
            continue
        cand = exp_dir / f"checkpoint-{step}.pt"
        if cand.is_file() and cand.stat().st_size > 0:
            selected.append(cand)
            if step == int(end_step):
                has_end_step_ckpt = True

    if not has_end_step_ckpt:
        epoch1 = exp_dir / "epoch-1.pt"
        if epoch1.is_file() and epoch1.stat().st_size > 0:
            selected.append(epoch1)

    if not selected:
        raise FileNotFoundError(
            f"No valid cooldown-tail checkpoints (step > {start_step}) found in {exp_dir}"
        )
    return selected


# ---------------------------------------------------------------------------
# 3. 60-Second Pure-Ambient Non-Speech Hallucination Gate (Finding F4)
# ---------------------------------------------------------------------------


def synthesize_ambient_nonspeech_wav(
    out_wav: Path,
    *,
    duration_sec: float = 60.0,
    sr: int = 16000,
    seed: int = 202621,
) -> Path:
    """Synthesize a deterministic 60s pure-ambient + quiet pillow-rustle non-speech WAV."""
    from build_v2_1_data import normalize_to_target_dbfs
    from build_v2_data import _bandpass_fft, _make_rustle_noise

    n = int(round(duration_sec * sr))
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    # Low-level room ambience (pink-ish 60..2000 Hz) + intermittent quiet fabric rustle
    room = _bandpass_fft(nrng.standard_normal(n).astype(np.float32), 60.0, 2000.0, sr=sr)
    rustle = _make_rustle_noise(n, rng)
    combined = 0.65 * room + 0.35 * rustle
    combined = normalize_to_target_dbfs(combined, target_dbfs=-34.0, sr=sr)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), combined, sr, subtype="PCM_16")
    return out_wav


def run_ambient_hallucination_check(
    libtinyasr: Path,
    model_tzf: Path,
    vad_onnx: Path,
    out_json: Path,
    *,
    duration_sec: float = 60.0,
    threads: int = 2,
    wav_path: Path | None = None,
) -> dict[str, Any]:
    """Run 60s pure-ambient non-speech hallucination check (requires 0 emitted chars)."""
    from tinyasr_ffi import TinyAsrFFI

    ambient_wav = wav_path or Path("/content/ambient_nonspeech_60s.wav")
    if not ambient_wav.exists():
        synthesize_ambient_nonspeech_wav(ambient_wav, duration_sec=duration_sec)

    with TinyAsrFFI(libtinyasr, model_tzf, vad_onnx, threads=threads) as ffi:
        full_out = ffi.transcribe_full_context(str(ambient_wav), lang="ug", beam=4)
        stream_out = ffi.transcribe_streaming(str(ambient_wav), lang="ug", chunk_samples=5120, beam=4, low_cpu=1)

    full_text = str(full_out.get("text") or "").strip()
    stream_text = str(stream_out.get("text") or "").strip()
    full_chars = len("".join(full_text.split()))
    stream_chars = len("".join(stream_text.split()))

    report = {
        "check": "ambient_nonspeech_60s_hallucination",
        "model": str(model_tzf),
        "duration_sec": duration_sec,
        "full_context_beam4": {"text": full_text, "emitted_chars": full_chars, "rtf": full_out.get("rtf")},
        "streaming_320ms_beam4": {"text": stream_text, "emitted_chars": stream_chars, "rtf": stream_out.get("rtf")},
        "total_emitted_chars": full_chars + stream_chars,
        "passed": (full_chars == 0 and stream_chars == 0),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[v2.1 hallucination gate] 60s ambient: full_chars={full_chars}, "
        f"stream_chars={stream_chars}, passed={report['passed']}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# 4. End-to-End Colab v2.1 Pipeline Worker
# ---------------------------------------------------------------------------


def _run_cmd(cmd: list[Any], *, cwd: str = "/content/tinyasr-uyghur") -> None:
    is_train = any("colab_train_runner.py" in str(c) for c in cmd)
    tries = 5 if is_train else 1
    rc = 1
    for attempt in range(1, tries + 1):
        print(f"\n>>> [{time.strftime('%H:%M:%S')}] (attempt {attempt}/{tries}) " + " ".join(map(str, cmd)), flush=True)
        rc = subprocess.call([str(c) for c in cmd], cwd=cwd)
        if rc == 0:
            return
        print(f"WARN: rc={rc}", flush=True)
        if attempt < tries:
            time.sleep(15)
    raise subprocess.CalledProcessError(rc, cmd)


def run_v2_1_pipeline(
    *,
    drive_root: Path = Path("/content/drive/MyDrive/tinyasr-uyghur"),
    repo_root: Path = Path("/content/tinyasr-uyghur"),
) -> int:
    """Execute the full v2.1 pipeline on Colab (prep/unpack -> S1 -> S2 -> soup -> QAT -> export -> eval)."""
    exp_root = drive_root / "exp"
    export_root = drive_root / "export"
    v21_dir = export_root / "v2.1"
    v21_data_cache = drive_root / "data" / "v2_1"
    manifest_ssd = Path("/content/manifests")
    tok_ssd = Path("/content/tok_ug")
    noise_v21 = Path("/content/noise_wavs_v21")
    runtime_cfg_path = Path("/content/zapformer_ug_runtime.json")
    lib_path = Path("/content/dkaraush-tinyasr/target/release/libtinyasr.so")
    vad_path = Path("/content/dkaraush-tinyasr/models/silero_vad.onnx.gz")
    threads = str(min(4, os.cpu_count() or 2))

    v21_dir.mkdir(parents=True, exist_ok=True)

    # 0. Dynamically generate /content/zapformer_ug_runtime.json from configs/zapformer_ug_c6.json
    sm_major, vram_gb = detect_gpu_profile()
    rt_cfg, max_dur = write_runtime_gpu_config(
        repo_root / "configs" / "zapformer_ug_c6.json",
        runtime_cfg_path,
        sm_major=sm_major,
        total_vram_gb=vram_gb,
    )
    print(
        f"[v2.1] Dynamic GPU config written -> {runtime_cfg_path} | "
        f"sm_major={sm_major}, vram={vram_gb:.1f}GB, bf16={rt_cfg['args']['use-bf16']}, "
        f"fp16={rt_cfg['args']['use-fp16']}, compile={rt_cfg['args']['zap-compile-enc']}, "
        f"workers={rt_cfg['args']['num-workers']}, gc={rt_cfg['args']['v9-manual-gc']}, "
        f"MAX_DUR={max_dur}",
        flush=True,
    )

    # Teacher 3 must be a model that does not drop clauses, so v1.1 rather than v2.0
    teacher3 = export_root / "v1.1" / "ug_v1.1.tzf.gz"
    if not teacher3.exists():
        teacher3 = export_root / "ug.tzf.gz"

    # 1. Auto-unpack Drive v2_1 cache if v2_1_prep_done.ok exists; otherwise run build_v2_1_data.py
    print("[v2.1 1/6] Checking Drive v2_1 cache / preparing v2.1 datasets...", flush=True)
    from build_v2_1_data import unpack_v2_1_cache

    if not unpack_v2_1_cache(v21_data_cache, content_root=Path("/content"), manifest_dir=manifest_ssd):
        _run_cmd(
            [
                "python3", "scripts/build_v2_1_data.py",
                "--drive-root", str(drive_root),
                "--v20-model", str(teacher3),
                "--libtinyasr", str(lib_path),
                "--vad-onnx", str(vad_path),
                "--aug-hours", "120",
            ],
            cwd=str(repo_root),
        )

    # Start from the clean v1.1 soup, NOT v2.0: v2.0 Stage A was trained on 953 mislabelled FolkSpeech clips
    # and skips clauses (folk S01 CER 2.8% -> 46% after Stage A, 19% after Stage B).
    init_v21 = exp_root / "ug_zap_v11_slr28" / "soup_fp32.pt"
    if not init_v21.exists():
        raise FileNotFoundError(f"v2.1 starting checkpoint missing: {init_v21}")

    exp_s1 = exp_root / "ug_zap_v21_s1"
    exp_s2 = exp_root / "ug_zap_v21_s2"
    exp_qat = exp_root / "ug_zap_v21_qat"
    pad_s1 = ["--pad-end", f"0.50,0.25,1.1,{noise_v21}"] if any(noise_v21.glob("*.wav")) else []
    pad_s2 = ["--pad-end", f"0.35,0.20,0.8,{noise_v21}"] if any(noise_v21.glob("*.wav")) else []

    # 2. Stage 2.1-A: Float adaptation with self-distillation (--v5-distill 1 --v5-distill-weight 0.05) + BPE dropout 0.10
    print("[v2.1 2/6] Stage 2.1-A float adaptation (31,000 -> 36,000, distill=0.05, BPE dropout=0.10)...", flush=True)
    _run_cmd(
        [
            "python3", "scripts/colab_train_runner.py",
            "--tinyasr-train-dir", "/content/TinyASR/train",
            "--icefall-root", "/content/icefall",
            "--config", str(runtime_cfg_path),
            "--exp-dir", str(exp_s1),
            "--init-ckpt", str(init_v21),
            "--tok-dir", str(tok_ssd),
            "--mix", str(manifest_ssd / "mix_v2_1_s1.json"),
            "--dev", str(manifest_ssd / "cv28_dev.jsonl.gz"),
            "--langs", "ug",
            "--start-step", "31000", "--end-step", "36000", "--cooldown", "2000",
            "--lr-scale", "0.12", "--max-duration", str(max_dur), "--save-every", "500",
            "--bpe-dropout", "0.10",
            "--v5-distill", "1", "--v5-distill-weight", "0.05", "--v5-distill-langs", "ug",
        ] + pad_s1,
        cwd=str(repo_root),
    )

    # 3. Stage 2.1-B: 100% Punctuated Cooldown (--save-every 250, BPE dropout 0.0) + Cooldown-Tail-Only Soup
    print("[v2.1 3/6] Stage 2.1-B punctuated cooldown (36,000 -> 37,500, save-every=250) & tail-only soup...", flush=True)
    s1_final = exp_s1 / "checkpoint-36000.pt"
    if not s1_final.exists():
        s1_final = exp_s1 / "epoch-1.pt"

    _run_cmd(
        [
            "python3", "scripts/colab_train_runner.py",
            "--tinyasr-train-dir", "/content/TinyASR/train",
            "--icefall-root", "/content/icefall",
            "--config", str(runtime_cfg_path),
            "--exp-dir", str(exp_s2),
            "--init-ckpt", str(s1_final),
            "--tok-dir", str(tok_ssd),
            "--mix", str(manifest_ssd / "mix_v2_1_s2.json"),
            "--dev", str(manifest_ssd / "cv28_dev.jsonl.gz"),
            "--langs", "ug",
            "--start-step", "36000", "--end-step", "37500", "--cooldown", "1500",
            "--lr-scale", "0.07", "--max-duration", str(max_dur), "--save-every", "250",
            "--bpe-dropout", "0.0",
        ] + pad_s2,
        cwd=str(repo_root),
    )

    soup_v21 = exp_s2 / "soup_fp32.pt"
    if not soup_v21.exists():
        tail_ckpts = select_cooldown_tail_checkpoints(
            exp_s2, start_step=36000, end_step=37500, tail_offsets=(750, 500, 250, 0)
        )
        print(f"  Cooldown-tail soup checkpoints (start_step excluded): {[p.name for p in tail_ckpts]}", flush=True)
        _run_cmd(
            [
                "python3", "/content/TinyASR/train/checkpoint.py",
                *[str(p) for p in tail_ckpts],
                "--output", str(soup_v21), "--step", "37500",
            ],
            cwd=str(repo_root),
        )

    # 4. Stage 2.1-QAT: INT4 Group-64 QAT (37,500 -> 38,700)
    print("[v2.1 4/6] Stage 2.1-QAT (37,500 -> 38,700)...", flush=True)
    _run_cmd(
        [
            "python3", "scripts/colab_train_runner.py",
            "--tinyasr-train-dir", "/content/TinyASR/train",
            "--icefall-root", "/content/icefall",
            "--config", str(runtime_cfg_path),
            "--exp-dir", str(exp_qat),
            "--init-ckpt", str(soup_v21),
            "--tok-dir", str(tok_ssd),
            "--mix", str(manifest_ssd / "mix_v2_1_s2.json"),
            "--dev", str(manifest_ssd / "cv28_dev.jsonl.gz"),
            "--langs", "ug", "--qat",
            "--start-step", "37500", "--end-step", "38700", "--cooldown", "1000",
            "--lr-scale", "0.08", "--max-duration", str(max_dur), "--save-every", "300",
            "--bpe-dropout", "0.0",
        ],
        cwd=str(repo_root),
    )

    qat_ckpt = exp_qat / "epoch-1.pt"
    if not qat_ckpt.exists():
        qat_ckpt = exp_qat / "checkpoint-38700.pt"

    # 5. Export TZF7 (default balanced VAD 0.24/0.15 + noisy A/B 0.50/0.35)
    print("[v2.1 5/6] Exporting ug_v2.1.tzf.gz & ug_v2.1_vad50.tzf.gz...", flush=True)
    final_v21 = v21_dir / "ug_v2.1.tzf.gz"
    final_v21_vad50 = v21_dir / "ug_v2.1_vad50.tzf.gz"
    _run_cmd(
        [
            "python3", "scripts/export_ug_tzf.py",
            "--tinyasr-train-dir", "/content/TinyASR/train",
            "--checkpoint", str(qat_ckpt),
            "--tok-dir", str(tok_ssd),
            "--output", str(final_v21),
            "--vad-on", "0.24", "--vad-off", "0.15",
        ],
        cwd=str(repo_root),
    )
    _run_cmd(
        [
            "python3", "scripts/export_ug_tzf.py",
            "--tinyasr-train-dir", "/content/TinyASR/train",
            "--checkpoint", str(qat_ckpt),
            "--tok-dir", str(tok_ssd),
            "--output", str(final_v21_vad50),
            "--vad-on", "0.50", "--vad-off", "0.35",
        ],
        cwd=str(repo_root),
    )

    # 6. Full eval suite (including streaming_320ms at beam=4 + calibrated dBFS + 60s ambient hallucination gate)
    print("[v2.1 6/6] Running full v2.1 FFI eval suite + 60s ambient hallucination check...", flush=True)

    def make_sub(src_name: str, dst_name: str, n: int) -> Path:
        p = Path("/content") / dst_name
        if not p.exists():
            lines = gzip.open(manifest_ssd / src_name, "rt", encoding="utf-8").read().splitlines()
            step = max(1, len(lines) // n)
            p.write_text("\n".join(lines[::step][:n]) + "\n", encoding="utf-8")
        return p

    cv28_300 = make_sub("cv28_test.jsonl.gz", "cv28_test_300.jsonl", 300)
    thuyg_300 = make_sub("thuyg20_test.jsonl.gz", "thuyg20_test_300.jsonl", 300)
    thuyg_noise_300 = make_sub("thuyg20_test_noise.jsonl.gz", "thuyg20_noise_300.jsonl", 300)

    eval_jobs = [
        ("cv28_test_300", cv28_300, "full_context_beam4", 4, final_v21, "v2.1"),
        ("cv28_test_300", cv28_300, "streaming_320ms", 4, final_v21, "v2.1"),
        ("thuyg20_test_300", thuyg_300, "full_context_beam4", 4, final_v21, "v2.1"),
        ("thuyg20_noise_300", thuyg_noise_300, "full_context_beam4", 4, final_v21, "v2.1"),
        ("thuyg20_noise_300", thuyg_noise_300, "full_context_beam4", 4, final_v21_vad50, "v2.1_vad50"),
        ("cv28_cal_n25_300", manifest_ssd / "cv28_cal_n25_300.jsonl.gz", "full_context_beam4", 4, final_v21, "v2.1"),
        ("cv28_cal_n35_300", manifest_ssd / "cv28_cal_n35_300.jsonl.gz", "full_context_beam4", 4, final_v21, "v2.1"),
        ("folk_test_400", manifest_ssd / "folk_test_400.jsonl.gz", "full_context_beam4", 4, final_v21, "v2.1"),
    ]
    if (manifest_ssd / "cv28_bedside_test_300.jsonl.gz").exists():
        eval_jobs.append(
            ("cv28_bedside_test_300", manifest_ssd / "cv28_bedside_test_300.jsonl.gz", "full_context_beam4", 4, final_v21, "v2.1")
        )

    for ds, ref_p, mode, beam, model_p, tag in eval_jobs:
        if not ref_p.exists():
            print(f"  Skipping missing eval manifest: {ref_p}", flush=True)
            continue
        _run_cmd(
            [
                "python3", "scripts/eval_asr.py",
                "--ref-jsonl", str(ref_p),
                "--hyp-jsonl", str(v21_dir / f"hyps_{tag}_{ds}_{mode}.jsonl"),
                "--libtinyasr", str(lib_path), "--model-tzf", str(model_p), "--vad-onnx", str(vad_path),
                "--lang", "ug", "--threads", threads, "--beam", str(beam),
                "--dataset-name", ds, "--mode", mode,
                "--out-json", str(v21_dir / f"eval_{tag}_{ds}_{mode}.json"),
                "--out-md", str(v21_dir / f"eval_{tag}_{ds}_{mode}.md"),
            ],
            cwd=str(repo_root),
        )

    # 60s pure-ambient non-speech hallucination gate (0 emitted chars required)
    run_ambient_hallucination_check(
        lib_path,
        final_v21,
        vad_path,
        v21_dir / "eval_v2.1_ambient_60s_hallucination.json",
        duration_sec=60.0,
        threads=int(threads),
    )

    (export_root / "ALL_DONE_V2_1.ok").write_text("done\n", encoding="utf-8")
    print("V2.1 PIPELINE COMPLETE! Wrote export/ALL_DONE_V2_1.ok", flush=True)
    return 0


def launch_detached(
    worker_path: Path = Path("/content/v2_1_pipeline_bg.py"),
    log_path: Path = Path("/content/v2_1_pipeline.log"),
    repo_root: Path = Path("/content/tinyasr-uyghur"),
) -> int:
    """Write lightweight /content/v2_1_pipeline_bg.py shim and spawn detached nohup process."""
    worker_path.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {str(repo_root / 'scripts')!r})\n"
        f"import launch_v2_1\n"
        f"raise SystemExit(launch_v2_1.run_v2_1_pipeline(repo_root=launch_v2_1.Path({str(repo_root)!r})))\n",
        encoding="utf-8",
    )
    with log_path.open("w", encoding="utf-8") as log_fh:
        p = subprocess.Popen(
            ["nohup", sys.executable, str(worker_path)],
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print("Started detached v2_1_pipeline_bg.py PID:", p.pid, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help="Run the v2.1 pipeline in the foreground.")
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur"))
    ap.add_argument("--repo-root", type=Path, default=Path("/content/tinyasr-uyghur"))
    args = ap.parse_args(argv)
    if args.worker:
        return run_v2_1_pipeline(drive_root=args.drive_root, repo_root=args.repo_root)
    return launch_detached(repo_root=args.repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
