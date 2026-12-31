#!/usr/bin/env python3
"""Colab launcher that spawns detached /content/v2_0_pipeline_bg.py for tinyasr-uyghur v2.0."""
import pathlib
import subprocess

worker = pathlib.Path("/content/v2_0_pipeline_bg.py")
worker.write_text(
    r'''import gzip, json, os, pathlib, shutil, subprocess, sys, time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

DRIVE = pathlib.Path("/content/drive/MyDrive/tinyasr-uyghur")
EXP = DRIVE / "exp"
EXPORT = DRIVE / "export"
V11_DIR = EXPORT / "v1.1"
V20_DIR = EXPORT / "v2.0"
MANIFEST_SSD = pathlib.Path("/content/manifests")
TOK_SSD = pathlib.Path("/content/tok_ug")
NOISE_V2 = pathlib.Path("/content/noise_wavs_v2")
RUNTIME_CFG = pathlib.Path("/content/zapformer_ug_runtime.json")
LIB = "/content/dkaraush-tinyasr/target/release/libtinyasr.so"
VAD = "/content/dkaraush-tinyasr/models/silero_vad.onnx.gz"
THREADS = str(min(4, os.cpu_count() or 2))

# Auto-detect L4/A100 (>=20 GB VRAM, Ampere/Ada bf16) vs T4 (16 GB VRAM)
def _detect_max_dur():
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            if props.total_memory >= 20 * 1024**3 and props.major >= 8:
                return 320  # L4 22.0 GiB safe cap with zap-compile-enc=0 (550 OOMs post-valid at 21.54 GiB)
    except Exception:
        pass
    return 180

MAX_DUR = _detect_max_dur()
print(f"[v2.0] Hardware profile: MAX_DUR={MAX_DUR}, EVAL_THREADS={THREADS}", flush=True)

V20_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd, cwd="/content/tinyasr-uyghur"):
    is_train = any("colab_train_runner.py" in str(c) for c in cmd)
    tries = 5 if is_train else 1
    for attempt in range(1, tries + 1):
        print(f"\n>>> [{time.strftime('%H:%M:%S')}] (attempt {attempt}/{tries}) " + " ".join(map(str, cmd)), flush=True)
        rc = subprocess.call([str(c) for c in cmd], cwd=cwd)
        if rc == 0:
            return
        print(f"WARN: rc={rc}", flush=True)
        if attempt < tries:
            time.sleep(15)
    raise subprocess.CalledProcessError(rc, cmd)


# 1. Build v2.0 datasets (FolkSpeech + CV28 other dual-teacher + conv overflow + 120h bedside/speed/lowSNR/hesitation aug)
print("[v2.0 1/6] Building v2.0 datasets & acoustic robustness suite...", flush=True)
run([
    "python3", "scripts/build_v2_data.py",
    "--drive-root", str(DRIVE),
    "--v11-model", str(V11_DIR / "ug_v1.1.tzf.gz"),
    "--libtinyasr", LIB,
    "--vad-onnx", VAD,
    "--aug-hours", "120",
])

# 2. Baseline v1.1 on the two NEW v2.0 test sets (cv28_bedside_test_300 & folk_test_400)
print("[v2.0 2/6] Evaluating v1.1 baseline on new cv28_bedside_test_300 & folk_test_400...", flush=True)
v11_model = V11_DIR / "ug_v1.1.tzf.gz"
for ds, manifest_name in (
    ("cv28_bedside_test_300", "cv28_bedside_test_300.jsonl.gz"),
    ("folk_test_400", "folk_test_400.jsonl.gz"),
):
    out_j = V11_DIR / f"eval_v1.1_{ds}_full_context_beam4.json"
    if not out_j.exists() and v11_model.exists():
        run([
            "python3", "scripts/eval_asr.py",
            "--ref-jsonl", str(MANIFEST_SSD / manifest_name),
            "--hyp-jsonl", str(V11_DIR / f"hyps_v1.1_{ds}_full_context_beam4.jsonl"),
            "--libtinyasr", LIB, "--model-tzf", str(v11_model), "--vad-onnx", VAD,
            "--lang", "ug", "--threads", THREADS, "--beam", "4",
            "--dataset-name", ds, "--mode", "full_context_beam4",
            "--out-json", str(out_j),
            "--out-md", str(V11_DIR / f"eval_v1.1_{ds}_full_context_beam4.md"),
        ])

# 3. Stage 2.0-A: Conversational + Loanword + Bedside Acoustic Adaptation (24,500 -> 29,500, BPE dropout=0.10)
print("[v2.0 3/6] Stage 2.0-A float adaptation (24,500 -> 29,500, BPE dropout=0.10)...", flush=True)
soup_v11 = EXP / "ug_zap_v11_slr28" / "soup_fp32.pt"
exp_s1 = EXP / "ug_zap_v20_s1"
exp_s2 = EXP / "ug_zap_v20_s2"
exp_qat = EXP / "ug_zap_v20_qat"
pad_s1 = ["--pad-end", f"0.55,0.25,1.1,{NOISE_V2}"] if any(NOISE_V2.glob("*.wav")) else []
pad_s2 = ["--pad-end", f"0.40,0.2,0.8,{NOISE_V2}"] if any(NOISE_V2.glob("*.wav")) else []

run([
    "python3", "scripts/colab_train_runner.py",
    "--tinyasr-train-dir", "/content/TinyASR/train",
    "--icefall-root", "/content/icefall",
    "--config", str(RUNTIME_CFG),
    "--exp-dir", str(exp_s1),
    "--init-ckpt", str(soup_v11),
    "--tok-dir", str(TOK_SSD),
    "--mix", str(MANIFEST_SSD / "mix_v2_s1.json"),
    "--dev", str(MANIFEST_SSD / "cv28_dev.jsonl.gz"),
    "--langs", "ug",
    "--start-step", "24500", "--end-step", "29500", "--cooldown", "2000",
    "--lr-scale", "0.14", "--max-duration", str(MAX_DUR), "--save-every", "500",
    "--bpe-dropout", "0.10",
] + pad_s1)

# 4. Stage 2.0-B: Punctuation-Sharp & Quiet-Calibrated Cooldown (29,500 -> 31,000, BPE dropout=0.0) + Soup
print("[v2.0 4/6] Stage 2.0-B punctuated cooldown (29,500 -> 31,000) & soup...", flush=True)
s1_final = exp_s1 / "checkpoint-29500.pt"
if not s1_final.exists():
    s1_final = exp_s1 / "epoch-1.pt"

run([
    "python3", "scripts/colab_train_runner.py",
    "--tinyasr-train-dir", "/content/TinyASR/train",
    "--icefall-root", "/content/icefall",
    "--config", str(RUNTIME_CFG),
    "--exp-dir", str(exp_s2),
    "--init-ckpt", str(s1_final),
    "--tok-dir", str(TOK_SSD),
    "--mix", str(MANIFEST_SSD / "mix_v2_s2.json"),
    "--dev", str(MANIFEST_SSD / "cv28_dev.jsonl.gz"),
    "--langs", "ug",
    "--start-step", "29500", "--end-step", "31000", "--cooldown", "1500",
    "--lr-scale", "0.08", "--max-duration", str(MAX_DUR), "--save-every", "250",
    "--bpe-dropout", "0.0",
] + pad_s2)

soup_v20 = exp_s2 / "soup_fp32.pt"
if not soup_v20.exists():
    # Cooldown-tail-only soup (strictly excludes pre-Stage-B checkpoint-29500.pt)
    ckpts = [
        p for p in (
            exp_s2 / "checkpoint-30250.pt",
            exp_s2 / "checkpoint-30500.pt",
            exp_s2 / "checkpoint-30750.pt",
            exp_s2 / "checkpoint-31000.pt",
            exp_s2 / "epoch-1.pt",
        )
        if p.exists()
    ]
    if (exp_s2 / "checkpoint-31000.pt").exists() and (exp_s2 / "epoch-1.pt").exists():
        ckpts = [p for p in ckpts if p.name != "epoch-1.pt"]
    run([
        "python3", "/content/TinyASR/train/checkpoint.py",
        *[str(p) for p in ckpts],
        "--output", str(soup_v20), "--step", "31000",
    ])

# 5. Stage 2.0-QAT: Amplitude-Aware INT4 Group-64 QAT (31,000 -> 32,200) & Dual-VAD Export
print("[v2.0 5/6] Stage 2.0-QAT (31,000 -> 32,200) & dual-VAD TZF7 export...", flush=True)
run([
    "python3", "scripts/colab_train_runner.py",
    "--tinyasr-train-dir", "/content/TinyASR/train",
    "--icefall-root", "/content/icefall",
    "--config", str(RUNTIME_CFG),
    "--exp-dir", str(exp_qat),
    "--init-ckpt", str(soup_v20),
    "--tok-dir", str(TOK_SSD),
    "--mix", str(MANIFEST_SSD / "mix_v2_s2.json"),
    "--dev", str(MANIFEST_SSD / "cv28_dev.jsonl.gz"),
    "--langs", "ug", "--qat",
    "--start-step", "31000", "--end-step", "32200", "--cooldown", "1000",
    "--lr-scale", "0.08", "--max-duration", str(MAX_DUR), "--save-every", "300",
    "--bpe-dropout", "0.0",
])

qat_ckpt = exp_qat / "epoch-1.pt"
if not qat_ckpt.exists():
    qat_ckpt = exp_qat / "checkpoint-32200.pt"

final_v20 = V20_DIR / "ug_v2.0.tzf.gz"
final_v20_vad50 = V20_DIR / "ug_v2.0_vad50.tzf.gz"
run([
    "python3", "scripts/export_ug_tzf.py",
    "--tinyasr-train-dir", "/content/TinyASR/train",
    "--checkpoint", str(qat_ckpt),
    "--tok-dir", str(TOK_SSD),
    "--output", str(final_v20),
    "--vad-on", "0.22", "--vad-off", "0.14",
])
run([
    "python3", "scripts/export_ug_tzf.py",
    "--tinyasr-train-dir", "/content/TinyASR/train",
    "--checkpoint", str(qat_ckpt),
    "--tok-dir", str(TOK_SSD),
    "--output", str(final_v20_vad50),
    "--vad-on", "0.50", "--vad-off", "0.35",
])

# 6. Full 5-dataset FFI evaluation suite (streaming capped at 30 utts for 2-vCPU speed)
print("[v2.0 6/6] Running v2.0 5-dataset FFI evaluation suite...", flush=True)
def make_sub(src_name, dst_name, n):
    p = pathlib.Path("/content") / dst_name
    if not p.exists():
        lines = gzip.open(MANIFEST_SSD / src_name, "rt").read().splitlines()
        step = max(1, len(lines) // n)
        p.write_text("\n".join(lines[::step][:n]) + "\n", encoding="utf-8")
    return p

eval_jobs = [
    ("cv28_test_300", make_sub("cv28_test.jsonl.gz", "cv28_test_300.jsonl", 300), "full_context_beam4", final_v20, "v2.0"),
    ("cv28_test_30", make_sub("cv28_test.jsonl.gz", "cv28_test_30.jsonl", 30), "streaming_320ms", final_v20, "v2.0"),
    ("thuyg20_test_300", make_sub("thuyg20_test.jsonl.gz", "thuyg20_test_300.jsonl", 300), "full_context_beam4", final_v20, "v2.0"),
    ("thuyg20_noise_300", make_sub("thuyg20_test_noise.jsonl.gz", "thuyg20_noise_300.jsonl", 300), "full_context_beam4", final_v20, "v2.0"),
    ("cv28_bedside_test_300", MANIFEST_SSD / "cv28_bedside_test_300.jsonl.gz", "full_context_beam4", final_v20, "v2.0"),
    ("cv28_bedside_test_300", MANIFEST_SSD / "cv28_bedside_test_300.jsonl.gz", "full_context_beam4", final_v20_vad50, "v2.0_vad50"),
    ("folk_test_400", MANIFEST_SSD / "folk_test_400.jsonl.gz", "full_context_beam4", final_v20, "v2.0"),
]

for ds, ref_p, mode, model_p, tag in eval_jobs:
    run([
        "python3", "scripts/eval_asr.py",
        "--ref-jsonl", str(ref_p),
        "--hyp-jsonl", str(V20_DIR / f"hyps_{tag}_{ds}_{mode}.jsonl"),
        "--libtinyasr", LIB, "--model-tzf", str(model_p), "--vad-onnx", VAD,
        "--lang", "ug", "--threads", THREADS, "--beam", "4",
        "--dataset-name", ds, "--mode", mode,
        "--out-json", str(V20_DIR / f"eval_{tag}_{ds}_{mode}.json"),
        "--out-md", str(V20_DIR / f"eval_{tag}_{ds}_{mode}.md"),
    ])

(EXPORT / "ALL_DONE_V2_0.ok").write_text("done\n")
print("V2.0 CONVERSATIONAL & BEDSIDE ROBUSTNESS PIPELINE COMPLETE!", flush=True)
''',
    encoding="utf-8",
)

p = subprocess.Popen(
    ["nohup", "python3", str(worker)],
    stdout=open("/content/v2_0_pipeline.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("Started detached v2_0_pipeline_bg.py PID:", p.pid)
