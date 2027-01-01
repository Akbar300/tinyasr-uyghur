#!/usr/bin/env python3
"""v2.2 on Colab: wait for v2.1, pick the better start, train, export, compare.

Starts from the v2.1 soup if v2.1 has no regression against v1.1 in compare_models.py, else from the v1.1 soup.
Safe to re-run: every finished stage is skipped. Ends with export/ALL_DONE_V2_2.ok.

  python3 scripts/launch_v2_2.py            # start detached, log in /content/v2_2_pipeline.log
  python3 scripts/launch_v2_2.py --worker   # foreground
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from launch_v2_1 import (  # noqa: E402
    _run_cmd,
    run_ambient_hallucination_check,
    select_cooldown_tail_checkpoints,
    write_runtime_gpu_config,
)

DRIVE = Path("/content/drive/MyDrive/tinyasr-uyghur")
EXP, EXPORT = DRIVE / "exp", DRIVE / "export"
MAN = Path("/content/manifests")
LOG = Path("/content/v2_2_pipeline.log")
# A start, A end / B start, B end / QAT start, QAT end. The trainer saves at global multiples of --save-every,
# so each end must be one (500, 250, 300) or the soup and the skip logic find no checkpoint.
STEPS = (39000, 44000, 45500, 46800)


def _alive(pattern: str) -> bool:
    ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout
    return any(pattern in line for line in ps.splitlines())


def wait_for(marker: Path, process: str) -> bool:
    """True once ``marker`` exists; False if ``process`` has been gone for 10 minutes without writing it."""
    gone = 0
    while not marker.exists():
        gone = 0 if _alive(process) else gone + 1
        if gone >= 10:
            return False
        time.sleep(60)
    while _alive(process):
        time.sleep(10)
    return True


def choose_start() -> Path:
    from compare_models import compare, regressions

    v11 = EXP / "ug_zap_v11_slr28" / "soup_fp32.pt"
    v21 = EXP / "ug_zap_v21_s2" / "soup_fp32.pt"
    if not (EXPORT / "ALL_DONE_V2_1.ok").exists() or not v21.exists():
        print("[v2.2] v2.1 did not finish; starting from v1.1", flush=True)
        return v11
    res = compare(["v1.1", "v2.0", "v2.1"], EXPORT / "compare/compare.json", max(1, (os.cpu_count() or 2) - 2))
    bad = regressions(res["v2.1"], res["v1.1"])
    print(f"[v2.2] v2.1 vs v1.1 regressions: {bad or 'none'} -> start from {'v1.1' if bad else 'v2.1'}", flush=True)
    return v11 if bad else v21


def main() -> int:
    if "--worker" not in sys.argv:
        with LOG.open("a") as fh:
            p = subprocess.Popen(["nohup", sys.executable, str(Path(__file__).resolve()), "--worker"],
                                 stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print("v2.2 pipeline PID", p.pid)
        return 0

    print("[v2.2 1/6] waiting for the v2.2 data and for v2.1 to finish", flush=True)
    if not wait_for(DRIVE / "data/v2_2/v2_2_prep_done.ok", "build_v2_2_data.py"):
        raise RuntimeError("v2.2 data was not built; see /content/v2_2_data.log")
    wait_for(EXPORT / "ALL_DONE_V2_1.ok", "v2_1_pipeline_bg.py")

    # Gate 1 (duplicate audio, leaks) blocks; gate 2 only reports, because one-word clips exceed its CER rule
    gate = ["python3", "scripts/data_gate.py", "--train", MAN / "dict_train.jsonl.gz", MAN / "cv28_v22_new.jsonl.gz",
            "--test", MAN / "cv28_dev.jsonl.gz", MAN / "cv28_test.jsonl.gz", MAN / "folk_test_400.jsonl.gz", MAN / "dict_test_500.jsonl.gz"]
    if not Path("/content/v2_2_gate1.ok").exists():
        _run_cmd([*gate, "--out-json", DRIVE / "data/v2_2/gate1.json"], cwd=str(REPO))
        Path("/content/v2_2_gate1.ok").write_text("ok\n")
        from compare_models import LIB, VAD

        subprocess.call([str(c) for c in [*gate, "--model-tzf", EXPORT / "v1.1/ug_v1.1.tzf.gz", "--libtinyasr", LIB, "--vad-onnx", VAD,
                                          "--per-group", 100, "--threads", 8, "--out-json", DRIVE / "data/v2_2/gate2_report.json"]], cwd=str(REPO))

    choice = Path("/content/v2_2_start.txt")
    if not choice.exists():
        choice.write_text(str(choose_start()))
    init = Path(choice.read_text().strip())
    cfg = Path("/content/zapformer_ug_runtime.json")
    _, max_dur = write_runtime_gpu_config(REPO / "configs/zapformer_ug_c6.json", cfg)
    noise = Path("/content/noise_wavs_v21")
    a0, a1, b1, q1 = STEPS

    def train(exp: Path, start_ckpt: Path, mix: str, start: int, end: int, cooldown: int, lr: str, save: int, extra: list[str]):
        # the runner itself skips a finished run and resumes an interrupted one
        _run_cmd([
            "python3", "scripts/colab_train_runner.py", "--tinyasr-train-dir", "/content/TinyASR/train",
            "--icefall-root", "/content/icefall", "--config", cfg, "--exp-dir", exp, "--init-ckpt", start_ckpt,
            "--tok-dir", "/content/tok_ug", "--mix", MAN / mix, "--dev", MAN / "cv28_dev.jsonl.gz", "--langs", "ug",
            "--start-step", start, "--end-step", end, "--cooldown", cooldown, "--lr-scale", lr,
            "--max-duration", max_dur, "--save-every", save, *extra], cwd=str(REPO))

    def last(exp: Path, end: int) -> Path:
        p = exp / f"checkpoint-{end}.pt"
        return p if p.exists() else exp / "epoch-1.pt"

    s1, s2, qat = (EXP / f"ug_zap_v22_{n}" for n in ("s1", "s2", "qat"))
    print(f"[v2.2 2/6] stage A from {init}", flush=True)
    train(s1, init, "mix_v2_2_s1.json", a0, a1, 2000, "0.12", 500,
          ["--bpe-dropout", "0.10", "--v5-distill", "1", "--v5-distill-weight", "0.05", "--v5-distill-langs", "ug",
           "--pad-end", f"0.50,0.25,1.1,{noise}"])
    print("[v2.2 3/6] stage B and soup", flush=True)
    train(s2, last(s1, a1), "mix_v2_2_s2.json", a1, b1, 1500, "0.07", 250,
          ["--bpe-dropout", "0.0", "--pad-end", f"0.35,0.20,0.8,{noise}"])
    soup = s2 / "soup_fp32.pt"
    if not soup.exists():
        tail = select_cooldown_tail_checkpoints(s2, start_step=a1, end_step=b1)
        _run_cmd(["python3", "/content/TinyASR/train/checkpoint.py", *tail, "--output", soup, "--step", b1], cwd=str(REPO))
    print("[v2.2 4/6] INT4 QAT", flush=True)
    train(qat, soup, "mix_v2_2_s2.json", b1, q1, 1000, "0.08", 300, ["--qat", "--bpe-dropout", "0.0"])

    print("[v2.2 5/6] export", flush=True)
    tzf = EXPORT / "v2.2" / "ug_v2.2.tzf.gz"
    tzf.parent.mkdir(parents=True, exist_ok=True)
    ckpt = qat / "epoch-1.pt"
    _run_cmd(["python3", "scripts/export_ug_tzf.py", "--tinyasr-train-dir", "/content/TinyASR/train",
              "--checkpoint", ckpt if ckpt.exists() else last(qat, q1), "--tok-dir", "/content/tok_ug",
              "--output", tzf, "--vad-on", "0.24", "--vad-off", "0.15"], cwd=str(REPO))

    print("[v2.2 6/6] compare", flush=True)
    from compare_models import LIB, VAD, compare, regressions

    amb = run_ambient_hallucination_check(Path(LIB), tzf, Path(VAD), tzf.parent / "eval_v2.2_ambient_60s_hallucination.json", threads=4)
    res = compare(["v1.1", "v2.0", "v2.1", "v2.2"] if (EXPORT / "v2.1/ug_v2.1.tzf.gz").exists() else ["v1.1", "v2.0", "v2.2"],
                  EXPORT / "compare/compare.json", max(1, (os.cpu_count() or 2) - 2))
    print(f"[v2.2] vs v1.1: {regressions(res['v2.2'], res['v1.1']) or 'no regressions'} | ambient passed: {amb['passed']}", flush=True)
    (EXPORT / "ALL_DONE_V2_2.ok").write_text("done\n")
    print("V2.2 PIPELINE COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
