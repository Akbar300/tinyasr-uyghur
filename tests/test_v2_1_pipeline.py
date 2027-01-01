"""Unit tests for tinyasr-uyghur v2.1 data pipeline, launcher, and watchdog."""
from __future__ import annotations

import gzip
import json
import math
import py_compile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_v2_1_data as b21  # noqa: E402
import launch_v2_1 as l21  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Absolute Target-dBFS Normalization & Clipping Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_dbfs", [-25.0, -35.0, -14.0, -38.0])
def test_normalize_to_target_dbfs_accuracy_sine(target_dbfs: float) -> None:
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Start with a quiet signal (-42 dBFS) and a loud signal (-8 dBFS)
    for amp in (0.01, 0.55):
        wav = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        norm = b21.normalize_to_target_dbfs(wav, target_dbfs, sr=sr)
        measured = b21.measure_active_dbfs(norm, sr=sr)
        assert abs(measured - target_dbfs) < 0.15, f"expected {target_dbfs} dBFS, got {measured:.3f}"
        assert float(np.max(np.abs(norm))) <= 0.98 + 1e-6


def test_normalize_to_target_dbfs_ignores_leading_trailing_silence() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    speech = (0.15 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    sil = np.zeros(sr, dtype=np.float32)
    padded = np.concatenate([sil, speech, sil])

    norm_25 = b21.normalize_to_target_dbfs(padded, -25.0, sr=sr)
    norm_35 = b21.normalize_to_target_dbfs(padded, -35.0, sr=sr)

    assert abs(b21.measure_active_dbfs(norm_25, sr=sr) - (-25.0)) < 0.15
    assert abs(b21.measure_active_dbfs(norm_35, sr=sr) - (-35.0)) < 0.15
    # Verify active speech segment itself matches target dBFS
    active_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(norm_25[sr : 2 * sr] ** 2))))
    assert abs(active_rms_db - (-25.0)) < 0.15


def test_normalize_to_target_dbfs_clipping_guard() -> None:
    sr = 16000
    # High-crest-factor signal: low RMS with sharp spikes
    wav = np.full(sr, 0.005, dtype=np.float32)
    wav[1000] = 0.9
    wav[5000] = -0.9
    norm = b21.normalize_to_target_dbfs(wav, target_dbfs=-3.0, sr=sr, peak_limit=0.98)
    assert float(np.max(np.abs(norm))) <= 0.98 + 1e-6
    assert norm.dtype == np.float32


def test_high_pitch_perturbation_valid_output() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    wav = (0.2 * np.sin(2.0 * np.pi * 200.0 * t) + 0.1 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
    shifted = b21.apply_high_pitch_perturbation(wav, semitones=3.5, sr=sr)
    assert shifted.dtype == np.float32
    assert abs(len(shifted) - len(wav)) <= int(0.05 * sr)
    assert float(np.max(np.abs(shifted))) <= 1.0


# ---------------------------------------------------------------------------
# 2. Speaker-Disjoint Filtering & Triple-Teacher Consensus (CER <= 5%)
# ---------------------------------------------------------------------------


def _write_gz_manifest(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_speaker_disjoint_filtering_cv28_and_thuyg20(tmp_path: Path) -> None:
    thuyg_dev = tmp_path / "thuyg20_dev.jsonl.gz"
    thuyg_test = tmp_path / "thuyg20_test.jsonl.gz"
    _write_gz_manifest(
        thuyg_dev,
        [
            {
                "id": "thuyg-A11_001",
                "supervisions": [{"speaker": "A11"}],
                "recording": {"sources": [{"source": "/content/audio_16k/A11_001.wav"}]},
            }
        ],
    )
    _write_gz_manifest(
        thuyg_test,
        [
            {
                "id": "thuyg-D4_750",
                "supervisions": [{"speaker": "D4"}],
                "recording": {"sources": [{"source": "/content/audio_16k/D4_750.wav"}]},
            }
        ],
    )

    blocked = b21.collect_blocked_speakers([thuyg_dev, thuyg_test], include_thuyg_prefix=True)
    assert not b21.is_speaker_disjoint("A11", blocked)
    assert not b21.is_speaker_disjoint("a11_999.wav", blocked)
    assert not b21.is_speaker_disjoint("D4", blocked)
    assert b21.is_speaker_disjoint("B22", blocked)
    assert b21.is_speaker_disjoint("C31_004.wav", blocked)
    assert not b21.is_speaker_disjoint("", blocked)


def test_triple_teacher_consensus_accepts_and_rejects() -> None:
    # 1. Exact agreement (ignoring punctuation differences) -> accepted with T1's punctuated UEY
    t1 = "بۈگۈن ھاۋا ناھايىتى ياخشى، بىز سىرتقا چىقىمىز."
    t2 = "بۈگۈن ھاۋا ناھايىتى ياخشى بىز سىرتقا چىقىمىز"
    t3 = "بۈگۈن ھاۋا ناھايىتى ياخشى، بىز سىرتقا چىقىمىز."
    ok, text, metrics = b21.evaluate_triple_teacher_consensus(t1, t2, t3, max_cer=0.05)
    assert ok is True
    assert text == t1
    assert metrics["cer_12"] == 0.0
    assert metrics["cer_13"] == 0.0
    assert metrics["cer_23"] == 0.0

    # 2. Single-char diff on a 40-char sentence (CER ~2.5% <= 5%) -> accepted
    t2_minor = "بۈگۈن ھاۋا ناھايىتى ياخشى بىز سىرتقا چىقامىز"
    ok2, text2, metrics2 = b21.evaluate_triple_teacher_consensus(t1, t2_minor, t3, max_cer=0.05)
    assert ok2 is True
    assert text2 == t1
    assert metrics2["cer_12"] <= 0.05

    # 3. High disagreement (> 5% CER) between T1 and T2 -> rejected
    t2_bad = "ئەتە ھاۋا سوغۇق بولىدۇ، بىز ئۆيدە تۇرىمىز."
    ok3, text3, metrics3 = b21.evaluate_triple_teacher_consensus(t1, t2_bad, t3, max_cer=0.05)
    assert ok3 is False
    assert text3 == ""
    assert metrics3["cer_12"] > 0.05

    # 4. Disagreement with T3 (> 5% CER) -> rejected
    ok4, _, _ = b21.evaluate_triple_teacher_consensus(t1, t2, "پۈتۈنلەي باشقا جۈملە", max_cer=0.05)
    assert ok4 is False

    # 5. Non-UEY Latin characters -> rejected by validate_uey_transcript
    ok5, _, _ = b21.evaluate_triple_teacher_consensus("hello world", "hello world", "hello world", max_cer=0.05)
    assert ok5 is False

    # 6. Whisper hallucination telemetry gate -> rejected
    ok6, _, _ = b21.evaluate_triple_teacher_consensus(t1, t2, t3, max_cer=0.05, no_speech_prob=0.65)
    assert ok6 is False
    ok7, _, _ = b21.evaluate_triple_teacher_consensus(t1, t2, t3, max_cer=0.05, compression_ratio=2.8)
    assert ok7 is False


# ---------------------------------------------------------------------------
# 3. Cooldown-Tail-Only Model Soup Selection (Strictly Excludes start_step)
# ---------------------------------------------------------------------------


def test_select_cooldown_tail_checkpoints_excludes_start_step(tmp_path: Path) -> None:
    exp_s2 = tmp_path / "ug_zap_v21_s2"
    exp_s2.mkdir()
    for step in (36000, 36250, 36500, 36750, 37000, 37250, 37500):
        (exp_s2 / f"checkpoint-{step}.pt").write_bytes(b"ckpt")
    (exp_s2 / "epoch-1.pt").write_bytes(b"epoch1")

    selected = l21.select_cooldown_tail_checkpoints(exp_s2, start_step=36000, end_step=37500)
    names = [p.name for p in selected]
    assert names == [
        "checkpoint-36750.pt",
        "checkpoint-37000.pt",
        "checkpoint-37250.pt",
        "checkpoint-37500.pt",
    ]
    assert "checkpoint-36000.pt" not in names
    assert "epoch-1.pt" not in names


def test_select_cooldown_tail_checkpoints_epoch1_fallback_and_start_only_error(tmp_path: Path) -> None:
    exp_s2 = tmp_path / "ug_zap_v21_s2_fb"
    exp_s2.mkdir()
    (exp_s2 / "checkpoint-36000.pt").write_bytes(b"start_only")

    # Must NEVER include start_step even if it is the only file present
    with pytest.raises(FileNotFoundError):
        l21.select_cooldown_tail_checkpoints(exp_s2, start_step=36000, end_step=37500)

    # Add tail checkpoints + epoch-1.pt (without checkpoint-37500.pt)
    (exp_s2 / "checkpoint-37000.pt").write_bytes(b"ckpt")
    (exp_s2 / "checkpoint-37250.pt").write_bytes(b"ckpt")
    (exp_s2 / "epoch-1.pt").write_bytes(b"final")

    selected = l21.select_cooldown_tail_checkpoints(exp_s2, start_step=36000, end_step=37500)
    assert [p.name for p in selected] == [
        "checkpoint-37000.pt",
        "checkpoint-37250.pt",
        "epoch-1.pt",
    ]


# ---------------------------------------------------------------------------
# 4. Dynamic GPU Runtime Config Selection (L4/A100 vs T4)
# ---------------------------------------------------------------------------


def test_dynamic_gpu_runtime_config_l4_vs_t4(tmp_path: Path) -> None:
    base_cfg_path = REPO_ROOT / "configs" / "zapformer_ug_c6.json"
    out_l4 = tmp_path / "rt_l4.json"
    out_t4 = tmp_path / "rt_t4.json"

    cfg_l4, dur_l4 = l21.write_runtime_gpu_config(base_cfg_path, out_l4, sm_major=8, total_vram_gb=22.5)
    assert dur_l4 == 320
    assert cfg_l4["args"]["use-bf16"] == 1
    assert cfg_l4["args"]["use-fp16"] == 0
    assert cfg_l4["args"]["zap-compile-enc"] == 0
    assert cfg_l4["args"]["num-workers"] == 4
    assert cfg_l4["args"]["v9-manual-gc"] == 50
    assert cfg_l4["env"]["V5_MAX_CUTS"] == "320"
    assert json.loads(out_l4.read_text(encoding="utf-8")) == cfg_l4

    cfg_t4, dur_t4 = l21.write_runtime_gpu_config(base_cfg_path, out_t4, sm_major=7, total_vram_gb=15.0)
    assert dur_t4 == 180
    assert cfg_t4["args"]["use-bf16"] == 0
    assert cfg_t4["args"]["use-fp16"] == 1
    assert cfg_t4["args"]["zap-compile-enc"] == 0
    assert cfg_t4["args"]["num-workers"] == 2
    assert cfg_t4["args"]["v9-manual-gc"] == 20
    assert cfg_t4["env"]["V5_MAX_CUTS"] == "48"
    assert json.loads(out_t4.read_text(encoding="utf-8")) == cfg_t4


# ---------------------------------------------------------------------------
# 5. Drive Cache Persist & Fast-Unpack Round-Trip
# ---------------------------------------------------------------------------


def test_persist_and_unpack_v2_1_cache_roundtrip(tmp_path: Path) -> None:
    content_src = tmp_path / "content_src"
    wav_dir = content_src / "audio_16k" / "thuyg20_sre_16k"
    wav_dir.mkdir(parents=True)
    wav_file = wav_dir / "sre_B22_001.wav"
    sf.write(str(wav_file), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    manifest_src = content_src / "manifests"
    manifest_src.mkdir()
    mf = manifest_src / "thuyg20_sre_pseudo.jsonl.gz"
    _write_gz_manifest(mf, [{"id": "sre-1"}])
    mix = manifest_src / "mix_v2_1_s1.json"
    mix.write_text('{"a": 1.0}\n', encoding="utf-8")

    drive_cache = tmp_path / "drive" / "data" / "v2_1"
    done_ok = b21.persist_v2_1_cache(
        drive_cache,
        [wav_dir],
        [mf],
        [mix],
        content_root=content_src,
    )
    assert done_ok.exists()

    # Unpack into a brand-new simulated Colab SSD
    content_dst = tmp_path / "content_dst"
    manifest_dst = content_dst / "manifests"
    ok = b21.unpack_v2_1_cache(drive_cache, content_root=content_dst, manifest_dir=manifest_dst)
    assert ok is True
    assert (content_dst / "audio_16k" / "thuyg20_sre_16k" / "sre_B22_001.wav").exists()
    assert (manifest_dst / "thuyg20_sre_pseudo.jsonl.gz").exists()
    assert (manifest_dst / "mix_v2_1_s1.json").exists()


# ---------------------------------------------------------------------------
# 6. Syntax & Compilation Checks (py_compile + bash -n)
# ---------------------------------------------------------------------------


def test_py_compile_v2_1_scripts_and_watchdog_syntax() -> None:
    py_compile.compile(str(SCRIPTS_DIR / "build_v2_1_data.py"), doraise=True)
    py_compile.compile(str(SCRIPTS_DIR / "launch_v2_1.py"), doraise=True)
    py_compile.compile(str(SCRIPTS_DIR / "colab_train_runner.py"), doraise=True)
    py_compile.compile(str(SCRIPTS_DIR / "eval_asr.py"), doraise=True)

    proc = subprocess.run(
        ["bash", "-n", str(SCRIPTS_DIR / "watch_tinyasr.sh")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"watch_tinyasr.sh syntax error: {proc.stderr}"


def test_colab_train_runner_v5_distill_flags_dry_run(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_v21_s1"
    init_ckpt = tmp_path / "soup_v20.pt"
    init_ckpt.write_bytes(b"soup")
    tok_dir = tmp_path / "tok_ug"
    tok_dir.mkdir()
    mix_path = tmp_path / "mix_v2_1_s1.json"
    mix_path.write_text("{}", encoding="utf-8")
    dev_path = tmp_path / "dev.jsonl.gz"
    dev_path.write_bytes(b"")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_train_runner.py"),
            "--tinyasr-train-dir", str(REPO_ROOT / "upstream" / "TinyASR" / "train"),
            "--config", str(REPO_ROOT / "configs" / "zapformer_ug_c6.json"),
            "--exp-dir", str(exp_dir),
            "--init-ckpt", str(init_ckpt),
            "--tok-dir", str(tok_dir),
            "--mix", str(mix_path),
            "--dev", str(dev_path),
            "--langs", "ug",
            "--start-step", "31000",
            "--end-step", "36000",
            "--cooldown", "2000",
            "--lr-scale", "0.12",
            "--bpe-dropout", "0.10",
            "--v5-distill", "1",
            "--v5-distill-weight", "0.05",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    json_lines = []
    for line in proc.stdout.splitlines():
        if line.startswith("# PREP:") or line.startswith("# TRAIN:"):
            break
        json_lines.append(line)
    plan = json.loads("\n".join(json_lines))
    cmd = plan["command"]
    assert "--v5-distill" in cmd and cmd[cmd.index("--v5-distill") + 1] == "1"
    assert "--v5-distill-weight" in cmd and cmd[cmd.index("--v5-distill-weight") + 1] == "0.05"
    assert "--v5-distill-langs" in cmd and cmd[cmd.index("--v5-distill-langs") + 1] == "ug"
    assert plan["env"]["V5_BPE_DROPOUT"] == "0.1"


def test_drop_conflicting_duplicate_audio_keeps_true_sentence_label(tmp_path):
    from build_v2_data import drop_conflicting_duplicate_audio

    def rec(name, item_id, text, audio):
        p = tmp_path / name
        p.write_bytes(audio)
        return {"item_id": item_id, "speaker": name[:3], "text": text, "src": p, "is_sent": "-S-" in item_id}

    good = rec("S01_s1", "UYZH-S-0001", "long sentence", b"A")
    bad = rec("S04_w1", "UYZH-W-0001", "word", b"A")
    w1, w2 = rec("S02_w2", "UYZH-W-0002", "x", b"B"), rec("S02_w3", "UYZH-W-0003", "y", b"B")
    same1, same2 = rec("S03_s4", "UYZH-S-0004", "same", b"C"), rec("S03_w4", "UYZH-W-0004", "same", b"C")
    kept, dropped = drop_conflicting_duplicate_audio([good, bad, w1, w2, same1, same2])
    assert kept == [good, same1, same2]
    assert dropped == 3


def test_require_working_teacher_rejects_mostly_blank_output():
    import pytest
    from build_v2_1_data import _require_working_teacher

    _require_working_teacher("ok", ["a"] * 15 + [""] * 10)
    with pytest.raises(RuntimeError):
        _require_working_teacher("broken", [""] * 25)
