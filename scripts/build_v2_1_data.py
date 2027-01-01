#!/usr/bin/env python3
"""Build & persist tinyasr-uyghur v2.1 datasets on Colab SSD + Google Drive cache.

Stages (all idempotent, resumable, and persisted to MyDrive/tinyasr-uyghur/data/v2_1/):
  0. Auto-unpack cached WAV tar shards + manifests from Drive if v2_1_prep_done.ok exists
  1. OpenSLR SLR22 data_thuyg20_sre.tar.gz (Apache-2.0):
     - Exclude any speaker overlapping thuyg20_dev / thuyg20_test
     - Triple-teacher pseudo-labeling:
         T1: UyCode/whisper-large-v3-turbo-uyghur (ct2/fp16, language="uz")
         T2: ElgekAI/W2V-BERT-2.0-Uyghur-UAS (MIT, orthogonal CTC)
         T3: tinyasr v2.0 FFI (causal TDT transducer, beam=4)
     - Keep only clips with pairwise CER <= 5% and passing validate_uey_transcript
  2. Untapped speaker-disjoint CV 28.0 rare-BPE validated.tsv overflow
     + remaining untapped other.tsv (zero overlap with cv28_dev / cv28_test speakers)
  3. RMS-measured absolute target-dBFS augmentation ([-38, -14] dBFS)
     + 15% formant-preserving high-pitch perturbation (+2.0..+4.5 semitones) on
       human female/young-adult clips
     + calibrated -25 dBFS and -35 dBFS eval sets (cv28_cal_n25_300, cv28_cal_n35_300)
  4. Write mix_v2_1_s1.json and mix_v2_1_s2.json
  5. Persist prepared WAV tar shards + .jsonl.gz manifests + v2_1_prep_done.ok to Drive
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from uyghur_script import normalize_uey, validate_uey_transcript  # noqa: E402
from uyghur_script.metrics import compute_cer_wer  # noqa: E402

# Reuse pure DSP & Lhotse helpers from build_v2_data.py
from build_v2_data import (  # noqa: E402
    _bandpass_fft,
    _hpf_1st_order,
    _lpf_1st_order,
    _make_hesitation_clip,
    _make_lhotse_cut,
    _make_rustle_noise,
    _read_jsonl_gz,
    _resample_speed,
    _to_16k_mono_wav,
    _write_jsonl_gz,
    stage1_folkspeech,
)

SLR22_SRE_URLS = (
    "https://openslr.trmal.net/resources/22/data_thuyg20_sre.tar.gz",
    "https://www.openslr.org/resources/22/data_thuyg20_sre.tar.gz",
)

FEMALE_GENDERS = frozenset({"female", "female_feminine", "f", "woman"})
YOUNG_AGES = frozenset({"teens", "twenties"})
FOLK_FEMALE_SPEAKERS = frozenset({"S02", "S04", "FOLK_S02", "FOLK_S04"})

# Rare Uyghur suffixes, loanwords, and punctuation markers used when SentencePiece is absent
RARE_UEY_MARKERS = (
    "؟", "!", "؛", "«", "»", "—",
    "ۋىدېئو", "تېلېفون", "ئىنتېرنېت", "ئېكران", "تېلېگرام", "كومپيۇتېر",
    "پروگرامما", "تېخنولوگىيە", "مۇلازىمەت", "سىستېما", "پىرسەنت",
    "ئەسسالامۇئەلەيكۇم", "غانتىم", "گەنتىم", "ىۋاتىدۇ", "ۇۋاتىدۇ",
)

_THUYG_SPK_RE = re.compile(r"(?:^|[/_\-])([A-Za-z]\d{1,4})(?:[_\-.]|$)")


# ---------------------------------------------------------------------------
# 1. RMS-Measured Absolute Target-dBFS Normalization
# ---------------------------------------------------------------------------


def measure_active_dbfs(
    wav: np.ndarray,
    sr: int = 16000,
    *,
    frame_ms: float = 20.0,
    active_threshold_db: float = -20.0,
) -> float:
    """Measure active-speech RMS level in dBFS (0 dBFS = full-scale sine/square ref 1.0).

    Splits audio into short frames and computes RMS over frames within
    ``active_threshold_db`` of the peak frame RMS so leading/trailing silence
    does not skew the measurement. For stationary signals, active RMS equals
    whole-signal RMS.
    """
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.size == 0:
        return -120.0

    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = x.size // frame_len
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(x * x) + 1e-18))
        return float(20.0 * math.log10(max(rms, 1e-9)))

    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    peak_rms = float(np.max(frame_rms))
    if peak_rms <= 1e-9:
        return -120.0

    thresh = peak_rms * (10.0 ** (active_threshold_db / 20.0))
    active = frame_rms >= thresh
    if not np.any(active):
        rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    else:
        active_samples = frames[active]
        rms = float(np.sqrt(np.mean(active_samples * active_samples) + 1e-18))
    return float(20.0 * math.log10(max(rms, 1e-9)))


def normalize_to_target_dbfs(
    wav: np.ndarray,
    target_dbfs: float,
    *,
    sr: int = 16000,
    peak_limit: float = 0.98,
    max_gain_db: float = 48.0,
) -> np.ndarray:
    """Scale ``wav`` to an exact absolute active-speech RMS level in dBFS with peak clipping guard.

    Replaces relative gain attenuation (which pushed already-quiet clips below
    -45 dBFS) with deterministic RMS-measured absolute dBFS targeting.
    """
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x.copy()

    cur_dbfs = measure_active_dbfs(x, sr=sr)
    if cur_dbfs <= -100.0:
        return x.copy()

    gain_db = max(-max_gain_db, min(max_gain_db, float(target_dbfs) - cur_dbfs))
    scale = float(10.0 ** (gain_db / 20.0))
    out = x.astype(np.float64) * scale

    pk = float(np.max(np.abs(out)))
    if pk > peak_limit and pk > 0.0:
        out = out * (peak_limit / pk)

    return np.clip(out, -peak_limit, peak_limit).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Formant-Preserving High-Pitch Perturbation (+2.0..+4.5 semitones)
# ---------------------------------------------------------------------------


_HAS_FFMPEG_RUBBERBAND: bool | None = None


def _check_ffmpeg_rubberband() -> bool:
    global _HAS_FFMPEG_RUBBERBAND
    if _HAS_FFMPEG_RUBBERBAND is not None:
        return _HAS_FFMPEG_RUBBERBAND
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _HAS_FFMPEG_RUBBERBAND = proc.returncode == 0 and "rubberband" in proc.stdout
    except Exception:
        _HAS_FFMPEG_RUBBERBAND = False
    return _HAS_FFMPEG_RUBBERBAND


def apply_high_pitch_perturbation(
    wav: np.ndarray,
    semitones: float,
    *,
    sr: int = 16000,
) -> np.ndarray:
    """Shift pitch up by ``semitones`` (+2.0..+4.5) while preserving duration & formants.

    Prefers ``ffmpeg`` ``rubberband=pitch=...:formant=preserved`` when compiled
    into ffmpeg; otherwise falls back to ``ffmpeg`` ``asetrate+atempo`` or a
    lightweight pure-NumPy spectral-envelope-preserving pitch shift so it works
    reliably across Colab and local test environments.
    """
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 320 or abs(semitones) < 1e-3:
        return x.copy()

    pitch_ratio = float(2.0 ** (semitones / 12.0))
    if _check_ffmpeg_rubberband():
        with tempfile.TemporaryDirectory(prefix="rb_pitch_") as td:
            in_p = Path(td) / "in.wav"
            out_p = Path(td) / "out.wav"
            sf.write(str(in_p), np.clip(x, -0.99, 0.99), sr, subtype="PCM_16")
            rc = subprocess.call(
                [
                    "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                    "-i", str(in_p),
                    "-af", f"rubberband=pitch={pitch_ratio:.6f}:formant=preserved",
                    "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16",
                    str(out_p),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if rc == 0 and out_p.exists() and out_p.stat().st_size > 100:
                y, y_sr = sf.read(str(out_p), dtype="float32")
                if y_sr == sr and y.size >= 320:
                    if y.ndim > 1:
                        y = y.mean(axis=1)
                    return y.astype(np.float32)

    # Pure-NumPy fallback: resample by mild VTL-like pitch factor + overlap-add duration restore
    # Keeps speech intelligibility and shifts harmonic F0 up by pitch_ratio.
    win_len = 512
    hop = 128
    if x.size <= win_len:
        return x.copy()
    win = np.hanning(win_len).astype(np.float32)
    n_frames = 1 + (x.size - win_len) // hop
    out = np.zeros(x.size + win_len, dtype=np.float32)
    norm = np.zeros(x.size + win_len, dtype=np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    shifted_bins = np.clip(freqs / pitch_ratio, 0.0, freqs[-1])
    for i in range(n_frames):
        st = i * hop
        frame = x[st : st + win_len] * win
        spec = np.fft.rfft(frame)
        mag = np.abs(spec)
        phase = np.angle(spec)
        # Preserve coarse spectral envelope (formants) while shifting fine harmonic peaks
        kernel = np.ones(9, dtype=np.float32) / 9.0
        env = np.convolve(mag, kernel, mode="same") + 1e-6
        fine = mag / env
        fine_shifted = np.interp(shifted_bins, freqs, fine)
        phase_shifted = np.interp(shifted_bins, freqs, phase)
        new_spec = (fine_shifted * env) * np.exp(1j * phase_shifted)
        rec = np.fft.irfft(new_spec, n=win_len).astype(np.float32) * win
        out[st : st + win_len] += rec
        norm[st : st + win_len] += win * win
    valid = norm > 1e-6
    out[valid] /= norm[valid]
    y = out[: x.size]
    # Match original RMS
    orig_rms = float(np.sqrt(np.mean(x * x) + 1e-9))
    new_rms = float(np.sqrt(np.mean(y * y) + 1e-9))
    y = y * (orig_rms / new_rms)
    return np.clip(y, -0.99, 0.99).astype(np.float32)


def _estimate_f0_hz(wav: np.ndarray, sr: int = 16000) -> float:
    """Fast autocorrelation pitch estimate on the highest-energy 200ms voiced slice."""
    x = np.asarray(wav, dtype=np.float32)
    seg_len = min(len(x), int(0.20 * sr))
    if seg_len < 640:
        return 0.0
    # Pick loudest 200ms window
    stride = max(1, seg_len // 2)
    best_e = -1.0
    best_seg = x[:seg_len]
    for st in range(0, max(1, len(x) - seg_len + 1), stride):
        s = x[st : st + seg_len]
        e = float(np.mean(s * s))
        if e > best_e:
            best_e = e
            best_seg = s
    best_seg = best_seg - float(np.mean(best_seg))
    corr = np.correlate(best_seg, best_seg, mode="full")[seg_len - 1 :]
    min_lag = max(1, int(sr / 360.0))  # 360 Hz max
    max_lag = min(len(corr) - 1, int(sr / 75.0))  # 75 Hz min
    if max_lag <= min_lag:
        return 0.0
    peak_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
    return float(sr / peak_lag)


def is_high_pitch_candidate(
    cut: dict[str, Any],
    *,
    speaker_meta: dict[str, dict[str, str]] | None = None,
    wav: np.ndarray | None = None,
    sr: int = 16000,
) -> bool:
    """Return True if clip is a human female or young-adult speaker suitable for child-pitch aug."""
    sup = cut.get("supervisions", [{}])[0]
    spk = str(sup.get("speaker") or "").strip()
    if spk.upper() in FOLK_FEMALE_SPEAKERS:
        return True
    if speaker_meta and spk in speaker_meta:
        meta = speaker_meta[spk]
        g = (meta.get("gender") or "").strip().lower()
        age = (meta.get("age") or "").strip().lower()
        if g in FEMALE_GENDERS or age in YOUNG_AGES:
            return True
        if g in {"male", "male_masculine", "m"} and age not in YOUNG_AGES:
            return False
    # Fallback acoustic F0 heuristic when metadata is absent
    if wav is not None and len(wav) >= 1600:
        return _estimate_f0_hz(wav, sr=sr) >= 165.0
    return False


# ---------------------------------------------------------------------------
# 3. Speaker-Disjoint Filtering & Triple-Teacher Consensus Gate
# ---------------------------------------------------------------------------


def extract_thuyg20_speaker_id(path_or_id: str) -> str:
    """Extract canonical THUYG-20 speaker token (e.g. 'A11', 'B22', 'D4') if present."""
    s = str(path_or_id).strip()
    m = _THUYG_SPK_RE.search(s)
    if m:
        return m.group(1).upper()
    stem = Path(s).stem
    parts = re.split(r"[_\-\s]+", stem)
    if parts and parts[0]:
        return parts[0].upper()
    return stem.upper()


def collect_blocked_speakers(
    manifest_paths: list[Path],
    *,
    include_thuyg_prefix: bool = False,
) -> set[str]:
    """Collect all speaker IDs (and optional THUYG-20 filename prefixes) from eval manifests."""
    blocked: set[str] = set()
    for mp in manifest_paths:
        if not mp.exists():
            continue
        for row in _read_jsonl_gz(mp):
            sup = row.get("supervisions", [{}])[0]
            spk = str(sup.get("speaker") or "").strip()
            if spk:
                blocked.add(spk)
                blocked.add(spk.upper())
                if include_thuyg_prefix:
                    blocked.add(extract_thuyg20_speaker_id(spk))
            if include_thuyg_prefix:
                cid = str(row.get("id") or "")
                if cid:
                    blocked.add(extract_thuyg20_speaker_id(cid))
                srcs = row.get("recording", {}).get("sources", [])
                if srcs:
                    blocked.add(extract_thuyg20_speaker_id(str(srcs[0].get("source") or "")))
    blocked.discard("")
    return blocked


def is_speaker_disjoint(speaker_id: str, blocked_speakers: set[str]) -> bool:
    """Return True iff ``speaker_id`` has zero overlap with ``blocked_speakers``."""
    s = str(speaker_id or "").strip()
    if not s:
        return False
    if s in blocked_speakers or s.upper() in blocked_speakers:
        return False
    thuyg_tok = extract_thuyg20_speaker_id(s)
    if thuyg_tok in blocked_speakers:
        return False
    return True


def evaluate_triple_teacher_consensus(
    t1_whisper: str,
    t2_omniasr: str,
    t3_tinyasr: str,
    *,
    max_cer: float = 0.05,
    avg_logprob: float = 0.0,
    no_speech_prob: float = 0.0,
    compression_ratio: float = 1.0,
) -> tuple[bool, str, dict[str, float]]:
    """Verify cross-family triple-teacher consensus (Whisper + OmniASR-CTC + TinyASR TDT).

    Accepts a pseudo-label **only** when:
      1. Whisper anti-hallucination telemetry is healthy.
      2. Normalized ``t1_whisper`` passes ``validate_uey_transcript`` (canonical UEY).
      3. All three pairwise punctuation-stripped CERs ``CER(T1,T2)``, ``CER(T1,T3)``,
         and ``CER(T2,T3)`` are ``<= max_cer`` (default ``0.05`` = 5%).

    Returns ``(accepted, canonical_uey_text, metrics_dict)``.
    """
    t1 = normalize_uey(t1_whisper or "", repair_initial_hamza=True, normalize_quotes=True)
    t2 = normalize_uey(t2_omniasr or "", repair_initial_hamza=True, normalize_quotes=True)
    t3 = normalize_uey(t3_tinyasr or "", repair_initial_hamza=True, normalize_quotes=True)

    metrics = {"cer_12": 1.0, "cer_13": 1.0, "cer_23": 1.0}
    if not t1 or not t2 or not t3:
        return False, "", metrics
    if avg_logprob < -0.45 or no_speech_prob >= 0.40 or compression_ratio > 2.2:
        return False, "", metrics

    ok_uey, _reason = validate_uey_transcript(t1, allow_digits=True, allow_latin=False)
    if not ok_uey:
        return False, "", metrics

    # Require at least 2 non-space, non-punctuation characters
    stripped_chars = re.sub(r"[\s،؟؛.!\-«»\"'()]+", "", t1)
    if len(stripped_chars) < 2:
        return False, "", metrics

    cer_12 = float(compute_cer_wer([t1], [t2], strip_punct=True)["cer"])
    cer_13 = float(compute_cer_wer([t1], [t3], strip_punct=True)["cer"])
    cer_23 = float(compute_cer_wer([t2], [t3], strip_punct=True)["cer"])
    metrics = {"cer_12": round(cer_12, 6), "cer_13": round(cer_13, 6), "cer_23": round(cer_23, 6)}

    accepted = cer_12 <= max_cer and cer_13 <= max_cer and cer_23 <= max_cer
    return accepted, (t1 if accepted else ""), metrics


def score_rare_bpe_sentence(text: str, sp_processor: Any | None = None) -> float:
    """Score a UEY sentence for rare-BPE density (higher = rarer vocabulary / richer punctuation)."""
    if not text:
        return 0.0
    if sp_processor is not None:
        ids = sp_processor.encode(text, out_type=int)
        if not ids:
            return 0.0
        # Higher BPE piece IDs are rarer merges in SentencePiece BPE
        vocab_sz = max(1, int(sp_processor.get_piece_size()))
        mean_rank = sum(i / vocab_sz for i in ids) / len(ids)
        tail_frac = sum(1 for i in ids if i >= int(vocab_sz * 0.55)) / len(ids)
        punct_bonus = 0.15 if any(p in text for p in ("،", "؟", "!", "؛")) else 0.0
        return float(0.5 * mean_rank + 0.5 * tail_frac + punct_bonus)

    # Lightweight lexical fallback when SentencePiece model isn't loaded
    words = text.split()
    if not words:
        return 0.0
    avg_wlen = sum(len(w) for w in words) / len(words)
    marker_hits = sum(1 for m in RARE_UEY_MARKERS if m in text)
    return float(min(1.0, avg_wlen / 10.0) + 0.25 * marker_hits)


# ---------------------------------------------------------------------------
# 4. Drive Cache Persistence & Fast Unpack (SKILL.md Section 5)
# ---------------------------------------------------------------------------


def unpack_v2_1_cache(
    drive_v21_dir: Path,
    content_root: Path = Path("/content"),
    manifest_dir: Path = Path("/content/manifests"),
) -> bool:
    """Fast-unpack cached v2.1 WAV tar shards + manifests from Drive if v2_1_prep_done.ok exists."""
    done_marker = drive_v21_dir / "v2_1_prep_done.ok"
    if not done_marker.exists():
        return False

    shards_dir = drive_v21_dir / "shards"
    manifests_cache = drive_v21_dir / "manifests"
    if not manifests_cache.exists():
        return False

    print(f"[v2.1 cache] Found {done_marker}; fast-unpacking shards & manifests to SSD...", flush=True)
    t0 = time.time()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    content_root.mkdir(parents=True, exist_ok=True)

    if shards_dir.exists():
        for tar_p in sorted(shards_dir.glob("*.tar")):
            print(f"  Unpacking {tar_p.name}...", flush=True)
            with tarfile.open(tar_p, "r") as tf:
                if sys.version_info >= (3, 12):
                    tf.extractall(path=content_root, filter="data")
                else:
                    tf.extractall(path=content_root)

    copied = 0
    for src_f in sorted(manifests_cache.iterdir()):
        if src_f.is_file() and (src_f.name.endswith(".jsonl.gz") or src_f.name.endswith(".json")):
            shutil.copy2(src_f, manifest_dir / src_f.name)
            copied += 1

    print(f"[v2.1 cache] Unpacked {copied} manifests/mixes + shards in {time.time() - t0:.1f}s.", flush=True)
    return True


def persist_v2_1_cache(
    drive_v21_dir: Path,
    wav_dirs: list[Path],
    manifest_files: list[Path],
    mix_files: list[Path],
    *,
    content_root: Path = Path("/content"),
    max_shard_bytes: int = 1_500_000_000,
) -> Path:
    """Persist prepared v2.1 WAV tar shards + manifests + v2_1_prep_done.ok to Google Drive."""
    shards_dir = drive_v21_dir / "shards"
    manifests_cache = drive_v21_dir / "manifests"
    shards_dir.mkdir(parents=True, exist_ok=True)
    manifests_cache.mkdir(parents=True, exist_ok=True)

    print(f"[v2.1 cache] Persisting WAV shards & manifests to {drive_v21_dir}...", flush=True)
    shard_names: list[str] = []
    shard_idx = 0

    for wdir in wav_dirs:
        if not wdir.exists():
            continue
        wavs = sorted(p for p in wdir.rglob("*.wav") if p.is_file())
        if not wavs:
            continue
        cur_bytes = 0
        cur_batch: list[Path] = []

        def _flush_shard(files: list[Path], idx: int) -> str:
            shard_name = f"v21_wavs_{idx:03d}.tar"
            tmp_tar = shards_dir / f".{shard_name}.tmp"
            final_tar = shards_dir / shard_name
            with tarfile.open(tmp_tar, "w") as tf:
                for fp in files:
                    try:
                        arcname = str(fp.resolve().relative_to(content_root.resolve()))
                    except ValueError:
                        arcname = str(Path("audio_16k") / fp.parent.name / fp.name)
                    tf.add(fp, arcname=arcname)
            os.replace(tmp_tar, final_tar)
            print(f"  Persisted {shard_name} ({len(files)} WAVs)", flush=True)
            return shard_name

        for wp in wavs:
            sz = wp.stat().st_size
            if cur_batch and cur_bytes + sz > max_shard_bytes:
                shard_names.append(_flush_shard(cur_batch, shard_idx))
                shard_idx += 1
                cur_batch = []
                cur_bytes = 0
            cur_batch.append(wp)
            cur_bytes += sz
        if cur_batch:
            shard_names.append(_flush_shard(cur_batch, shard_idx))
            shard_idx += 1

    saved_manifests: list[str] = []
    for mf in list(manifest_files) + list(mix_files):
        if mf.exists():
            shutil.copy2(mf, manifests_cache / mf.name)
            saved_manifests.append(mf.name)

    done_marker = drive_v21_dir / "v2_1_prep_done.ok"
    tmp_done = drive_v21_dir / ".v2_1_prep_done.ok.tmp"
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "shards": shard_names,
        "manifests": saved_manifests,
    }
    tmp_done.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_done, done_marker)
    print(f"[v2.1 cache] Wrote {done_marker} ({len(shard_names)} shards, {len(saved_manifests)} manifests).", flush=True)
    return done_marker


# ---------------------------------------------------------------------------
# 5. Triple-Teacher Batch Inference Helpers (Colab GPU)
# ---------------------------------------------------------------------------


def _require_working_teacher(name: str, hyps: list[str], *, max_empty_frac: float = 0.5) -> None:
    """Abort when a teacher returns mostly blanks: that is a broken install, not hard audio."""
    empty = sum(not h.strip() for h in hyps)
    print(f"  [{name}] {len(hyps) - empty}/{len(hyps)} non-empty hypotheses", flush=True)
    if len(hyps) >= 20 and empty > max_empty_frac * len(hyps):
        raise RuntimeError(f"{name} returned {empty}/{len(hyps)} empty hypotheses; refusing to build pseudo-labels")


def _load_mono_16k(wav_path: Path) -> np.ndarray:
    x, sr = sf.read(str(wav_path), dtype="float32")
    if sr != 16000:
        raise ValueError(f"{wav_path}: expected 16 kHz, got {sr}")
    return x.mean(axis=1) if x.ndim > 1 else x


def _run_whisper_teacher(
    wav_paths: list[Path],
    raw_dir: Path,
) -> list[tuple[str, float, float, float]]:
    """Teacher 1 in its own process.

    CTranslate2 needs the CUDA 12 cuBLAS/cuDNN, while Colab's PyTorch uses CUDA 13. The CUDA 12 libraries
    go to a private directory that only the child process sees, so the training environment is unchanged.
    """
    if not wav_paths:
        return []
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper", "huggingface_hub"], check=True)
    cu12 = raw_dir / "cuda12_libs"
    if not (cu12 / "nvidia/cublas/lib/libcublas.so.12").exists():
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(cu12),
             "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10"],
            check=True,
        )
    job = raw_dir / "whisper_job.json"
    out = raw_dir / "whisper_out.json"
    out.unlink(missing_ok=True)
    job.write_text(json.dumps([str(p) for p in wav_paths]), encoding="utf-8")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        [str(cu12 / "nvidia/cublas/lib"), str(cu12 / "nvidia/cudnn/lib"), env.get("LD_LIBRARY_PATH", "")]
    ).rstrip(":")
    code = (
        "import json, sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import build_v2_1_data as b; "
        "job, out, raw = map(Path, sys.argv[1:4]); "
        "h = b._whisper_worker([Path(p) for p in json.loads(job.read_text())], raw); "
        "out.write_text(json.dumps(h, ensure_ascii=False))"
    )
    subprocess.run([sys.executable, "-c", code, str(job), str(out), str(raw_dir)], check=True, env=env)
    hyps = [tuple(h) for h in json.loads(out.read_text(encoding="utf-8"))]
    if len(hyps) != len(wav_paths):
        raise RuntimeError(f"Whisper returned {len(hyps)} results for {len(wav_paths)} clips")
    return hyps


def _whisper_worker(
    wav_paths: list[Path],
    raw_dir: Path,
    *,
    batch_size: int = 16,
) -> list[tuple[str, float, float, float]]:
    """Teacher 1: UyCode/whisper-large-v3-turbo-uyghur (ct2/fp16, language='uz')."""
    if not wav_paths:
        return []
    print(f"  [Teacher 1] Whisper-v3-turbo-uyghur (CT2 FP16) on {len(wav_paths)} clips...", flush=True)
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    ct2_dir = raw_dir / "uycode_whisper_ct2"
    if not (ct2_dir / "ct2/fp16/model.bin").exists():
        snapshot_download(
            repo_id="UyCode/whisper-large-v3-turbo-uyghur",
            allow_patterns=["ct2/fp16/**"],
            local_dir=str(ct2_dir),
        )
    wmodel = WhisperModel(str(ct2_dir / "ct2/fp16"), device="cuda", compute_type="float16")
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import get_compression_ratio, get_suppressed_tokens

    # Every clip fits one 30 s window, so decode whole batches instead of one file at a time
    tok = Tokenizer(wmodel.hf_tokenizer, True, task="transcribe", language="uz")
    prompt = wmodel.get_prompt(tok, [], without_timestamps=True)
    suppress = get_suppressed_tokens(tok, [-1])
    hyps: list[tuple[str, float, float, float]] = []
    t0 = time.time()
    next_log = 1000
    for st in range(0, len(wav_paths), batch_size):
        feats = np.stack([
            pad_or_trim(wmodel.feature_extractor(_load_mono_16k(wp))) for wp in wav_paths[st : st + batch_size]
        ])
        results = wmodel.model.generate(
            wmodel.encode(feats),
            [prompt] * len(feats),
            beam_size=3,
            max_length=wmodel.max_length,
            suppress_blank=True,
            suppress_tokens=suppress,
            return_scores=True,
            return_no_speech_prob=True,
        )
        for r in results:
            ids = r.sequences_ids[0]
            raw = tok.decode(ids).strip()
            # same average as faster-whisper: total log-prob over tokens plus end-of-text
            avg_lp = float(r.scores[0]) * len(ids) / (len(ids) + 1)
            comp = float(get_compression_ratio(raw)) if raw else 9.0
            txt = normalize_uey(raw, repair_initial_hamza=True, normalize_quotes=True)
            hyps.append((txt, avg_lp if ids else -2.0, float(r.no_speech_prob), comp))
        if len(hyps) >= next_log:
            print(f"    Whisper {len(hyps)}/{len(wav_paths)} ({time.time() - t0:.0f}s)...", flush=True)
            next_log += 1000
    del wmodel
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    _require_working_teacher("Teacher 1 Whisper", [h[0] for h in hyps])
    return hyps


def _run_ctc_teacher(wav_paths: list[Path]) -> list[str]:
    """Teacher 2: ElgekAI/W2V-BERT-2.0-Uyghur-UAS (MIT, orthogonal frame-sync CTC).

    Replaces ElgekAI/OmniASR-CTC-300M-Uyghur-UAS, which ships a raw fairseq2 checkpoint that
    transformers cannot load. Greedy CER 5.1% on cv28_test and 4.5% on thuyg20_test (96 clips each).
    """
    if not wav_paths:
        return []
    repo_id = "ElgekAI/W2V-BERT-2.0-Uyghur-UAS"
    print(f"  [Teacher 2] {repo_id} (CTC) on {len(wav_paths)} clips...", flush=True)
    import torch
    from transformers import AutoModelForCTC, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(repo_id)
    model = AutoModelForCTC.from_pretrained(repo_id, dtype=dtype).to(device).eval()

    hyps: list[str] = []
    t0 = time.time()
    batch_size = 8 if device == "cuda" else 2
    for st in range(0, len(wav_paths), batch_size):
        arrays = [_load_mono_16k(wp) for wp in wav_paths[st : st + batch_size]]
        inputs = processor(arrays, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        with torch.inference_mode():
            pred_ids = model(**inputs).logits.argmax(dim=-1)
        for d in processor.batch_decode(pred_ids):
            hyps.append(normalize_uey(d.strip(), repair_initial_hamza=True, normalize_quotes=True))
        if len(hyps) % 1000 < batch_size:
            print(f"    CTC {len(hyps)}/{len(wav_paths)} ({time.time() - t0:.0f}s)...", flush=True)

    del model, processor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    _require_working_teacher("Teacher 2 CTC", hyps)
    return hyps


def _run_tinyasr_ffi_teacher(
    wav_paths: list[Path],
    model_tzf: Path,
    libtinyasr: Path,
    vad_onnx: Path,
) -> list[str]:
    """Teacher 3: tinyasr v2.0 FFI (causal TDT transducer, full-context beam=4)."""
    if not wav_paths:
        return []
    if not model_tzf.exists() or not libtinyasr.exists():
        print(f"  [Teacher 3] WARNING: missing {model_tzf} or {libtinyasr}; returning empty hyps.", flush=True)
        return [""] * len(wav_paths)

    print(f"  [Teacher 3] TinyASR FFI ({model_tzf.name}, beam=4) on {len(wav_paths)} clips...", flush=True)
    from tinyasr_ffi import TinyAsrFFI

    hyps: list[str] = []
    threads = min(8, os.cpu_count() or 2)
    t0 = time.time()
    with TinyAsrFFI(libtinyasr, model_tzf, vad_onnx, threads=threads) as ffi:
        for idx, wp in enumerate(wav_paths):
            try:
                out = ffi.transcribe_full_context(str(wp), lang="ug", beam=4)
                hyps.append(normalize_uey(out["text"], repair_initial_hamza=True, normalize_quotes=True))
            except Exception:
                hyps.append("")
            if (idx + 1) % 1000 == 0:
                print(f"    TinyASR FFI {idx + 1}/{len(wav_paths)} ({time.time() - t0:.0f}s)...", flush=True)
    _require_working_teacher("Teacher 3 TinyASR", hyps)
    return hyps


# ---------------------------------------------------------------------------
# 6. Pipeline Stages
# ---------------------------------------------------------------------------


def stage1_thuyg20_sre_triple_teacher(
    raw_dir: Path,
    audio_dir: Path,
    manifest_dir: Path,
    v20_model: Path,
    libtinyasr: Path,
    vad_onnx: Path,
    *,
    max_cer: float = 0.05,
) -> tuple[Path, Path]:
    """Download OpenSLR SLR22 data_thuyg20_sre.tar.gz, filter speakers, and triple-teacher label."""
    sre_all = manifest_dir / "thuyg20_sre_pseudo.jsonl.gz"
    sre_punct = manifest_dir / "thuyg20_sre_punct.jsonl.gz"
    if sre_all.exists() and sre_punct.exists():
        print("[build_v2_1 1/4] THUYG-20 SRE manifests already exist; skipping.", flush=True)
        return sre_all, sre_punct

    print("[build_v2_1 1/4] Preparing OpenSLR SLR22 data_thuyg20_sre.tar.gz (Apache-2.0)...", flush=True)
    blocked_thuyg = collect_blocked_speakers(
        [manifest_dir / "thuyg20_dev.jsonl.gz", manifest_dir / "thuyg20_test.jsonl.gz"],
        include_thuyg_prefix=True,
    )
    print(f"  Blocked THUYG-20 dev/test speaker tokens: {len(blocked_thuyg)}", flush=True)

    sre_extract = raw_dir / "data_thuyg20_sre"
    sre_tar = raw_dir / "data_thuyg20_sre.tar.gz"
    if not sre_extract.exists():
        if not sre_tar.exists():
            downloaded = False
            for url in SLR22_SRE_URLS:
                rc = subprocess.call(["wget", "-q", url, "-O", str(sre_tar)])
                if rc == 0 and sre_tar.exists() and sre_tar.stat().st_size > 10_000_000:
                    downloaded = True
                    break
            if not downloaded:
                raise RuntimeError("Failed to download OpenSLR SLR22 data_thuyg20_sre.tar.gz")
        sre_extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(sre_tar, "r:gz") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(path=sre_extract, filter="data")
            else:
                tf.extractall(path=sre_extract)
        sre_tar.unlink(missing_ok=True)

    sre_wavs_dir = audio_dir / "thuyg20_sre_16k"
    sre_wavs_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, str, Path, float]] = []
    skipped_spk = 0
    for src_wav in sorted(sre_extract.rglob("*.wav")):
        spk = extract_thuyg20_speaker_id(src_wav.name)
        if not is_speaker_disjoint(spk, blocked_thuyg):
            skipped_spk += 1
            continue
        dst_wav = sre_wavs_dir / f"sre_{spk}_{src_wav.stem}.wav"
        dur = _to_16k_mono_wav(src_wav, dst_wav)
        if dur is None or dur < 1.5 or dur > 28.0:
            continue
        candidates.append((f"thuyg20-sre-{spk}-{src_wav.stem}", f"sre_{spk}", dst_wav, dur))

    print(f"  Eligible SRE clips: {len(candidates)} (excluded {skipped_spk} dev/test-speaker clips)", flush=True)
    wav_list = [c[2] for c in candidates]

    t1_hyps = _run_whisper_teacher(wav_list, raw_dir)
    t2_hyps = _run_ctc_teacher(wav_list)
    t3_hyps = _run_tinyasr_ffi_teacher(wav_list, v20_model, libtinyasr, vad_onnx)

    accepted_cuts: list[dict[str, Any]] = []
    punct_cuts: list[dict[str, Any]] = []
    for (cid, spk, wp, dur), (w_txt, avg_lp, no_sp, comp), o_txt, v_txt in zip(candidates, t1_hyps, t2_hyps, t3_hyps):
        ok, final_txt, _m = evaluate_triple_teacher_consensus(
            w_txt,
            o_txt,
            v_txt,
            max_cer=max_cer,
            avg_logprob=avg_lp,
            no_speech_prob=no_sp,
            compression_ratio=comp,
        )
        if not ok:
            continue
        cut = _make_lhotse_cut(cid, wp, dur, final_txt, speaker=spk)
        accepted_cuts.append(cut)
        if any(p in final_txt for p in (".", "،", "؟", "!")):
            punct_cuts.append(cut)

    _write_jsonl_gz(sre_all, accepted_cuts)
    _write_jsonl_gz(sre_punct, punct_cuts)
    total_h = sum(c["duration"] for c in accepted_cuts) / 3600.0
    print(f"[build_v2_1 1/4] THUYG-20 SRE accepted: {len(accepted_cuts)} cuts ({total_h:.2f}h), punct={len(punct_cuts)}", flush=True)
    return sre_all, sre_punct


def stage2_cv28_rare_overflow_and_other(
    drive_raw_tar: Path,
    raw_dir: Path,
    audio_dir: Path,
    manifest_dir: Path,
    tok_model: Path,
    v20_model: Path,
    libtinyasr: Path,
    vad_onnx: Path,
    *,
    max_rare_overflow: int = 25000,
    max_remaining_other: int = 16000,
    max_cer: float = 0.05,
) -> tuple[Path, Path, dict[str, dict[str, str]]]:
    """Mine untapped speaker-disjoint CV 28.0 rare-BPE validated.tsv overflow + remaining other.tsv."""
    out_all = manifest_dir / "cv28_v21_overflow_other.jsonl.gz"
    out_punct = manifest_dir / "cv28_v21_overflow_punct.jsonl.gz"
    meta_cache = manifest_dir / "cv28_speaker_meta.json"

    speaker_meta: dict[str, dict[str, str]] = {}
    if meta_cache.exists():
        speaker_meta = json.loads(meta_cache.read_text(encoding="utf-8"))

    if out_all.exists() and out_punct.exists() and meta_cache.exists():
        print("[build_v2_1 2/4] CV28 v2.1 rare-BPE overflow & other manifests already exist; skipping.", flush=True)
        return out_all, out_punct, speaker_meta

    print("[build_v2_1 2/4] Mining untapped speaker-disjoint CV 28.0 rare-BPE overflow + remaining other.tsv...", flush=True)
    blocked_speakers = collect_blocked_speakers(
        [manifest_dir / "cv28_dev.jsonl.gz", manifest_dir / "cv28_test.jsonl.gz"],
        include_thuyg_prefix=False,
    )
    existing_stems: set[str] = set()
    for name in ("cv28_train.jsonl.gz", "cv28_other_and_conv.jsonl.gz"):
        mp = manifest_dir / name
        if mp.exists():
            for r in _read_jsonl_gz(mp):
                srcs = r.get("recording", {}).get("sources", [])
                if srcs:
                    existing_stems.add(Path(srcs[0]["source"]).stem)
                cid = str(r.get("id") or "")
                for prefix in ("cv28-train-", "cv28-conv-", "cv28-oth-", "cv28-othp-"):
                    if cid.startswith(prefix):
                        existing_stems.add(cid[len(prefix):])

    tsv_dir = raw_dir / "cv28_tsvs"
    tsv_dir.mkdir(parents=True, exist_ok=True)
    other_tsv = tsv_dir / "other.tsv"
    val_tsv = tsv_dir / "validated.tsv"

    if not other_tsv.exists() or not val_tsv.exists():
        print("  Extracting other.tsv and validated.tsv from Drive tarball...", flush=True)
        with tarfile.open(drive_raw_tar, "r:gz") as tf:
            for m in tf.getmembers():
                bn = Path(m.name).name
                if bn in ("other.tsv", "validated.tsv") and m.isfile():
                    f = tf.extractfile(m)
                    if f is not None:
                        (tsv_dir / bn).write_bytes(f.read())
                if other_tsv.exists() and val_tsv.exists():
                    break

    sp_proc = None
    if tok_model.exists():
        try:
            import sentencepiece as spm
            sp_proc = spm.SentencePieceProcessor()
            sp_proc.load(str(tok_model))
        except Exception:
            sp_proc = None

    # 2A. Untapped validated.tsv overflow ranked by rare-BPE density + inverse speaker cap
    rare_candidates: list[tuple[float, dict[str, str]]] = []
    if val_tsv.exists():
        with val_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                cid = (row.get("client_id") or "").strip()
                if not cid:
                    continue
                if cid not in speaker_meta:
                    speaker_meta[cid] = {
                        "gender": (row.get("gender") or "").strip().lower(),
                        "age": (row.get("age") or "").strip().lower(),
                    }
                if not is_speaker_disjoint(cid, blocked_speakers):
                    continue
                path_name = (row.get("path") or "").strip()
                stem = Path(path_name).stem
                if not path_name or stem in existing_stems:
                    continue
                sent = normalize_uey((row.get("sentence") or "").strip(), repair_initial_hamza=True, normalize_quotes=True)
                if not sent or not validate_uey_transcript(sent, allow_digits=True, allow_latin=False)[0]:
                    continue
                score = score_rare_bpe_sentence(sent, sp_proc)
                rare_candidates.append((score, {"path": path_name, "client_id": cid, "sentence": sent, "src": "rare_overflow"}))

    rare_candidates.sort(key=lambda x: x[0], reverse=True)
    rare_rows: list[dict[str, str]] = []
    per_spk_count: dict[str, int] = defaultdict(int)
    for _sc, item in rare_candidates:
        if per_spk_count[item["client_id"]] >= 200:
            continue
        rare_rows.append(item)
        per_spk_count[item["client_id"]] += 1
        if len(rare_rows) >= max_rare_overflow:
            break

    # 2B. Remaining untapped other.tsv clips (speaker-disjoint)
    other_rows: list[dict[str, str]] = []
    if other_tsv.exists():
        with other_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                cid = (row.get("client_id") or "").strip()
                if not cid:
                    continue
                if cid not in speaker_meta:
                    speaker_meta[cid] = {
                        "gender": (row.get("gender") or "").strip().lower(),
                        "age": (row.get("age") or "").strip().lower(),
                    }
                if not is_speaker_disjoint(cid, blocked_speakers):
                    continue
                path_name = (row.get("path") or "").strip()
                stem = Path(path_name).stem
                if not path_name or stem in existing_stems:
                    continue
                sent = normalize_uey((row.get("sentence") or "").strip(), repair_initial_hamza=True, normalize_quotes=True)
                if not sent or not validate_uey_transcript(sent, allow_digits=True, allow_latin=False)[0]:
                    continue
                other_rows.append({"path": path_name, "client_id": cid, "sentence": sent, "src": "other_v21"})

    rng = random.Random(202621)
    if len(other_rows) > max_remaining_other:
        rng.shuffle(other_rows)
        other_rows = other_rows[:max_remaining_other]

    meta_cache.write_text(json.dumps(speaker_meta, ensure_ascii=False), encoding="utf-8")
    print(f"  Selected untapped CV28: rare_overflow={len(rare_rows)}, remaining_other={len(other_rows)}", flush=True)

    wanted = {r["path"]: r for r in (rare_rows + other_rows)}
    mp3_dir = raw_dir / "cv28_v21_mp3"
    wav_dir = audio_dir / "cv28_v21_16k"
    mp3_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    missing = {k for k in wanted if not (wav_dir / (Path(k).stem + ".wav")).exists()}
    if missing:
        print(f"  Streaming {len(missing)} untapped CV28 clips from Drive tarball...", flush=True)
        extracted = 0
        with tarfile.open(drive_raw_tar, "r:gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                bn = Path(m.name).name
                if bn in missing:
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    mp3_p = mp3_dir / bn
                    mp3_p.write_bytes(f.read())
                    wav_p = wav_dir / (Path(bn).stem + ".wav")
                    _to_16k_mono_wav(mp3_p, wav_p)
                    mp3_p.unlink(missing_ok=True)
                    extracted += 1
                    if extracted % 2000 == 0:
                        print(f"    Extracted & converted {extracted}/{len(missing)} clips...", flush=True)
                    if extracted >= len(missing):
                        break

    verified_cuts: list[dict[str, Any]] = []
    punct_cuts: list[dict[str, Any]] = []

    for r in rare_rows:
        wp = wav_dir / (Path(r["path"]).stem + ".wav")
        if not wp.exists():
            continue
        dur = float(sf.info(str(wp)).duration)
        if 1.0 <= dur <= 28.0:
            cut = _make_lhotse_cut(f"cv28-rare-{Path(r['path']).stem}", wp, dur, r["sentence"], speaker=r["client_id"])
            verified_cuts.append(cut)
            if any(p in r["sentence"] for p in (".", "،", "؟", "!")):
                punct_cuts.append(cut)

    other_ready: list[tuple[dict[str, str], Path, float]] = []
    for r in other_rows:
        wp = wav_dir / (Path(r["path"]).stem + ".wav")
        if not wp.exists():
            continue
        dur = float(sf.info(str(wp)).duration)
        if 1.0 <= dur <= 28.0:
            other_ready.append((r, wp, dur))

    if other_ready:
        other_wavs = [wp for _r, wp, _d in other_ready]
        t1_hyps = _run_whisper_teacher(other_wavs, raw_dir)
        t2_hyps = _run_ctc_teacher(other_wavs)

        def _confirms_prompt(ref: str, hyp: str) -> bool:
            return bool(hyp) and compute_cer_wer([ref], [hyp], strip_punct=True)["cer"] <= max_cer

        # Teacher 3 is slow (CPU) and only needed where T1 and T2 do not both confirm the human prompt
        prompt_ok = [
            _confirms_prompt(r["sentence"], w[0]) and _confirms_prompt(r["sentence"], o)
            for (r, _wp, _d), w, o in zip(other_ready, t1_hyps, t2_hyps)
        ]
        # ...and where T1 and T2 agree with each other (consensus requires it anyway)
        need_t3 = [
            i for i, ok in enumerate(prompt_ok)
            if not ok and t1_hyps[i][0] and _confirms_prompt(t1_hyps[i][0], t2_hyps[i])
        ]
        t3_hyps = [""] * len(other_wavs)
        for i, h in zip(need_t3, _run_tinyasr_ffi_teacher([other_wavs[i] for i in need_t3], v20_model, libtinyasr, vad_onnx)):
            t3_hyps[i] = h

        other_ok = 0
        for (r, wp, dur), (w_txt, avg_lp, no_sp, comp), o_txt, v_txt, confirmed in zip(
            other_ready, t1_hyps, t2_hyps, t3_hyps, prompt_ok
        ):
            if confirmed:
                cut = _make_lhotse_cut(f"cv28-oth21-{Path(r['path']).stem}", wp, dur, r["sentence"], speaker=r["client_id"])
                verified_cuts.append(cut)
                if any(p in r["sentence"] for p in (".", "،", "؟", "!")):
                    punct_cuts.append(cut)
                other_ok += 1
            else:
                ok, consensus_txt, _m = evaluate_triple_teacher_consensus(
                    w_txt, o_txt, v_txt,
                    max_cer=max_cer, avg_logprob=avg_lp, no_speech_prob=no_sp, compression_ratio=comp,
                )
                if ok:
                    cut = _make_lhotse_cut(f"cv28-oth21p-{Path(r['path']).stem}", wp, dur, consensus_txt, speaker=r["client_id"])
                    verified_cuts.append(cut)
                    if any(p in consensus_txt for p in (".", "،", "؟", "!")):
                        punct_cuts.append(cut)
                    other_ok += 1
        print(f"  Remaining other.tsv triple-teacher accepted: {other_ok}/{len(other_ready)}", flush=True)

    _write_jsonl_gz(out_all, verified_cuts)
    _write_jsonl_gz(out_punct, punct_cuts)
    print(f"[build_v2_1 2/4] Wrote {len(verified_cuts)} cuts ({len(punct_cuts)} punct) -> {out_all}", flush=True)
    return out_all, out_punct, speaker_meta


def stage3_calibrated_aug_and_eval(
    raw_dir: Path,
    audio_dir: Path,
    manifest_dir: Path,
    source_manifests: list[Path],
    speaker_meta: dict[str, dict[str, str]],
    *,
    target_hours: float = 120.0,
    high_pitch_prob: float = 0.15,
) -> tuple[Path, Path, Path, Path, Path]:
    """Build RMS-calibrated -25/-35 dBFS eval sets + absolute-dBFS & 15% high-pitch aug."""
    aug_all = manifest_dir / "v21_cal_aug.jsonl.gz"
    aug_punct = manifest_dir / "v21_cal_aug_punct.jsonl.gz"
    cal_n25 = manifest_dir / "cv28_cal_n25_300.jsonl.gz"
    cal_n35 = manifest_dir / "cv28_cal_n35_300.jsonl.gz"
    noise_v21_dir = Path("/content/noise_wavs_v21")
    noise_v21_dir.mkdir(parents=True, exist_ok=True)

    # Load SLR28 RIRs & noises
    slr28_dir = raw_dir / "RIRS_NOISES"
    if not slr28_dir.exists():
        z = raw_dir / "rirs_noises.zip"
        if not z.exists():
            rc = subprocess.call(["wget", "-q", "https://openslr.trmal.net/resources/28/rirs_noises.zip", "-O", str(z)])
            if rc != 0:
                subprocess.run(["wget", "-q", "https://www.openslr.org/resources/28/rirs_noises.zip", "-O", str(z)], check=True)
        subprocess.run(["unzip", "-q", str(z), "-d", str(raw_dir)], check=True)
        z.unlink(missing_ok=True)

    rirs = sorted(str(p) for p in slr28_dir.rglob("*.wav") if "rir" in p.name.lower() or "simulated_rirs" in str(p).lower() or "real_rirs" in str(p).lower())
    noises = sorted(str(p) for p in slr28_dir.rglob("*.wav") if "pointsource_noises" in str(p).lower() or "isotropic_noises" in str(p).lower())

    rng_pool = random.Random(202624)
    rir_pool: list[np.ndarray] = []
    for rp in rng_pool.sample(rirs, min(60, len(rirs))):
        try:
            x, sr = sf.read(rp, dtype="float32")
            if sr == 16000 and x.ndim == 1 and len(x) > 100:
                x = x[:16000]
                if float(np.abs(x).max()) > 1e-6:
                    rir_pool.append(x / (np.linalg.norm(x) + 1e-8))
        except Exception:
            pass
    noise_pool: list[np.ndarray] = []
    for np_str in rng_pool.sample(noises, min(60, len(noises))):
        try:
            x, sr = sf.read(np_str, dtype="float32")
            if x.ndim > 1:
                x = x[:, 0]
            if sr == 16000 and len(x) >= 16000:
                noise_pool.append(x)
        except Exception:
            pass

    if not any(noise_v21_dir.glob("*.wav")):
        for idx, nz in enumerate(noise_pool[:20]):
            seg = nz[:48000]
            target_db = rng_pool.uniform(-38.0, -20.0)
            sf.write(str(noise_v21_dir / f"slr28_cal_{idx:02d}.wav"), normalize_to_target_dbfs(seg, target_db), 16000, subtype="PCM_16")
        for idx in range(10):
            r = _make_rustle_noise(32000, rng_pool)
            sf.write(str(noise_v21_dir / f"rustle_cal_{idx:02d}.wav"), normalize_to_target_dbfs(r, rng_pool.uniform(-38.0, -24.0)), 16000, subtype="PCM_16")

    def mix_noise_snr(sig: np.ndarray, nz: np.ndarray, snr_db: float) -> np.ndarray:
        if len(nz) < len(sig):
            nz = np.tile(nz, (len(sig) // len(nz)) + 1)
        off = rng_pool.randrange(0, max(1, len(nz) - len(sig)))
        seg = nz[off : off + len(sig)]
        s_rms = float(np.sqrt(np.mean(sig**2) + 1e-9))
        n_rms = float(np.sqrt(np.mean(seg**2) + 1e-9))
        scale = s_rms / (n_rms * (10.0 ** (snr_db / 20.0)) + 1e-9)
        return (sig + seg * scale).astype(np.float32)

    # 3A. Deterministic RMS-calibrated -25 dBFS and -35 dBFS eval suites (seed=42)
    for target_db, tag, out_manifest in (
        (-25.0, "n25", cal_n25),
        (-35.0, "n35", cal_n35),
    ):
        if out_manifest.exists():
            continue
        print(f"[build_v2_1 3/4] Building calibrated {target_db:.0f} dBFS eval suite ({out_manifest.name})...", flush=True)
        cal_dir = audio_dir / f"cv28_cal_{tag}_300"
        cal_dir.mkdir(parents=True, exist_ok=True)
        rng_c = random.Random(42)
        cv_test_lines = _read_jsonl_gz(manifest_dir / "cv28_test.jsonl.gz")
        step = max(1, len(cv_test_lines) // 300)
        sub300 = cv_test_lines[::step][:300]
        rows: list[dict[str, Any]] = []
        for idx, cut in enumerate(sub300):
            src_p = cut["recording"]["sources"][0]["source"]
            if not os.path.exists(src_p):
                continue
            wav, sr = sf.read(src_p, dtype="float32")
            if sr != 16000 or wav.ndim != 1:
                continue
            wav = _lpf_1st_order(wav, rng_c.uniform(2600.0, 3400.0))
            rustle = _make_rustle_noise(len(wav), rng_c)
            wav = mix_noise_snr(wav, rustle, rng_c.uniform(8.0, 14.0))
            wav = normalize_to_target_dbfs(wav, target_db, sr=16000)
            out_w = cal_dir / f"cal_{tag}_{idx:04d}.wav"
            sf.write(str(out_w), wav, 16000, subtype="PCM_16")
            txt = cut["supervisions"][0]["text"]
            spk = cut["supervisions"][0].get("speaker", "spk")
            rows.append(_make_lhotse_cut(f"{cut['id']}_cal_{tag}", out_w, len(wav) / 16000.0, txt, speaker=spk))
        _write_jsonl_gz(out_manifest, rows)
        print(f"  Wrote {len(rows)} calibrated {target_db:.0f} dBFS cuts -> {out_manifest}", flush=True)

    # 3B. Offline absolute-dBFS ([-38, -14] dBFS) + 15% formant-preserving high-pitch aug
    if aug_all.exists() and aug_punct.exists():
        print("[build_v2_1 3/4] v21_cal_aug manifests already exist; skipping.", flush=True)
        return aug_all, aug_punct, cal_n25, cal_n35, noise_v21_dir

    print(f"[build_v2_1 3/4] Synthesizing {target_hours:.0f}h calibrated-dBFS + 15% high-pitch aug...", flush=True)
    aug_wav_dir = Path("/content/v21_aug_wavs")
    aug_wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202625)

    pool_cuts: list[dict[str, Any]] = []
    for mp in source_manifests:
        if mp.exists():
            pool_cuts.extend(_read_jsonl_gz(mp))
    rng.shuffle(pool_cuts)

    target_sec = target_hours * 3600.0
    acc_sec = 0.0
    all_rows: list[dict[str, Any]] = []
    punct_rows: list[dict[str, Any]] = []
    high_pitch_count = 0
    out_idx = 0

    for idx, cut in enumerate(pool_cuts):
        if acc_sec >= target_sec:
            break
        src_p = cut["recording"]["sources"][0]["source"]
        if not os.path.exists(src_p):
            continue
        wav, sr = sf.read(src_p, dtype="float32")
        if sr != 16000 or wav.ndim != 1 or len(wav) < 16000:
            continue
        txt = cut["supervisions"][0]["text"]
        spk = cut["supervisions"][0].get("speaker", "spk")
        has_punct = any(p in txt for p in (".", "،", "؟", "!"))

        # 15% formant-preserving high-pitch perturbation (+2.0..+4.5 semitones) on female/young-adult clips
        pitch_tag = ""
        if rng.random() < high_pitch_prob and is_high_pitch_candidate(cut, speaker_meta=speaker_meta, wav=wav, sr=16000):
            semitones = rng.uniform(2.0, 4.5)
            wav = apply_high_pitch_perturbation(wav, semitones, sr=16000)
            high_pitch_count += 1
            pitch_tag = "hp_"

        r_prof = rng.random()
        if r_prof < 0.35:
            # Profile 1: Calibrated Bedside Close-Mic ([-38, -22] dBFS absolute RMS)
            if rng.random() < 0.5:
                wav = _lpf_1st_order(wav, rng.uniform(2400.0, 3800.0))
            else:
                wav = _hpf_1st_order(wav, rng.uniform(180.0, 420.0))
            rustle = _make_rustle_noise(len(wav), rng)
            wav = mix_noise_snr(wav, rustle, rng.uniform(4.0, 15.0))
            if noise_pool and rng.random() < 0.5:
                wav = mix_noise_snr(wav, rng.choice(noise_pool), rng.uniform(6.0, 18.0))
            wav = normalize_to_target_dbfs(wav, rng.uniform(-38.0, -22.0), sr=16000)
            tag = f"{pitch_tag}p1bed"
        elif r_prof < 0.60:
            # Profile 2: Speed Perturbation ([-30, -14] dBFS)
            spd = rng.choice([0.88, 0.90, 0.94, 1.06, 1.10, 1.14])
            wav = _resample_speed(wav, spd)
            wav = normalize_to_target_dbfs(wav, rng.uniform(-30.0, -14.0), sr=16000)
            tag = f"{pitch_tag}p2spd"
        elif r_prof < 0.85:
            # Profile 3: Low-SNR (0..12 dB) + Reverb + 50% Mobile Band-Pass ([-34, -14] dBFS)
            if rir_pool:
                h = rng.choice(rir_pool)
                nfft = 1 << (len(wav) + len(h) - 1).bit_length()
                rev = np.fft.irfft(np.fft.rfft(wav, nfft) * np.fft.rfft(h, nfft), nfft)[: len(wav)].astype(np.float32)
                rev *= float(np.sqrt(np.mean(wav**2) + 1e-9)) / float(np.sqrt(np.mean(rev**2) + 1e-9))
                wav = rev
            if noise_pool:
                wav = mix_noise_snr(wav, rng.choice(noise_pool), rng.uniform(0.0, 12.0))
            if rng.random() < 0.5:
                wav = _bandpass_fft(wav, 80.0, rng.uniform(3600.0, 5500.0))
            wav = normalize_to_target_dbfs(wav, rng.uniform(-34.0, -14.0), sr=16000)
            tag = f"{pitch_tag}p3snr"
        else:
            # Profile 4: Hesitation / Breath / Thump Immunity ([-36, -16] dBFS)
            hes = _make_hesitation_clip(rng.uniform(0.25, 0.70), rng)
            wav = np.concatenate([hes, wav]) if rng.random() < 0.65 else np.concatenate([wav, hes])
            wav = normalize_to_target_dbfs(wav, rng.uniform(-36.0, -16.0), sr=16000)
            tag = f"{pitch_tag}p4hes"

        dur = len(wav) / 16000.0
        if dur < 1.0 or dur > 28.0:
            continue
        out_w = aug_wav_dir / f"v21_{tag}_{out_idx:06d}.wav"
        sf.write(str(out_w), np.clip(wav, -0.99, 0.99), 16000, subtype="PCM_16")
        new_cut = _make_lhotse_cut(f"v21aug-{tag}-{out_idx:06d}", out_w, dur, txt, speaker=spk)
        all_rows.append(new_cut)
        if has_punct:
            punct_rows.append(new_cut)
        acc_sec += dur
        out_idx += 1
        if out_idx % 5000 == 0:
            print(f"  Synthesized {out_idx} clips ({acc_sec/3600:.2f}h / {target_hours:.0f}h, high_pitch={high_pitch_count})...", flush=True)

    _write_jsonl_gz(aug_all, all_rows)
    _write_jsonl_gz(aug_punct, punct_cuts := punct_rows)
    print(
        f"[build_v2_1 3/4] Done: {len(all_rows)} cuts ({acc_sec/3600:.2f}h), "
        f"punct_only={len(punct_cuts)}, high_pitch={high_pitch_count}",
        flush=True,
    )
    return aug_all, aug_punct, cal_n25, cal_n35, noise_v21_dir


MIN_MIX_CUTS = 200  # the sampler repeats each source forever, so a 4-clip source at 8% is pure memorisation


def _write_normalized_mix(
    path: Path, weighted_manifests: list[tuple[Path, float]], *, min_cuts: int = MIN_MIX_CUTS
) -> Path:
    """Write a mix JSON from manifests with at least ``min_cuts`` cuts, weights normalized to 1.0."""
    active: list[tuple[str, float]] = []
    for mp, w in weighted_manifests:
        n = len(_read_jsonl_gz(mp)) if mp.exists() else 0
        if w > 0.0 and n >= min_cuts:
            active.append((str(mp), float(w)))
        else:
            print(f"  [mix] {path.name}: leaving out {mp.name} ({n} cuts)", flush=True)
    if not active:
        raise RuntimeError(f"No non-empty manifests available to write {path}")
    tot = sum(w for _, w in active)
    mix = {p: round(w / tot, 6) for p, w in active}
    path.write_text(json.dumps(mix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/content/raw"))
    ap.add_argument("--audio-dir", type=Path, default=Path("/content/audio_16k"))
    ap.add_argument("--manifest-dir", type=Path, default=Path("/content/manifests"))
    ap.add_argument("--tok-model", type=Path, default=Path("/content/tok_ug/ug/tokenizer.model"))
    ap.add_argument("--v20-model", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur/export/v2.0/ug_v2.0.tzf.gz"))
    ap.add_argument("--libtinyasr", type=Path, default=Path("/content/dkaraush-tinyasr/target/release/libtinyasr.so"))
    ap.add_argument("--vad-onnx", type=Path, default=Path("/content/dkaraush-tinyasr/models/silero_vad.onnx.gz"))
    ap.add_argument("--aug-hours", type=float, default=120.0)
    ap.add_argument("--max-rare-overflow", type=int, default=25000)
    ap.add_argument("--max-remaining-other", type=int, default=16000)
    ap.add_argument("--force", action="store_true", help="Rebuild even if v2_1_prep_done.ok exists on Drive.")
    args = ap.parse_args()

    drive_v21_dir = args.drive_root / "data" / "v2_1"
    if not args.force and unpack_v2_1_cache(drive_v21_dir, content_root=Path("/content"), manifest_dir=args.manifest_dir):
        return 0

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    # Ensure FolkSpeech manifests are present
    folk_train, folk_sent_punct, folk_test = stage1_folkspeech(args.raw_dir, args.audio_dir, args.manifest_dir)

    # Verified CV28 extras prepared for v2.0. v2.1 starts from v1.1, which never saw them, and stage 2
    # below excludes them from its own overflow mining, so they must be in the mix explicitly.
    cv28_v20_extra = args.manifest_dir / "cv28_other_and_conv.jsonl.gz"
    if not cv28_v20_extra.exists():
        raise FileNotFoundError(f"{cv28_v20_extra} missing; run scripts/build_v2_data.py first")

    # Stage 1: THUYG-20 SRE triple-teacher pseudo-labeling
    v20_model = args.v20_model
    if not v20_model.exists():
        v11_fallback = args.drive_root / "export/v1.1/ug_v1.1.tzf.gz"
        if v11_fallback.exists():
            v20_model = v11_fallback

    sre_all, sre_punct = stage1_thuyg20_sre_triple_teacher(
        args.raw_dir, args.audio_dir, args.manifest_dir, v20_model, args.libtinyasr, args.vad_onnx
    )

    # Stage 2: Untapped CV28 rare-BPE validated.tsv overflow + remaining other.tsv
    cv28_tar = args.drive_root / "raw/1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz"
    cv28_overflow_all, cv28_overflow_punct, speaker_meta = stage2_cv28_rare_overflow_and_other(
        cv28_tar,
        args.raw_dir,
        args.audio_dir,
        args.manifest_dir,
        args.tok_model,
        v20_model,
        args.libtinyasr,
        args.vad_onnx,
        max_rare_overflow=args.max_rare_overflow,
        max_remaining_other=args.max_remaining_other,
    )

    # Stage 3: Calibrated -25/-35 dBFS eval sets + absolute-dBFS & 15% high-pitch aug
    aug_sources = [
        args.manifest_dir / "cv28_train.jsonl.gz",
        folk_train,
        cv28_v20_extra,
        cv28_overflow_all,
        sre_all,
    ]
    aug_all, aug_punct, cal_n25, cal_n35, noise_v21_dir = stage3_calibrated_aug_and_eval(
        args.raw_dir,
        args.audio_dir,
        args.manifest_dir,
        aug_sources,
        speaker_meta,
        target_hours=args.aug_hours,
    )

    # Stage 4: Write mix_v2_1_s1.json and mix_v2_1_s2.json
    mix_s1 = _write_normalized_mix(
        args.manifest_dir / "mix_v2_1_s1.json",
        [
            (args.manifest_dir / "cv28_train.jsonl.gz", 0.30),
            (args.manifest_dir / "thuyg20_train.jsonl.gz", 0.02),
            (sre_all, 0.10),
            (cv28_overflow_all, 0.18),
            (cv28_v20_extra, 0.10),
            (folk_train, 0.10),
            (aug_all, 0.30),
        ],
    )
    mix_s2 = _write_normalized_mix(
        args.manifest_dir / "mix_v2_1_s2.json",
        [
            (args.manifest_dir / "cv28_train.jsonl.gz", 0.45),
            (cv28_overflow_punct, 0.15),
            (sre_punct, 0.08),
            (folk_sent_punct, 0.10),
            (aug_punct, 0.22),
        ],
    )
    print(f"[build_v2_1 4/4] Wrote {mix_s1} and {mix_s2}", flush=True)

    # Stage 5: Persist prepared WAV tar shards + manifests + v2_1_prep_done.ok to Drive
    wav_dirs_to_cache = [
        args.audio_dir / "folkspeech_16k",
        args.audio_dir / "thuyg20_sre_16k",
        args.audio_dir / "cv28_v21_16k",
        args.audio_dir / "cv28_extra_16k",
        args.audio_dir / "cv28_cal_n25_300",
        args.audio_dir / "cv28_cal_n35_300",
        Path("/content/v21_aug_wavs"),
        noise_v21_dir,
    ]
    manifests_to_cache = [
        folk_train,
        folk_sent_punct,
        folk_test,
        cv28_v20_extra,
        sre_all,
        sre_punct,
        cv28_overflow_all,
        cv28_overflow_punct,
        aug_all,
        aug_punct,
        cal_n25,
        cal_n35,
    ]
    persist_v2_1_cache(
        drive_v21_dir,
        wav_dirs_to_cache,
        manifests_to_cache,
        [mix_s1, mix_s2],
        content_root=Path("/content"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
