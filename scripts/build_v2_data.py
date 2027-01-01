#!/usr/bin/env python3
"""Build v2.0 conversational + bedside acoustic robustness datasets on Colab SSD.

Stages (all idempotent / resumable):
  1. UyZh-FolkSpeech (CC-BY-4.0): strict ID-disjoint split -> folk_test_400 + folk_train
  2. CV 28.0 other.tsv (dual-teacher verified with UyCode/whisper-large-v3-turbo-uyghur + v1.1 FFI)
     + CV 28.0 speaker-overflow conversational & tech-loanword mine (0 overlap with dev/test speakers)
  3. Offline 120h Bedside / Speed / Low-SNR / Hesitation WAV synthesis (/content/v2_aug_wavs/)
     + deterministic cv28_bedside_test_300 (seed=42) + /content/noise_wavs_v2/
  4. Write mix_v2_s1.json and mix_v2_s2.json
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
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


CONV_KEYWORDS = (
    "ئەسسالامۇئەلەيكۇم", "ئەسسالام", "تاماشىبىن", "ياخشىمۇ", "ئەھۋال",
    "قانداق", "ماقۇل", "ھەئە", "بىر دەپ", "دېسەك", "بولىدۇ", "رەھمەت",
    "غانتىم", "گەنتىم", "قانتىم", "كەنتىم", "ۋاتاتتىم", "ىۋاتىدۇ", "ۇۋاتىدۇ",
    "ئەپ", "لىنك", "تېلېفون", "ۋىدېئو", "ئىنتېرنېت", "ئېكران", "كود",
    "تور", "تېلېگرام", "ئىنكاس", "سىناپ", "ئەۋەتىپ", "ئويلىغىن",
    "؟", "!",
)


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _make_lhotse_cut(cut_id: str, wav_path: Path, duration: float, text: str, speaker: str = "spk") -> dict[str, Any]:
    num_samples = int(round(duration * 16000))
    return {
        "id": cut_id,
        "start": 0.0,
        "duration": round(duration, 4),
        "channel": 0,
        "supervisions": [
            {
                "id": cut_id,
                "recording_id": cut_id,
                "start": 0.0,
                "duration": round(duration, 4),
                "channel": 0,
                "text": text,
                "language": "ug",
                "speaker": speaker,
            }
        ],
        "recording": {
            "id": cut_id,
            "sources": [{"type": "file", "channels": [0], "source": str(wav_path)}],
            "sampling_rate": 16000,
            "num_samples": num_samples,
            "duration": round(duration, 4),
            "channel_ids": [0],
        },
        "type": "MonoCut",
    }


def _to_16k_mono_wav(src: Path, dst: Path) -> float | None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000:
        try:
            info = sf.info(str(dst))
            if info.samplerate == 16000 and info.channels == 1:
                return float(info.duration)
        except Exception:
            pass
    try:
        if src.suffix.lower() == ".wav":
            x, sr = sf.read(str(src), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr == 16000:
                sf.write(str(dst), np.clip(x, -0.99, 0.99), 16000, subtype="PCM_16")
                return len(x) / 16000.0
    except Exception:
        pass
    rc = subprocess.call(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if rc != 0 or not dst.exists():
        return None
    try:
        info = sf.info(str(dst))
        return float(info.duration)
    except Exception:
        return None


def _resample_speed(wav: np.ndarray, speed: float) -> np.ndarray:
    if abs(speed - 1.0) < 1e-3:
        return wav
    new_len = max(1600, int(round(len(wav) / speed)))
    xp = np.linspace(0.0, 1.0, num=len(wav), dtype=np.float64)
    xnew = np.linspace(0.0, 1.0, num=new_len, dtype=np.float64)
    return np.interp(xnew, xp, wav).astype(np.float32)


def _lpf_1st_order(wav: np.ndarray, fc: float, sr: int = 16000) -> np.ndarray:
    n = len(wav)
    if n == 0:
        return wav
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    h = 1.0 / (1.0 + 1j * (freqs / max(fc, 1.0)))
    return np.fft.irfft(np.fft.rfft(wav) * h, n=n).astype(np.float32)


def _hpf_1st_order(wav: np.ndarray, fc: float, sr: int = 16000) -> np.ndarray:
    n = len(wav)
    if n == 0:
        return wav
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    h = (1j * (freqs / max(fc, 1.0))) / (1.0 + 1j * (freqs / max(fc, 1.0)))
    return np.fft.irfft(np.fft.rfft(wav) * h, n=n).astype(np.float32)


def _bandpass_fft(wav: np.ndarray, lo_hz: float, hi_hz: float, sr: int = 16000) -> np.ndarray:
    n = len(wav)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec = np.fft.rfft(wav)
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    # Soft cosine roll-off
    w = mask.astype(np.float32)
    spec *= w
    return np.fft.irfft(spec, n=n).astype(np.float32)


def _make_rustle_noise(n: int, rng: random.Random) -> np.ndarray:
    """Synthesize close-mic fabric/pillow rustling bursts + occasional handling transient."""
    seed = rng.randrange(0, 2**31 - 1)
    nrng = np.random.default_rng(seed)
    white = nrng.standard_normal(n).astype(np.float32)
    # Brownian/pink-ish low-mid band (80..1800 Hz)
    rustle = _bandpass_fft(white, 80.0, rng.uniform(1200.0, 2200.0))
    # Amplitude-modulated burst envelope
    env = np.zeros(n, dtype=np.float32)
    n_bursts = rng.randint(2, 6)
    for _ in range(n_bursts):
        b_len = rng.randint(1600, min(n, 16000))
        start = rng.randrange(0, max(1, n - b_len))
        win = np.hanning(b_len).astype(np.float32)
        env[start:start + b_len] += win * rng.uniform(0.4, 1.0)
    out = rustle * (0.15 + env)
    # Optional short mic-handling thump (15..50ms)
    if rng.random() < 0.5 and n > 2000:
        t_len = rng.randint(240, 800)
        pos = rng.randrange(0, n - t_len)
        thump = _bandpass_fft(nrng.standard_normal(t_len).astype(np.float32), 40.0, 350.0)
        thump = thump * np.hanning(t_len).astype(np.float32)
        rms = float(np.sqrt(np.mean(out**2) + 1e-9))
        t_rms = float(np.sqrt(np.mean(thump**2) + 1e-9))
        out[pos:pos + t_len] += thump * (rms / t_rms) * rng.uniform(1.5, 3.5)
    return out.astype(np.float32)


def _make_hesitation_clip(dur_sec: float, rng: random.Random) -> np.ndarray:
    """Synthesize non-lexical breath inhalation, mic thump, or soft vocalic hesitation hum."""
    n = int(round(dur_sec * 16000))
    nrng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    kind = rng.choice(["breath", "hum", "thump"])
    win = np.hanning(n).astype(np.float32)
    if kind == "breath":
        x = _bandpass_fft(nrng.standard_normal(n).astype(np.float32), 300.0, 3500.0) * win
        return (x / (np.max(np.abs(x)) + 1e-8) * rng.uniform(0.015, 0.06)).astype(np.float32)
    if kind == "thump":
        x = _bandpass_fft(nrng.standard_normal(n).astype(np.float32), 40.0, 400.0) * win
        return (x / (np.max(np.abs(x)) + 1e-8) * rng.uniform(0.02, 0.09)).astype(np.float32)
    # Soft steady neutral hum [m:/e:] with low energy, no consonant transitions
    t = np.arange(n, dtype=np.float32) / 16000.0
    f0 = rng.uniform(105.0, 195.0)
    x = (
        0.6 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.10 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.05 * nrng.standard_normal(n).astype(np.float32)
    ) * win
    return (x / (np.max(np.abs(x)) + 1e-8) * rng.uniform(0.02, 0.07)).astype(np.float32)


def _apply_gain_db(wav: np.ndarray, db: float) -> np.ndarray:
    g = 10.0 ** (db / 20.0)
    out = wav * g
    pk = float(np.max(np.abs(out)))
    if pk > 0.98:
        out = np.tanh(out * (0.98 / pk))
    return out.astype(np.float32)


def drop_conflicting_duplicate_audio(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop clips whose byte-identical audio also appears under a different transcript.

    UyZh-FolkSpeech ships 953 ``S04`` word files that are copies of ``S01`` *sentence* recordings
    (``missing_file;used_alt_ref`` in its manifest). Training v2.0 on them taught it to skip clauses.
    In a conflicting group the single ``-S-`` (sentence) label is the true one; if there is not exactly
    one sentence label, no label can be trusted and the whole group is dropped.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[hashlib.sha256(Path(r["src"]).read_bytes()).hexdigest()].append(r)
    drop: set[int] = set()
    for grp in groups.values():
        if len({r["text"] for r in grp}) < 2:
            continue
        sents = [r for r in grp if "-S-" in r["item_id"]]
        keep = id(sents[0]) if len(sents) == 1 else None
        drop.update(id(r) for r in grp if id(r) != keep)
    return [r for r in records if id(r) not in drop], len(drop)


def stage1_folkspeech(raw_dir: Path, audio_dir: Path, manifest_dir: Path) -> tuple[Path, Path, Path]:
    """Download mustafakali/UyZh-FolkSpeech (CC-BY-4.0) and build ID-disjoint train/test manifests."""
    folk_test = manifest_dir / "folk_test_400.jsonl.gz"
    folk_train = manifest_dir / "folk_train.jsonl.gz"
    folk_sent_punct = manifest_dir / "folk_sentences_punct.jsonl.gz"
    if folk_test.exists() and folk_train.exists() and folk_sent_punct.exists():
        print("[build_v2 1/4] UyZh-FolkSpeech manifests already exist; skipping.", flush=True)
        return folk_train, folk_sent_punct, folk_test

    print("[build_v2 1/4] Downloading & preparing mustafakali/UyZh-FolkSpeech (CC-BY-4.0)...", flush=True)
    from huggingface_hub import hf_hub_download

    folk_root = raw_dir / "UyZh-FolkSpeech"
    folk_wavs = audio_dir / "folkspeech_16k"
    folk_wavs.mkdir(parents=True, exist_ok=True)

    if not folk_root.exists():
        zpath = Path(
            hf_hub_download(
                repo_id="mustafakali/UyZh-FolkSpeech",
                repo_type="dataset",
                filename="UyZh-FolkSpeech.zip",
                local_dir=str(raw_dir),
            )
        )
        folk_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(folk_root)
        zpath.unlink(missing_ok=True)

    # Index all audio files by (speaker_dir, stem) and stem
    wav_by_spk_id: dict[tuple[str, str], Path] = {}
    wav_by_name: dict[str, Path] = {}
    for p in folk_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
            wav_by_name[p.name] = p
            wav_by_name[p.stem] = p
            wav_by_spk_id[(p.parent.name.upper(), p.stem.upper())] = p

    # Find metadata CSV/TSV/JSONL
    meta_files = [
        p for p in folk_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".json", ".jsonl")
    ]
    print(f"  Found {len(wav_by_name)//2} audio files and {len(meta_files)} metadata files", flush=True)

    entries: list[dict[str, Any]] = []
    for mf in sorted(meta_files):
        if mf.suffix.lower() in (".csv", ".tsv"):
            delim = "\t" if mf.suffix.lower() == ".tsv" else ","
            with mf.open("r", encoding="utf-8-sig", errors="replace") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                if not reader.fieldnames:
                    continue
                cols = [c.lower() for c in reader.fieldnames]
                if not any(k in cols for k in ("uy", "uyghur", "text", "uey", "sentence", "transcript", "ug")):
                    continue
                for row in reader:
                    low = {k.lower(): (v or "").strip() for k, v in row.items() if k}
                    text_raw = (
                        low.get("uy")
                        or low.get("uyghur")
                        or low.get("uey")
                        or low.get("ug")
                        or low.get("text")
                        or low.get("sentence")
                        or low.get("transcript")
                        or ""
                    )
                    item_id = low.get("id") or low.get("utt_id") or low.get("item_id") or ""
                    audio_ref = low.get("out_path") or low.get("audio") or low.get("path") or low.get("file") or low.get("filename") or ""
                    spk = low.get("speaker") or low.get("speaker_id") or ""
                    if not text_raw:
                        continue
                    entries.append({"id": item_id, "text": text_raw, "audio": audio_ref, "speaker": spk})
        elif mf.suffix.lower() in (".json", ".jsonl"):
            txt = mf.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            objs = []
            if mf.suffix.lower() == ".jsonl":
                objs = [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
            else:
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    objs = parsed
                elif isinstance(parsed, dict):
                    objs = list(parsed.values()) if all(isinstance(v, dict) for v in parsed.values()) else []
            for obj in objs:
                if not isinstance(obj, dict):
                    continue
                low = {str(k).lower(): str(v).strip() for k, v in obj.items() if v is not None}
                text_raw = low.get("uyghur") or low.get("uey") or low.get("ug") or low.get("text") or low.get("sentence") or ""
                if not text_raw:
                    continue
                entries.append({
                    "id": low.get("id") or low.get("item_id") or "",
                    "text": text_raw,
                    "audio": low.get("audio") or low.get("path") or low.get("file") or "",
                    "speaker": low.get("speaker") or low.get("speaker_id") or "",
                })

    # Map entries to actual audio files (handle both 1:1 rows and 1-entry-to-4-speakers S01..S04)
    # Build lookup by UYZH-S-xxxx / UYZH-W-xxxx prefix in filenames
    wavs_by_item_id: dict[str, list[Path]] = defaultdict(list)
    id_re = re.compile(r"(UYZH-[SW]-\d+)", re.IGNORECASE)
    for p in folk_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
            m = id_re.search(p.name)
            if m:
                wavs_by_item_id[m.group(1).upper()].append(p)

    # Deduplicate by (audio_path)
    records: list[dict[str, Any]] = []
    seen_audio: set[str] = set()
    for e in entries:
        text_norm = normalize_uey(e["text"], repair_initial_hamza=True, normalize_quotes=True)
        if not text_norm or not validate_uey_transcript(text_norm, allow_digits=True, allow_latin=False)[0]:
            continue
        matched_paths: list[Path] = []
        if e["speaker"] and e["id"]:
            spk_key = (e["speaker"].upper(), e["id"].upper())
            if spk_key in wav_by_spk_id:
                matched_paths = [wav_by_spk_id[spk_key]]
        if not matched_paths and e["audio"]:
            base = Path(e["audio"].replace("\\", "/")).name
            if base in wav_by_name:
                matched_paths = [wav_by_name[base]]
            elif Path(base).stem in wav_by_name:
                matched_paths = [wav_by_name[Path(base).stem]]
        if not matched_paths and e["id"]:
            key = e["id"].upper()
            if key in wavs_by_item_id:
                matched_paths = sorted(wavs_by_item_id[key])
            else:
                m = id_re.search(key)
                if m and m.group(1).upper() in wavs_by_item_id:
                    matched_paths = sorted(wavs_by_item_id[m.group(1).upper()])
        for wp in matched_paths:
            wkey = str(wp.resolve())
            if wkey in seen_audio:
                continue
            seen_audio.add(wkey)
            m_id = id_re.search(wp.name)
            item_id = m_id.group(1).upper() if m_id else (e["id"] or wp.stem)
            m_spk = re.search(r"(S0\d)", str(wp), re.IGNORECASE)
            spk = m_spk.group(1).upper() if m_spk else (e["speaker"] or "S00")
            is_sent = "-S-" in item_id or len(text_norm.split()) >= 3
            records.append({"item_id": item_id, "speaker": spk, "text": text_norm, "src": wp, "is_sent": is_sent})

    print(f"  Matched {len(records)} clean UEY FolkSpeech clips", flush=True)
    # Strict ID-disjoint split: hold out 100 sentence item_ids for folk_test_400
    sent_ids = sorted({r["item_id"] for r in records if r["is_sent"]})
    rng = random.Random(202602)
    rng.shuffle(sent_ids)
    test_ids = set(sent_ids[:100])

    # After the ID split, so the held-out item IDs stay the same as in v2.0
    records, n_conflict = drop_conflicting_duplicate_audio(records)
    print(f"  Dropped {n_conflict} clips whose audio duplicates another clip with a different transcript", flush=True)

    test_cuts: list[dict[str, Any]] = []
    train_sent_cuts: list[dict[str, Any]] = []
    short_words_by_spk: dict[str, list[tuple[Path, float, str, str]]] = defaultdict(list)

    for r in records:
        dst = folk_wavs / f"{r['item_id']}_{r['speaker']}.wav"
        dur = _to_16k_mono_wav(r["src"], dst)
        if dur is None or dur < 0.25 or dur > 28.0:
            continue
        cid = f"folk-{r['item_id']}-{r['speaker']}"
        if r["item_id"] in test_ids:
            if dur >= 0.8:
                test_cuts.append(_make_lhotse_cut(cid, dst, dur, r["text"], speaker=f"folk_{r['speaker']}"))
        elif r["is_sent"] and dur >= 1.0:
            train_sent_cuts.append(_make_lhotse_cut(cid, dst, dur, r["text"], speaker=f"folk_{r['speaker']}"))
        else:
            short_words_by_spk[r["speaker"]].append((dst, dur, r["text"], cid))

    # Stitch 2-3 same-speaker short words so duration >= 1.2s (avoiding train.py <1.0s filter)
    stitched_cuts: list[dict[str, Any]] = []
    stitch_dir = folk_wavs / "stitched"
    stitch_dir.mkdir(parents=True, exist_ok=True)
    s_idx = 0
    for spk, items in sorted(short_words_by_spk.items()):
        rng.shuffle(items)
        i = 0
        while i < len(items):
            grp_sz = rng.choice([2, 3])
            grp = items[i:i + grp_sz]
            i += grp_sz
            if not grp:
                continue
            wav_parts = []
            texts = []
            for wp, _d, txt, _cid in grp:
                x, _ = sf.read(str(wp), dtype="float32")
                if x.ndim > 1:
                    x = x[:, 0]
                wav_parts.append(x)
                texts.append(txt.strip("،.؟! "))
                gap = np.zeros(int(rng.uniform(0.15, 0.35) * 16000), dtype=np.float32)
                wav_parts.append(gap)
            cat = np.concatenate(wav_parts[:-1])
            dur = len(cat) / 16000.0
            if dur < 1.05 or dur > 20.0:
                continue
            out_w = stitch_dir / f"stitch_{spk}_{s_idx:05d}.wav"
            sf.write(str(out_w), np.clip(cat, -0.99, 0.99), 16000, subtype="PCM_16")
            joined_txt = "، ".join(texts) + "."
            stitched_cuts.append(_make_lhotse_cut(f"folk-stitch-{spk}-{s_idx:05d}", out_w, dur, joined_txt, speaker=f"folk_{spk}"))
            s_idx += 1

    train_all = train_sent_cuts + stitched_cuts
    _write_jsonl_gz(folk_test, test_cuts)
    _write_jsonl_gz(folk_sent_punct, train_sent_cuts)
    _write_jsonl_gz(folk_train, train_all)
    print(
        f"[build_v2 1/4] FolkSpeech ready: test={len(test_cuts)} cuts, "
        f"train_sent={len(train_sent_cuts)} cuts, stitched_words={len(stitched_cuts)} cuts",
        flush=True,
    )
    return folk_train, folk_sent_punct, folk_test


def stage2_cv28_other_and_conv(
    drive_raw_tar: Path,
    raw_dir: Path,
    audio_dir: Path,
    manifest_dir: Path,
    v11_model: Path,
    libtinyasr: Path,
    vad_onnx: Path,
) -> Path:
    """Mine speaker-disjoint CV28 other.tsv (dual-teacher verified) + conversational/loanword overflow."""
    out_manifest = manifest_dir / "cv28_other_and_conv.jsonl.gz"
    if out_manifest.exists():
        print("[build_v2 2/4] cv28_other_and_conv.jsonl.gz already exists; skipping.", flush=True)
        return out_manifest

    print("[build_v2 2/4] Collecting dev/test speaker exclusion set & scanning CV 28.0 tarball...", flush=True)
    blocked_speakers: set[str] = set()
    existing_train_ids: set[str] = set()
    for name in ("cv28_dev.jsonl.gz", "cv28_test.jsonl.gz"):
        for r in _read_jsonl_gz(manifest_dir / name):
            spk = r.get("supervisions", [{}])[0].get("speaker", "")
            if spk:
                blocked_speakers.add(spk)
    for r in _read_jsonl_gz(manifest_dir / "cv28_train.jsonl.gz"):
        existing_train_ids.add(r["id"])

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

    # Parse other.tsv (speaker-disjoint, valid UEY)
    other_rows: list[dict[str, str]] = []
    if other_tsv.exists():
        with other_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                cid = (row.get("client_id") or "").strip()
                if not cid or cid in blocked_speakers:
                    continue
                sent = normalize_uey((row.get("sentence") or "").strip(), repair_initial_hamza=True, normalize_quotes=True)
                if not sent or not validate_uey_transcript(sent, allow_digits=True, allow_latin=False)[0]:
                    continue
                path_name = (row.get("path") or "").strip()
                if path_name:
                    other_rows.append({"path": path_name, "client_id": cid, "sentence": sent, "src": "other"})

    # Parse validated.tsv overflow for conversational / loanword clips (capped <=150 extra/spk)
    conv_rows: list[dict[str, str]] = []
    extra_per_spk: dict[str, int] = defaultdict(int)
    if val_tsv.exists():
        with val_tsv.open("r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                cid = (row.get("client_id") or "").strip()
                if not cid or cid in blocked_speakers or extra_per_spk[cid] >= 150:
                    continue
                path_name = (row.get("path") or "").strip()
                stem = Path(path_name).stem
                if f"cv28-train-{stem}" in existing_train_ids:
                    continue
                sent = normalize_uey((row.get("sentence") or "").strip(), repair_initial_hamza=True, normalize_quotes=True)
                if not sent or not validate_uey_transcript(sent, allow_digits=True, allow_latin=False)[0]:
                    continue
                if any(kw in sent for kw in CONV_KEYWORDS):
                    conv_rows.append({"path": path_name, "client_id": cid, "sentence": sent, "src": "conv_overflow"})
                    extra_per_spk[cid] += 1

    print(f"  Candidates: other.tsv={len(other_rows)}, conv_overflow={len(conv_rows)}", flush=True)
    # Cap other_rows to 24,000 and conv_rows to 12,000 for Colab SSD/runtime hygiene
    rng = random.Random(202603)
    if len(other_rows) > 24000:
        rng.shuffle(other_rows)
        other_rows = other_rows[:24000]
    if len(conv_rows) > 12000:
        rng.shuffle(conv_rows)
        conv_rows = conv_rows[:12000]

    wanted = {r["path"]: r for r in (other_rows + conv_rows)}
    mp3_dir = raw_dir / "cv28_extra_mp3"
    wav_dir = audio_dir / "cv28_extra_16k"
    mp3_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    missing = {k for k in wanted if not (wav_dir / (Path(k).stem + ".wav")).exists()}
    if missing:
        print(f"  Streaming {len(missing)} clips from Drive tarball & converting to 16k WAV...", flush=True)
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

    # Build verified conv_overflow cuts directly (already human-validated in validated.tsv)
    verified_cuts: list[dict[str, Any]] = []
    other_ready: list[tuple[dict[str, str], Path, float]] = []
    for r in conv_rows:
        wp = wav_dir / (Path(r["path"]).stem + ".wav")
        if not wp.exists():
            continue
        dur = float(sf.info(str(wp)).duration)
        if 1.0 <= dur <= 28.0:
            verified_cuts.append(_make_lhotse_cut(f"cv28-conv-{Path(r['path']).stem}", wp, dur, r["sentence"], speaker=r["client_id"]))

    for r in other_rows:
        wp = wav_dir / (Path(r["path"]).stem + ".wav")
        if not wp.exists():
            continue
        dur = float(sf.info(str(wp)).duration)
        if 1.0 <= dur <= 28.0:
            other_ready.append((r, wp, dur))

    print(f"  conv_overflow ready: {len(verified_cuts)} cuts; other.tsv ready for dual-teacher: {len(other_ready)} clips", flush=True)

    # Dual-teacher verification on other.tsv
    if other_ready:
        # Teacher 1: UyCode/whisper-large-v3-turbo-uyghur (CT2 FP16 via faster-whisper)
        print("  [Teacher 1] Running UyCode/whisper-large-v3-turbo-uyghur (faster-whisper CT2 FP16)...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper", "huggingface_hub"], check=True)
        from huggingface_hub import snapshot_download
        from faster_whisper import WhisperModel

        ct2_dir = raw_dir / "uycode_whisper_ct2"
        if not (ct2_dir / "ct2/fp16/model.bin").exists():
            snapshot_download(
                repo_id="UyCode/whisper-large-v3-turbo-uyghur",
                allow_patterns=["ct2/fp16/**"],
                local_dir=str(ct2_dir),
            )
        wmodel = WhisperModel(str(ct2_dir / "ct2/fp16"), device="cuda", compute_type="float16")
        whisper_hyps: list[tuple[str, float, float, float]] = []
        t0 = time.time()
        for idx, (_r, wp, _dur) in enumerate(other_ready):
            try:
                segs, _info = wmodel.transcribe(
                    str(wp),
                    language="uz",
                    beam_size=3,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                segs = list(segs)
                txt = normalize_uey(" ".join(s.text for s in segs).strip(), repair_initial_hamza=True, normalize_quotes=True)
                avg_lp = float(np.mean([s.avg_logprob for s in segs])) if segs else -2.0
                no_sp = float(np.max([s.no_speech_prob for s in segs])) if segs else 1.0
                comp = float(np.max([s.compression_ratio for s in segs])) if segs else 9.0
                whisper_hyps.append((txt, avg_lp, no_sp, comp))
            except Exception:
                whisper_hyps.append(("", -5.0, 1.0, 9.0))
            if (idx + 1) % 2000 == 0:
                print(f"    Whisper transcribed {idx+1}/{len(other_ready)} ({time.time()-t0:.0f}s)...", flush=True)
        del wmodel
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        shutil.rmtree(ct2_dir, ignore_errors=True)

        # Teacher 2: tinyasr-uyghur v1.1 (libtinyasr.so full_context_beam4) ONLY on borderline Whisper cases!
        # Fast path: if CER(whisper, prompt_ref) <= 0.06, already accepted! Only run v1.1 FFI when CER > 0.06.
        from tinyasr_ffi import TinyAsrFFI

        need_v11_idx: list[int] = []
        accepted_other = 0
        paraphrased_other = 0
        for idx, ((r, wp, dur), (w_txt, _lp, _nsp, _cr)) in enumerate(zip(other_ready, whisper_hyps)):
            cer_w_ref = compute_cer_wer([r["sentence"]], [w_txt], strip_punct=True)["cer"] if w_txt else 1.0
            if cer_w_ref <= 0.06:
                verified_cuts.append(_make_lhotse_cut(f"cv28-oth-{Path(r['path']).stem}", wp, dur, r["sentence"], speaker=r["client_id"]))
                accepted_other += 1
            elif cer_w_ref <= 0.30:
                need_v11_idx.append(idx)

        print(f"  Whisper direct accept={accepted_other}; sending {len(need_v11_idx)} borderline clips to v1.1 FFI co-teacher...", flush=True)
        if need_v11_idx and v11_model.exists() and libtinyasr.exists():
            with TinyAsrFFI(libtinyasr, v11_model, vad_onnx, threads=2) as ffi:
                for idx in need_v11_idx:
                    r, wp, dur = other_ready[idx]
                    w_txt, avg_lp, no_sp, comp = whisper_hyps[idx]
                    out = ffi.transcribe_full_context(str(wp), lang="ug", beam=4)
                    v_txt = normalize_uey(out["text"], repair_initial_hamza=True, normalize_quotes=True)
                    cer_v_ref = compute_cer_wer([r["sentence"]], [v_txt], strip_punct=True)["cer"] if v_txt else 1.0
                    if cer_v_ref <= 0.06:
                        verified_cuts.append(_make_lhotse_cut(f"cv28-oth-{Path(r['path']).stem}", wp, dur, r["sentence"], speaker=r["client_id"]))
                        accepted_other += 1
                    else:
                        cer_w_v = compute_cer_wer([w_txt], [v_txt], strip_punct=True)["cer"] if (w_txt and v_txt) else 1.0
                        if (
                            cer_w_v <= 0.04
                            and avg_lp >= -0.35
                            and no_sp < 0.40
                            and comp <= 2.0
                            and validate_uey_transcript(w_txt, allow_digits=True, allow_latin=False)[0]
                        ):
                            verified_cuts.append(_make_lhotse_cut(f"cv28-othp-{Path(r['path']).stem}", wp, dur, w_txt, speaker=r["client_id"]))
                            paraphrased_other += 1
        print(f"  Dual-teacher total accepted from other.tsv: {accepted_other} gold-prompt + {paraphrased_other} paraphrased", flush=True)

    _write_jsonl_gz(out_manifest, verified_cuts)
    print(f"[build_v2 2/4] Wrote {len(verified_cuts)} cuts -> {out_manifest}", flush=True)
    return out_manifest


def stage3_bedside_aug_and_test(
    raw_dir: Path,
    audio_dir: Path,
    manifest_dir: Path,
    folk_train: Path,
    cv28_other_conv: Path,
    target_hours: float = 120.0,
) -> tuple[Path, Path, Path, Path]:
    """Synthesize 120h 4-profile bedside/speed/low-SNR/hesitation aug + deterministic cv28_bedside_test_300."""
    aug_all = manifest_dir / "v2_bedside_aug.jsonl.gz"
    aug_punct = manifest_dir / "v2_bedside_punct_only.jsonl.gz"
    bedside_test = manifest_dir / "cv28_bedside_test_300.jsonl.gz"
    noise_v2_dir = Path("/content/noise_wavs_v2")
    noise_v2_dir.mkdir(parents=True, exist_ok=True)

    # Load SLR28 RIRs & noises (already extracted by v1.1, or download if absent)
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

    rng_pool = random.Random(202604)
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

    # Build /content/noise_wavs_v2 (attenuated SLR28 + synthetic rustle for --pad-end)
    if not any(noise_v2_dir.glob("*.wav")):
        for idx, nz in enumerate(noise_pool[:20]):
            seg = nz[:48000]
            db = rng_pool.uniform(-25.0, -8.0)
            sf.write(str(noise_v2_dir / f"slr28_att_{idx:02d}.wav"), _apply_gain_db(seg, db), 16000, subtype="PCM_16")
        for idx in range(10):
            r = _make_rustle_noise(32000, rng_pool)
            sf.write(str(noise_v2_dir / f"rustle_{idx:02d}.wav"), _apply_gain_db(r, rng_pool.uniform(-24.0, -10.0)), 16000, subtype="PCM_16")

    def mix_noise_snr(sig: np.ndarray, nz: np.ndarray, snr_db: float) -> np.ndarray:
        if len(nz) < len(sig):
            nz = np.tile(nz, (len(sig) // len(nz)) + 1)
        off = rng_pool.randrange(0, max(1, len(nz) - len(sig)))
        seg = nz[off:off + len(sig)]
        s_rms = float(np.sqrt(np.mean(sig**2) + 1e-9))
        n_rms = float(np.sqrt(np.mean(seg**2) + 1e-9))
        scale = s_rms / (n_rms * (10.0 ** (snr_db / 20.0)) + 1e-9)
        return (sig + seg * scale).astype(np.float32)

    # 3A. Deterministic cv28_bedside_test_300 (seed=42)
    if not bedside_test.exists():
        print("[build_v2 3/4] Building deterministic cv28_bedside_test_300 (seed=42)...", flush=True)
        b_dir = audio_dir / "cv28_bedside_test_300"
        b_dir.mkdir(parents=True, exist_ok=True)
        rng_b = random.Random(42)
        cv_test_lines = _read_jsonl_gz(manifest_dir / "cv28_test.jsonl.gz")
        step = max(1, len(cv_test_lines) // 300)
        sub300 = cv_test_lines[::step][:300]
        b_rows: list[dict[str, Any]] = []
        for idx, cut in enumerate(sub300):
            src_p = cut["recording"]["sources"][0]["source"]
            if not os.path.exists(src_p):
                continue
            wav, sr = sf.read(src_p, dtype="float32")
            if sr != 16000 or wav.ndim != 1:
                continue
            wav = _lpf_1st_order(wav, rng_b.uniform(2400.0, 3200.0))
            rustle = _make_rustle_noise(len(wav), rng_b)
            wav = mix_noise_snr(wav, rustle, rng_b.uniform(6.0, 12.0))
            wav = _apply_gain_db(wav, rng_b.uniform(-28.0, -22.0))
            out_w = b_dir / f"bedside_test_{idx:04d}.wav"
            sf.write(str(out_w), wav, 16000, subtype="PCM_16")
            txt = cut["supervisions"][0]["text"]
            spk = cut["supervisions"][0].get("speaker", "spk")
            b_rows.append(_make_lhotse_cut(f"{cut['id']}_bedside", out_w, len(wav) / 16000.0, txt, speaker=spk))
        _write_jsonl_gz(bedside_test, b_rows)
        print(f"  Wrote {len(b_rows)} cuts -> {bedside_test}", flush=True)

    # 3B. Offline 120h 4-profile acoustic aug
    if aug_all.exists() and aug_punct.exists():
        print("[build_v2 3/4] v2_bedside_aug manifests already exist; skipping.", flush=True)
        return aug_all, aug_punct, bedside_test, noise_v2_dir

    print(f"[build_v2 3/4] Synthesizing {target_hours:.0f}h 4-profile bedside/speed/lowSNR/hesitation aug...", flush=True)
    aug_wav_dir = Path("/content/v2_aug_wavs")
    aug_wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202605)

    cv_cuts = _read_jsonl_gz(manifest_dir / "cv28_train.jsonl.gz")
    conv_cuts = _read_jsonl_gz(folk_train) + _read_jsonl_gz(cv28_other_conv)
    rng.shuffle(cv_cuts)
    rng.shuffle(conv_cuts)

    # Build source pool: 75% cv28_train + 25% conv_cuts
    target_sec = target_hours * 3600.0
    acc_sec = 0.0
    all_rows: list[dict[str, Any]] = []
    punct_rows: list[dict[str, Any]] = []
    cv_i = 0
    conv_i = 0
    out_idx = 0

    while acc_sec < target_sec and (cv_i < len(cv_cuts) or conv_i < len(conv_cuts)):
        use_conv = (rng.random() < 0.25 and conv_i < len(conv_cuts)) or (cv_i >= len(cv_cuts))
        if use_conv:
            cut = conv_cuts[conv_i]
            conv_i += 1
        else:
            cut = cv_cuts[cv_i]
            cv_i += 1

        src_p = cut["recording"]["sources"][0]["source"]
        if not os.path.exists(src_p):
            continue
        wav, sr = sf.read(src_p, dtype="float32")
        if sr != 16000 or wav.ndim != 1 or len(wav) < 16000:
            continue
        txt = cut["supervisions"][0]["text"]
        spk = cut["supervisions"][0].get("speaker", "spk")
        has_punct = any(p in txt for p in (".", "،", "؟", "!"))

        r_prof = rng.random()
        if r_prof < 0.35:
            # Profile 1: Quiet / Whispery Bedside Close-Mic
            if rng.random() < 0.5:
                wav = _lpf_1st_order(wav, rng.uniform(2400.0, 3800.0))
            else:
                wav = _hpf_1st_order(wav, rng.uniform(180.0, 420.0))
            rustle = _make_rustle_noise(len(wav), rng)
            wav = mix_noise_snr(wav, rustle, rng.uniform(3.0, 15.0))
            if noise_pool and rng.random() < 0.5:
                wav = mix_noise_snr(wav, rng.choice(noise_pool), rng.uniform(6.0, 18.0))
            wav = _apply_gain_db(wav, rng.uniform(-28.0, -10.0))
            tag = "p1bed"
        elif r_prof < 0.60:
            # Profile 2: Speed Perturbation + 35% Turn Stitching
            spd = rng.choice([0.88, 0.90, 0.94, 1.06, 1.10, 1.14])
            wav = _resample_speed(wav, spd)
            if rng.random() < 0.35 and cv_i < len(cv_cuts) and len(wav) / 16000.0 < 9.0:
                c2 = cv_cuts[cv_i]
                cv_i += 1
                p2 = c2["recording"]["sources"][0]["source"]
                if os.path.exists(p2):
                    w2, sr2 = sf.read(p2, dtype="float32")
                    if sr2 == 16000 and w2.ndim == 1 and (len(wav) + len(w2)) / 16000.0 <= 18.0:
                        w2 = _resample_speed(w2, rng.choice([0.92, 1.0, 1.08]))
                        gap = np.zeros(int(rng.uniform(0.18, 0.55) * 16000), dtype=np.float32)
                        wav = np.concatenate([wav, gap, w2])
                        txt = f"{txt} {c2['supervisions'][0]['text']}"
            wav = _apply_gain_db(wav, rng.uniform(-18.0, 3.0))
            tag = "p2spd"
        elif r_prof < 0.85:
            # Profile 3: Hard Low-SNR (0..12 dB) + Reverb + 50% Mobile Band-Pass
            if rir_pool:
                h = rng.choice(rir_pool)
                nfft = 1 << (len(wav) + len(h) - 1).bit_length()
                rev = np.fft.irfft(np.fft.rfft(wav, nfft) * np.fft.rfft(h, nfft), nfft)[:len(wav)].astype(np.float32)
                rev *= float(np.sqrt(np.mean(wav**2) + 1e-9)) / float(np.sqrt(np.mean(rev**2) + 1e-9))
                wav = rev
            if noise_pool:
                wav = mix_noise_snr(wav, rng.choice(noise_pool), rng.uniform(0.0, 12.0))
            if rng.random() < 0.5:
                wav = _bandpass_fft(wav, 80.0, rng.uniform(3600.0, 5500.0))
            wav = _apply_gain_db(wav, rng.uniform(-20.0, 3.0))
            tag = "p3snr"
        else:
            # Profile 4: Non-Lexical Hesitation / Breath / Thump <blk> Immunity
            hes = _make_hesitation_clip(rng.uniform(0.25, 0.70), rng)
            if rng.random() < 0.65:
                wav = np.concatenate([hes, wav])
            else:
                wav = np.concatenate([wav, hes])
            wav = _apply_gain_db(wav, rng.uniform(-24.0, 2.0))
            tag = "p4hes"

        dur = len(wav) / 16000.0
        if dur < 1.0 or dur > 28.0:
            continue
        out_w = aug_wav_dir / f"v2_{tag}_{out_idx:06d}.wav"
        sf.write(str(out_w), np.clip(wav, -0.99, 0.99), 16000, subtype="PCM_16")
        new_cut = _make_lhotse_cut(f"v2aug-{tag}-{out_idx:06d}", out_w, dur, txt, speaker=spk)
        all_rows.append(new_cut)
        if has_punct:
            punct_rows.append(new_cut)
        acc_sec += dur
        out_idx += 1
        if out_idx % 5000 == 0:
            print(f"  Synthesized {out_idx} clips ({acc_sec/3600:.2f}h / {target_hours:.0f}h)...", flush=True)

    _write_jsonl_gz(aug_all, all_rows)
    _write_jsonl_gz(aug_punct, punct_rows)
    print(f"[build_v2 3/4] Done: {len(all_rows)} cuts ({acc_sec/3600:.2f}h), punct_only={len(punct_rows)}", flush=True)
    return aug_all, aug_punct, bedside_test, noise_v2_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/content/raw"))
    ap.add_argument("--audio-dir", type=Path, default=Path("/content/audio_16k"))
    ap.add_argument("--manifest-dir", type=Path, default=Path("/content/manifests"))
    ap.add_argument("--v11-model", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur/export/v1.1/ug_v1.1.tzf.gz"))
    ap.add_argument("--libtinyasr", type=Path, default=Path("/content/dkaraush-tinyasr/target/release/libtinyasr.so"))
    ap.add_argument("--vad-onnx", type=Path, default=Path("/content/dkaraush-tinyasr/models/silero_vad.onnx.gz"))
    ap.add_argument("--aug-hours", type=float, default=120.0)
    args = ap.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    folk_train, folk_sent_punct, _folk_test = stage1_folkspeech(args.raw_dir, args.audio_dir, args.manifest_dir)

    cv28_tar = args.drive_root / "raw/1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz"
    cv28_other_conv = stage2_cv28_other_and_conv(
        cv28_tar, args.raw_dir, args.audio_dir, args.manifest_dir, args.v11_model, args.libtinyasr, args.vad_onnx
    )

    # Combine folk_train + cv28_other_and_conv into folk_and_conv_train.jsonl.gz
    folk_and_conv = args.manifest_dir / "folk_and_conv_train.jsonl.gz"
    combined = _read_jsonl_gz(folk_train) + _read_jsonl_gz(cv28_other_conv)
    _write_jsonl_gz(folk_and_conv, combined)

    aug_all, aug_punct, _bedside_test, _noise_v2 = stage3_bedside_aug_and_test(
        args.raw_dir, args.audio_dir, args.manifest_dir, folk_train, cv28_other_conv, target_hours=args.aug_hours
    )

    # Stage 4: Write mix_v2_s1.json and mix_v2_s2.json
    mix_s1 = args.manifest_dir / "mix_v2_s1.json"
    mix_s1.write_text(
        json.dumps(
            {
                str(args.manifest_dir / "cv28_train.jsonl.gz"): 0.38,
                str(args.manifest_dir / "thuyg20_train.jsonl.gz"): 0.02,
                str(folk_and_conv): 0.25,
                str(aug_all): 0.35,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    mix_s2 = args.manifest_dir / "mix_v2_s2.json"
    mix_s2.write_text(
        json.dumps(
            {
                str(args.manifest_dir / "cv28_train.jsonl.gz"): 0.55,
                str(folk_sent_punct): 0.15,
                str(aug_punct): 0.30,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[build_v2 4/4] Wrote {mix_s1} and {mix_s2}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
