#!/usr/bin/env python3
"""Prepare speaker-disjoint Common Voice 28.0 (ug), THUYG-20, and Lhotse CutSet manifests."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from uyghur_script.normalize import normalize_uey, validate_uey_transcript
except ImportError:
    # Fallback matching Uyghur UEY guardrails until src/uyghur_script is installed/created.
    _CYRILLIC_RE = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
    _CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")
    _ARABIC_ALL_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
    _UEY_LETTERS = set("ئاەبپتجچخدرزژسشغفقكگڭلمنھوۇۆۈۋېىي")
    _UEY_ARABIC_PUNCT = set("،؛؟")
    _UEY_ALLOWED_ARABIC = _UEY_LETTERS | _UEY_ARABIC_PUNCT
    _ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
    _PRES_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
    _WS_RE = re.compile(r"\s+")

    def normalize_uey(text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        # Decompose Arabic Presentation Forms to canonical codepoints
        if _PRES_FORMS_RE.search(s):
            out = []
            for ch in s:
                if "\uFB50" <= ch <= "\uFDFF" or "\uFE70" <= ch <= "\uFEFF":
                    out.append(unicodedata.normalize("NFKC", ch))
                else:
                    out.append(ch)
            s = "".join(out)
        s = _ARABIC_DIACRITICS_RE.sub("", s)
        # Canonical Uyghur letter mappings
        s = s.replace("\u0643", "\u0643")  # Kaf
        s = s.replace("\u06A9", "\u0643")  # Keheh -> Uyghur Kaf
        s = s.replace("\u064A", "\u064A")  # Yeh
        s = s.replace("\u06CC", "\u0649")  # Farsi Yeh -> Uyghur Alef Maksura (ى)
        s = s.replace("\u0647", "\u06BE")  # Arabic Heh -> Uyghur Heh Doachashmee (ھ)
        s = s.replace("\u0629", "\u06D5")  # Teh Marbuta -> Uyghur Ae (ە)
        s = s.replace("\u200C", "").replace("\u200D", "").replace("\uFEFF", "")
        s = unicodedata.normalize("NFC", s)
        s = _WS_RE.sub(" ", s).strip()
        return s

    def validate_uey_transcript(text: str) -> tuple[bool, str]:
        if not text or not text.strip():
            return False, "empty"
        if _CYRILLIC_RE.search(text):
            return False, "cyrillic"
        if _CJK_RE.search(text):
            return False, "cjk"
        for ch in _ARABIC_ALL_RE.findall(text):
            if ch not in _UEY_ALLOWED_ARABIC:
                return False, "non_uyghur_arabic"
        if not any(ch in _UEY_LETTERS for ch in text):
            return False, "no_uyghur_letters"
        return True, "ok"


THUYG20_UEY_BASE_URL = "https://raw.githubusercontent.com/gheyret/thuyg20_scripts/master/"
THUYG20_UEY_FILES = {
    "train": ("train_data _uey.csv", "train_data%20_uey.csv"),
    "dev": ("valid_data _uey.csv", "valid_data%20_uey.csv"),
    "test": ("test_data_uey.csv", "test_data_uey.csv"),
}


def _classify_reason(reason: str) -> str:
    r = (reason or "invalid").lower()
    if "cyrl" in r or "cyrillic" in r:
        return "cyrillic"
    if "cjk" in r or "han" in r or "chinese" in r:
        return "cjk"
    if "arab" in r or "diacrit" in r or "char" in r or "script" in r:
        return "non_uyghur_arabic"
    return r


def _transcode_one(args: tuple[str, str]) -> tuple[str, str, str | None]:
    """Transcode a single audio file to 16 kHz mono 16-bit PCM WAV."""
    src_str, dst_str = args
    src, dst = Path(src_str), Path(dst_str)
    if dst.exists() and dst.stat().st_size > 44:
        try:
            info = sf.info(str(dst))
            if info.samplerate == 16000 and info.channels == 1:
                return src_str, dst_str, None
        except Exception:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        return src_str, dst_str, res.stderr.strip() or f"ffmpeg exit {res.returncode}"
    tmp.replace(dst)
    return src_str, dst_str, None


def _read_cv_tsv(tsv_path: Path) -> list[dict[str, str]]:
    if not tsv_path.exists():
        return []
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _resolve_clip_path(cv_ug_dir: Path, rel_path: str) -> Path:
    clips_dir = cv_ug_dir / "clips"
    p = clips_dir / rel_path
    if p.exists():
        return p
    p2 = cv_ug_dir / rel_path
    if p2.exists():
        return p2
    return p


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_cv28(
    cv_ug_dir: Path,
    wav_dir: Path,
    out_dir: Path,
    target_dev_hours: float = 4.0,
    target_test_hours: float = 5.0,
    max_clips_per_speaker: int = 300,
    min_duration: float = 0.5,
    max_duration: float = 30.0,
    workers: int = 4,
    skip_transcode: bool = False,
) -> dict[str, Any]:
    """Prepare 100% speaker-disjoint Common Voice 28.0 (ug) manifests."""
    cv_ug_dir = Path(cv_ug_dir).resolve()
    wav_dir = Path(wav_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    test_raw = _read_cv_tsv(cv_ug_dir / "test.tsv")
    dev_raw = _read_cv_tsv(cv_ug_dir / "dev.tsv")
    val_raw = _read_cv_tsv(cv_ug_dir / "validated.tsv")

    dropped: Counter[str] = Counter(
        {
            "cyrillic": 0,
            "cjk": 0,
            "non_uyghur_arabic": 0,
            "duration": 0,
            "speaker_overlap_prevented": 0,
            "speaker_cap": 0,
            "missing_audio": 0,
            "transcode_error": 0,
        }
    )

    # Step 1: Deterministic speaker-disjoint assignment across official test/dev/validated.
    test_speakers: set[str] = set()
    dev_speakers: set[str] = set()
    split_candidates: dict[str, list[dict[str, str]]] = {"test": [], "dev": [], "train": []}
    seen_paths: set[str] = set()

    for row in test_raw:
        cid = (row.get("client_id") or "").strip()
        rel = (row.get("path") or "").strip()
        if not cid or not rel or rel in seen_paths:
            continue
        test_speakers.add(cid)
        seen_paths.add(rel)
        split_candidates["test"].append(row)

    for row in dev_raw:
        cid = (row.get("client_id") or "").strip()
        rel = (row.get("path") or "").strip()
        if not cid or not rel or rel in seen_paths:
            continue
        if cid in test_speakers:
            dropped["speaker_overlap_prevented"] += 1
            continue
        dev_speakers.add(cid)
        seen_paths.add(rel)
        split_candidates["dev"].append(row)

    eval_speakers = test_speakers | dev_speakers
    for row in val_raw:
        cid = (row.get("client_id") or "").strip()
        rel = (row.get("path") or "").strip()
        if not cid or not rel or rel in seen_paths:
            continue
        if cid in eval_speakers:
            dropped["speaker_overlap_prevented"] += 1
            continue
        seen_paths.add(rel)
        split_candidates["train"].append(row)

    # Step 2: Text normalization & UEY validation.
    text_valid: dict[str, list[dict[str, Any]]] = {"test": [], "dev": [], "train": []}
    for split_name in ("test", "dev", "train"):
        for row in split_candidates[split_name]:
            raw_text = row.get("sentence") or row.get("text") or ""
            norm_text = normalize_uey(raw_text)
            ok, reason = validate_uey_transcript(norm_text)
            if not ok:
                dropped[_classify_reason(reason)] += 1
                continue
            src_audio = _resolve_clip_path(cv_ug_dir, row["path"].strip())
            if not src_audio.exists():
                dropped["missing_audio"] += 1
                continue
            text_valid[split_name].append(
                {
                    "path": row["path"].strip(),
                    "src_audio": src_audio,
                    "client_id": row["client_id"].strip(),
                    "text": norm_text,
                }
            )

    # Step 3: Per-speaker clip cap on train (deterministic sort by path).
    train_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in text_valid["train"]:
        train_by_spk[item["client_id"]].append(item)

    capped_train: list[dict[str, Any]] = []
    for cid in sorted(train_by_spk.keys()):
        items = sorted(train_by_spk[cid], key=lambda x: x["path"])
        if max_clips_per_speaker > 0 and len(items) > max_clips_per_speaker:
            dropped["speaker_cap"] += len(items) - max_clips_per_speaker
            items = items[:max_clips_per_speaker]
        capped_train.extend(items)
    text_valid["train"] = capped_train

    # Step 4: Parallel MP3 -> 16 kHz mono WAV transcoding (or direct WAV check).
    transcode_jobs: list[tuple[str, str]] = []
    item_wav_map: dict[str, Path] = {}
    for split_name in ("test", "dev", "train"):
        for item in text_valid[split_name]:
            src = item["src_audio"]
            rel_stem = Path(item["path"]).stem
            if skip_transcode and src.suffix.lower() == ".wav":
                dst = src
            else:
                dst = wav_dir / f"{rel_stem}.wav"
                transcode_jobs.append((str(src), str(dst)))
            item_wav_map[item["path"]] = dst

    transcode_errors: set[str] = set()
    if transcode_jobs:
        if workers <= 1 or len(transcode_jobs) <= 4:
            for job in transcode_jobs:
                src_s, _, err = _transcode_one(job)
                if err:
                    transcode_errors.add(src_s)
                    dropped["transcode_error"] += 1
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_transcode_one, job) for job in transcode_jobs]
                for fut in as_completed(futs):
                    src_s, _, err = fut.result()
                    if err:
                        transcode_errors.add(src_s)
                        dropped["transcode_error"] += 1

    # Step 5: Duration check via soundfile.info & manifest row assembly.
    final_splits: dict[str, list[dict[str, Any]]] = {"test": [], "dev": [], "train": []}
    for split_name in ("test", "dev", "train"):
        for item in sorted(text_valid[split_name], key=lambda x: x["path"]):
            if str(item["src_audio"]) in transcode_errors:
                continue
            wav_path = item_wav_map[item["path"]]
            if not wav_path.exists():
                dropped["missing_audio"] += 1
                continue
            try:
                info = sf.info(str(wav_path))
                dur = float(info.duration)
            except Exception:
                dropped["duration"] += 1
                continue
            if info.samplerate != 16000 or info.channels != 1:
                dropped["duration"] += 1
                continue
            if not (min_duration <= dur <= max_duration):
                dropped["duration"] += 1
                continue
            stem = Path(item["path"]).stem
            final_splits[split_name].append(
                {
                    "id": f"cv28-{split_name}-{stem}",
                    "audio": str(wav_path.resolve()),
                    "text": item["text"],
                    "duration": round(dur, 4),
                    "speaker": item["client_id"],
                    "source": "cv28",
                }
            )

    # Step 6: Optional whole-speaker top-up if test/dev are under target hours
    # (only if train has >= 4 distinct speakers so we never starve tiny datasets).
    def _hours(rows: list[dict[str, Any]]) -> float:
        return sum(r["duration"] for r in rows) / 3600.0

    train_spk_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in final_splits["train"]:
        train_spk_rows[r["speaker"]].append(r)

    for target_split, target_h in (("test", target_test_hours), ("dev", target_dev_hours)):
        if target_h <= 0:
            continue
        while _hours(final_splits[target_split]) < target_h and len(train_spk_rows) > 3:
            # Move lowest-clip speaker deterministically
            cand_spk = min(train_spk_rows.keys(), key=lambda s: (len(train_spk_rows[s]), s))
            moved = train_spk_rows.pop(cand_spk)
            for r in moved:
                r["id"] = r["id"].replace("cv28-train-", f"cv28-{target_split}-", 1)
                final_splits[target_split].append(r)

    final_splits["train"] = [r for s in sorted(train_spk_rows.keys()) for r in train_spk_rows[s]]

    # Hard invariant: 0 speaker overlap across train/dev/test.
    s_tr = {r["speaker"] for r in final_splits["train"]}
    s_dv = {r["speaker"] for r in final_splits["dev"]}
    s_ts = {r["speaker"] for r in final_splits["test"]}
    assert not (s_tr & s_dv), f"Speaker leakage train/dev: {s_tr & s_dv}"
    assert not (s_tr & s_ts), f"Speaker leakage train/test: {s_tr & s_ts}"
    assert not (s_dv & s_ts), f"Speaker leakage dev/test: {s_dv & s_ts}"

    for split_name in ("train", "dev", "test"):
        _write_jsonl(out_dir / f"cv28_{split_name}.jsonl", final_splits[split_name])

    stats = {
        "dataset": "cv28-ug",
        "splits": {
            split_name: {
                "utterances": len(final_splits[split_name]),
                "speakers": len({r["speaker"] for r in final_splits[split_name]}),
                "hours": round(_hours(final_splits[split_name]), 4),
            }
            for split_name in ("train", "dev", "test")
        },
        "dropped": dict(dropped),
        "max_clips_per_speaker": max_clips_per_speaker,
        "min_duration": min_duration,
        "max_duration": max_duration,
    }
    (out_dir / "manifest_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def _index_wavs_by_stem(root: Path, exclude_dirs: set[str] | None = None) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    if not root or not root.exists():
        return index
    excluded = exclude_dirs or set()
    for p in sorted(root.rglob("*.wav")):
        if excluded and any(part in excluded for part in p.relative_to(root).parts[:-1]):
            continue
        index[p.stem].append(p.resolve())
    return index


def _stage_wav(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copy2(str(src), str(dst))
    return dst.resolve()


def _extract_stem(raw_path: str) -> str:
    # Handle Windows backslashes (e.g. data\F1000_001.wav) and POSIX slashes
    cleaned = raw_path.strip().replace("\\", "/")
    return Path(cleaned).stem


def _read_thuyg_uey_csv(csv_path: Path) -> list[tuple[str, str]]:
    """Return list of (stem, transcript) from a gheyret/thuyg20_scripts CSV."""
    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;") if sample.strip() else csv.excel
        reader = csv.reader(f, dialect)
        header = next(reader, None)
        if header is None:
            return rows
        lower_h = [h.strip().lower() for h in header]
        has_header = any(k in lower_h for k in ("file", "path", "wav", "audio", "text", "uey", "sentence", "transcript"))
        if has_header:
            path_idx = 0
            text_idx = len(header) - 1
            for i, col in enumerate(lower_h):
                if any(k in col for k in ("file", "path", "wav", "audio", "id")):
                    path_idx = i
                if any(k in col for k in ("uey", "text", "sentence", "transcript", "label")):
                    text_idx = i
        else:
            path_idx, text_idx = 0, 1 if len(header) > 1 else 0
            if len(header) >= 2:
                rows.append((_extract_stem(header[path_idx]), header[text_idx]))

        for row in reader:
            if not row or len(row) <= max(path_idx, text_idx):
                continue
            stem = _extract_stem(row[path_idx])
            text = row[text_idx].strip()
            if stem and text:
                rows.append((stem, text))
    return rows


def prepare_thuyg20(
    thuyg_dir: Path,
    uey_csv_dir: Path | None,
    out_dir: Path,
    test_noise_dir: Path | None = None,
    wav_dir: Path | None = None,
    fetch_uey_csvs: bool = False,
    min_duration: float = 0.5,
    max_duration: float = 30.0,
) -> dict[str, Any]:
    """Prepare THUYG-20 UEY manifests (train, dev, test, optional test_noise)."""
    thuyg_dir = Path(thuyg_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if uey_csv_dir is None:
        if fetch_uey_csvs:
            uey_csv_dir = out_dir / "thuyg20_uey_csvs"
        else:
            raise ValueError("uey_csv_dir is required unless fetch_uey_csvs=True")
    uey_csv_dir = Path(uey_csv_dir).resolve()
    uey_csv_dir.mkdir(parents=True, exist_ok=True)
    staged_root = Path(wav_dir).resolve() if wav_dir is not None else None

    if fetch_uey_csvs:
        for _, (local_name, remote_name) in THUYG20_UEY_FILES.items():
            dst = uey_csv_dir / local_name
            if not dst.exists():
                url = THUYG20_UEY_BASE_URL + remote_name
                urllib.request.urlretrieve(url, str(dst))

    if test_noise_dir is None and (thuyg_dir / "test_noise").is_dir():
        test_noise_dir = thuyg_dir / "test_noise"

    wav_index = _index_wavs_by_stem(thuyg_dir, exclude_dirs={"test_noise"})
    noise_index = _index_wavs_by_stem(test_noise_dir.resolve()) if test_noise_dir else {}

    dropped: Counter[str] = Counter()
    split_stats: dict[str, Any] = {}
    test_stem_to_text: dict[str, str] = {}

    for split_name, (local_name, _) in THUYG20_UEY_FILES.items():
        csv_path = uey_csv_dir / local_name
        if not csv_path.exists():
            # Also try space-stripped name
            alt = uey_csv_dir / local_name.replace(" ", "")
            if alt.exists():
                csv_path = alt
            else:
                raise FileNotFoundError(f"Missing THUYG-20 UEY CSV: {csv_path}")

        manifest_rows: list[dict[str, Any]] = []
        for stem, raw_text in _read_thuyg_uey_csv(csv_path):
            norm_text = normalize_uey(raw_text)
            ok, reason = validate_uey_transcript(norm_text)
            if not ok:
                dropped[_classify_reason(reason)] += 1
                continue
            if split_name == "test":
                test_stem_to_text[stem] = norm_text
            candidates = wav_index.get(stem, [])
            if not candidates:
                dropped["missing_audio"] += 1
                continue
            wav_path = candidates[0]
            try:
                info = sf.info(str(wav_path))
                dur = float(info.duration)
            except Exception:
                dropped["duration"] += 1
                continue
            if info.samplerate != 16000 or info.channels != 1:
                dropped["bad_audio_format"] += 1
                continue
            if not (min_duration <= dur <= max_duration):
                dropped["duration"] += 1
                continue
            final_wav = _stage_wav(wav_path, staged_root / "clean" / f"{stem}.wav") if staged_root else wav_path
            spk = stem.split("_")[0] if "_" in stem else stem
            manifest_rows.append(
                {
                    "id": f"thuyg20-{split_name}-{stem}",
                    "audio": str(final_wav),
                    "text": norm_text,
                    "duration": round(dur, 4),
                    "speaker": spk,
                    "source": "thuyg20",
                }
            )

        _write_jsonl(out_dir / f"thuyg20_{split_name}.jsonl", manifest_rows)
        split_stats[split_name] = {
            "utterances": len(manifest_rows),
            "hours": round(sum(r["duration"] for r in manifest_rows) / 3600.0, 4),
        }

    if test_noise_dir and noise_index:
        noise_rows: list[dict[str, Any]] = []
        for stem, norm_text in sorted(test_stem_to_text.items()):
            noise_paths = noise_index.get(stem, [])
            for idx, wav_path in enumerate(noise_paths):
                try:
                    info = sf.info(str(wav_path))
                    dur = float(info.duration)
                except Exception:
                    dropped["duration"] += 1
                    continue
                if info.samplerate != 16000 or info.channels != 1:
                    dropped["bad_audio_format"] += 1
                    continue
                if not (min_duration <= dur <= max_duration):
                    dropped["duration"] += 1
                    continue
                parent_tag = wav_path.parent.name
                if staged_root is not None:
                    if len(noise_paths) == 1 and parent_tag == "test_noise":
                        dst_noise = staged_root / "noise" / f"{stem}.wav"
                    else:
                        dst_noise = staged_root / "noise" / parent_tag / f"{stem}.wav"
                    final_wav = _stage_wav(wav_path, dst_noise)
                else:
                    final_wav = wav_path
                uid = f"thuyg20-noise-{parent_tag}-{stem}" if idx == 0 else f"thuyg20-noise-{parent_tag}-{stem}-{idx}"
                noise_rows.append(
                    {
                        "id": uid,
                        "audio": str(final_wav),
                        "text": norm_text,
                        "duration": round(dur, 4),
                        "speaker": stem.split("_")[0] if "_" in stem else stem,
                        "source": "thuyg20_noise",
                    }
                )
        _write_jsonl(out_dir / "thuyg20_test_noise.jsonl", noise_rows)
        split_stats["test_noise"] = {
            "utterances": len(noise_rows),
            "hours": round(sum(r["duration"] for r in noise_rows) / 3600.0, 4),
        }

    stats = {"dataset": "thuyg20-uey", "splits": split_stats, "dropped": dict(dropped)}
    (out_dir / "thuyg20_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def _manifest_to_cutset_jsonl_gz(
    manifest_path: Path,
    out_cuts_path: Path,
    lang: str = "ug",
    min_duration: float = 0.5,
    max_duration: float = 30.0,
) -> tuple[int, float]:
    """Convert a JSONL manifest to a Lhotse CutSet .jsonl.gz file.

    Uses lhotse when installed; otherwise writes Lhotse-compatible MonoCut JSONL.gz directly.
    """
    manifest_path = Path(manifest_path).resolve()
    out_cuts_path = Path(out_cuts_path).resolve()
    out_cuts_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")

    try:
        from lhotse import CutSet, Recording, SupervisionSegment

        cuts, seen = [], set()
        for idx, row in enumerate(rows, 1):
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = (manifest_path.parent / audio).resolve()
            info = sf.info(str(audio))
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(f"Line {idx}: expected 16 kHz mono WAV: {audio}")
            start = float(row.get("start", 0.0))
            duration = float(row.get("duration", info.duration - start))
            text = row["text"].strip()
            if not text or not math.isfinite(start + duration) or not (min_duration <= duration <= max_duration):
                continue
            cid = str(row.get("id", f"{lang}-{idx:08d}"))
            if cid in seen:
                raise ValueError(f"Duplicate cut ID: {cid}")
            seen.add(cid)
            rec = Recording.from_file(audio, recording_id=cid)
            cut = rec.to_cut().truncate(offset=start, duration=duration)
            cut.id = cid
            cut.supervisions = [
                SupervisionSegment(
                    id=cid,
                    recording_id=cid,
                    start=0.0,
                    duration=cut.duration,
                    channel=0,
                    text=text,
                    language=lang,
                    speaker=row.get("speaker"),
                )
            ]
            cuts.append(cut)
        CutSet.from_cuts(cuts).to_file(out_cuts_path)
        return len(cuts), sum(c.duration for c in cuts)
    except ImportError:
        # Pure-Python Lhotse MonoCut JSONL.gz writer (exact Lhotse schema)
        seen = set()
        count = 0
        total_dur = 0.0
        with gzip.open(out_cuts_path, "wt", encoding="utf-8") as gz:
            for idx, row in enumerate(rows, 1):
                audio = Path(row["audio"])
                if not audio.is_absolute():
                    audio = (manifest_path.parent / audio).resolve()
                info = sf.info(str(audio))
                if info.samplerate != 16000 or info.channels != 1:
                    raise ValueError(f"Line {idx}: expected 16 kHz mono WAV: {audio}")
                start = float(row.get("start", 0.0))
                duration = float(row.get("duration", info.duration - start))
                text = row["text"].strip()
                if not text or not math.isfinite(start + duration) or not (min_duration <= duration <= max_duration):
                    continue
                cid = str(row.get("id", f"{lang}-{idx:08d}"))
                if cid in seen:
                    raise ValueError(f"Duplicate cut ID: {cid}")
                seen.add(cid)
                num_samples = int(info.frames)
                cut_obj = {
                    "id": cid,
                    "start": start,
                    "duration": duration,
                    "channel": 0,
                    "supervisions": [
                        {
                            "id": cid,
                            "recording_id": cid,
                            "start": 0.0,
                            "duration": duration,
                            "channel": 0,
                            "text": text,
                            "language": lang,
                            "speaker": row.get("speaker"),
                        }
                    ],
                    "recording": {
                        "id": cid,
                        "sources": [{"type": "file", "channels": [0], "source": str(audio)}],
                        "sampling_rate": int(info.samplerate),
                        "num_samples": num_samples,
                        "duration": float(info.duration),
                        "channel_ids": [0],
                    },
                    "type": "MonoCut",
                }
                gz.write(json.dumps(cut_obj, ensure_ascii=False) + "\n")
                count += 1
                total_dur += duration
        return count, total_dur


def build_cuts_and_mixes(
    manifests: list[Path],
    out_dir: Path,
    lang: str = "ug",
    min_duration: float = 0.5,
    max_duration: float = 30.0,
    write_mixes: bool = True,
) -> dict[str, Any]:
    """Build Lhotse CutSet .jsonl.gz files and stage mix JSONs."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, Path] = {}
    summary: dict[str, Any] = {}

    for m in manifests:
        m_path = Path(m).resolve()
        out_gz = out_dir / f"{m_path.stem}.jsonl.gz"
        n_cuts, dur_s = _manifest_to_cutset_jsonl_gz(
            m_path, out_gz, lang=lang, min_duration=min_duration, max_duration=max_duration
        )
        built[m_path.stem] = out_gz
        summary[m_path.stem] = {"path": str(out_gz), "cuts": n_cuts, "hours": round(dur_s / 3600.0, 4)}

    mixes: dict[str, str] = {}
    if write_mixes:
        thuyg_tr = built.get("thuyg20_train")
        cv28_tr = built.get("cv28_train")
        if thuyg_tr:
            p = out_dir / "mix_smoke.json"
            p.write_text(json.dumps({str(thuyg_tr): 1.0}, indent=2) + "\n", encoding="utf-8")
            mixes["mix_smoke"] = str(p)
        if cv28_tr and thuyg_tr:
            p = out_dir / "mix_stage1.json"
            p.write_text(json.dumps({str(cv28_tr): 0.96, str(thuyg_tr): 0.04}, indent=2) + "\n", encoding="utf-8")
            mixes["mix_stage1"] = str(p)
        if cv28_tr:
            p = out_dir / "mix_stage2.json"
            p.write_text(json.dumps({str(cv28_tr): 1.0}, indent=2) + "\n", encoding="utf-8")
            mixes["mix_stage2"] = str(p)

    return {"cuts": summary, "mixes": mixes}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cv = sub.add_parser("prepare-cv28", help="Prepare speaker-disjoint Common Voice 28.0 (ug) manifests")
    p_cv.add_argument("--cv-ug-dir", "--cv-dir", dest="cv_ug_dir", type=Path, required=True)
    p_cv.add_argument("--wav-dir", "--audio-out-dir", dest="wav_dir", type=Path, required=True)
    p_cv.add_argument("--out-dir", type=Path, required=True)
    p_cv.add_argument("--target-dev-hours", type=float, default=4.0)
    p_cv.add_argument("--target-test-hours", type=float, default=5.0)
    p_cv.add_argument("--max-clips-per-speaker", type=int, default=300)
    p_cv.add_argument("--min-duration", type=float, default=0.5)
    p_cv.add_argument("--max-duration", type=float, default=30.0)
    p_cv.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p_cv.add_argument("--skip-transcode", action="store_true")

    p_th = sub.add_parser("prepare-thuyg20", help="Prepare THUYG-20 UEY manifests")
    p_th.add_argument("--thuyg-dir", type=Path, required=True)
    p_th.add_argument("--test-noise-dir", type=Path, default=None)
    p_th.add_argument("--wav-dir", "--audio-out-dir", dest="wav_dir", type=Path, default=None)
    p_th.add_argument("--uey-csv-dir", type=Path, default=None)
    p_th.add_argument("--out-dir", type=Path, required=True)
    p_th.add_argument("--fetch-uey-csvs", action="store_true")
    p_th.add_argument("--min-duration", type=float, default=0.5)
    p_th.add_argument("--max-duration", type=float, default=30.0)

    p_bc = sub.add_parser("build-cuts", help="Build Lhotse CutSet .jsonl.gz files and stage mix JSONs")
    p_bc.add_argument("--manifests", type=Path, nargs="*", default=None)
    p_bc.add_argument("--manifests-dir", type=Path, default=None)
    p_bc.add_argument("--out-dir", type=Path, required=True)
    p_bc.add_argument("--lang", default="ug")
    p_bc.add_argument("--min-duration", type=float, default=0.5)
    p_bc.add_argument("--max-duration", type=float, default=30.0)
    p_bc.add_argument("--no-mixes", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "prepare-cv28":
        res = prepare_cv28(
            cv_ug_dir=args.cv_ug_dir,
            wav_dir=args.wav_dir,
            out_dir=args.out_dir,
            target_dev_hours=args.target_dev_hours,
            target_test_hours=args.target_test_hours,
            max_clips_per_speaker=args.max_clips_per_speaker,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            workers=args.workers,
            skip_transcode=args.skip_transcode,
        )
    elif args.cmd == "prepare-thuyg20":
        if args.uey_csv_dir is None and not args.fetch_uey_csvs:
            parser.error("prepare-thuyg20 requires --uey-csv-dir unless --fetch-uey-csvs is set")
        res = prepare_thuyg20(
            thuyg_dir=args.thuyg_dir,
            uey_csv_dir=args.uey_csv_dir,
            out_dir=args.out_dir,
            test_noise_dir=args.test_noise_dir,
            wav_dir=args.wav_dir,
            fetch_uey_csvs=args.fetch_uey_csvs,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
        )
    else:
        manifests: list[Path] = list(args.manifests or [])
        if args.manifests_dir is not None:
            mdir = args.manifests_dir.resolve()
            auto = sorted(list(mdir.glob("cv28_*.jsonl")) + list(mdir.glob("thuyg20_*.jsonl")))
            manifests.extend(auto)
        # Deduplicate preserving order
        seen_m: set[Path] = set()
        unique_manifests: list[Path] = []
        for m in manifests:
            rm = m.resolve()
            if rm not in seen_m:
                seen_m.add(rm)
                unique_manifests.append(rm)
        if not unique_manifests:
            parser.error("build-cuts requires --manifests and/or --manifests-dir containing {cv28,thuyg20}_*.jsonl")
        res = build_cuts_and_mixes(
            manifests=unique_manifests,
            out_dir=args.out_dir,
            lang=args.lang,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            write_mixes=not args.no_mixes,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
