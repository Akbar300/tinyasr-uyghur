#!/usr/bin/env python3
"""v2.2 data: dictionary words + Common Voice sentences the model has never seen.

Adds to the v2.1 manifests already on local SSD:
  1. uyghur-language/data dictionary recordings ("feel free to use the data for your applications or AI
     training"): 20,967 clips tied to a headword by the JSON files. One speaker, so the weight stays small
     and every clip also gets a speed/level/noise variant. 500 words are held out as dict_test_500.
  2. CV28 validated clips with new sentences, capped per speaker, sharing neither speaker nor sentence
     with cv28_dev / cv28_test.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v2_1_data import (  # noqa: E402
    _write_normalized_mix,
    collect_blocked_speakers,
    is_speaker_disjoint,
    normalize_to_target_dbfs,
)
from build_v2_data import _make_lhotse_cut, _read_jsonl_gz, _resample_speed, _to_16k_mono_wav, _write_jsonl_gz  # noqa: E402
from uyghur_script import normalize_uey, validate_uey_transcript  # noqa: E402
from uyghur_script.metrics import strip_punct_for_eval  # noqa: E402

SR = 16000
N_DICT_TEST = 500


def sentence_key(text: str) -> str:
    return " ".join(strip_punct_for_eval(normalize_uey(text)).split())


def clean_headword(word: str) -> str | None:
    """Spoken form of a dictionary headword, or None if it is not a plain Uyghur word/phrase."""
    w = re.sub(r"[Ⅰ-ⅿ0-9]+", "", re.sub(r"[(\[].*?[)\]]", "", word or ""))
    w = normalize_uey(w).strip(" -،.")
    if len(w) < 2 or not validate_uey_transcript(w, allow_digits=False, allow_latin=False)[0]:
        return None
    return w


def split_dictionary(entries: list[tuple[str, str]], n_test: int = N_DICT_TEST, seed: int = 22):
    """(train, test) lists of (audio id, word); no word text is shared between them."""
    by_word: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for aid, word in sorted(entries):
        by_word[sentence_key(word)].append((aid, word))
    keys = sorted(by_word)
    test_keys = set(random.Random(seed).sample(keys, min(n_test, len(keys) // 10)))
    train = [e for k in keys if k not in test_keys for e in by_word[k]]
    random.Random(seed).shuffle(train)  # the sampler reads from the top, so A-Z order would starve late letters
    return train, [by_word[k][0] for k in keys if k in test_keys]


def select_new_sentences(rows, *, blocked_speakers, used_stems, used_sentences, held_out_sentences, per_speaker, limit, seed=22):
    """One clip per never-used sentence, capped per speaker, disjoint from dev/test speakers and sentences."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    seen = set(used_sentences) | set(held_out_sentences)
    count: dict[str, int] = defaultdict(int)
    out = []
    for r in rows:
        key = sentence_key(r["sentence"])
        if (
            not key or key in seen or Path(r["path"]).stem in used_stems
            or count[r["client_id"]] >= per_speaker
            or not is_speaker_disjoint(r["client_id"], blocked_speakers)
        ):
            continue
        seen.add(key)
        count[r["client_id"]] += 1
        out.append(r)
        if len(out) >= limit:
            break
    return out


def build_dictionary(repo: Path, out_dir: Path, manifest_dir: Path, noise_dir: Path) -> tuple[Path, Path, Path]:
    outs = tuple(manifest_dir / f"{n}.jsonl.gz" for n in ("dict_train", "dict_aug", "dict_test_500"))
    if all(p.exists() for p in outs):
        return outs
    mp3 = {p.stem: p for p in (repo / "uyghur-dictionary-audio").glob("*/*.mp3")}
    entries = []
    for f in sorted((repo / "uyghur-dictionary").glob("*.json")):
        for e in json.loads(f.read_text(encoding="utf-8"))["Entries"]:
            aid, word = Path(e.get("audio") or "").stem, clean_headword(e.get("word") or "")
            if word and aid in mp3:
                entries.append((aid, word))
    train, test = split_dictionary(entries)
    noises = [sf.read(str(p), dtype="float32")[0] for p in sorted(noise_dir.glob("*.wav"))]
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(item):
        aid, word, is_test = item
        rng = random.Random(int(aid))
        raw = out_dir / f"{aid}_raw.wav"
        if not _to_16k_mono_wav(mp3[aid], raw):
            return None
        x, _ = sf.read(str(raw), dtype="float32")
        raw.unlink()
        if not 0.3 <= len(x) / SR <= 12 or float(np.abs(x).max()) < 0.01:
            return None

        def emit(y, tag):
            # a mic clip has room around the word; this also keeps every cut above the 1 s training minimum
            y = np.pad(y, (int(rng.uniform(0.2, 0.6) * SR), int(rng.uniform(0.3, 0.8) * SR)))
            y = y + np.random.default_rng(int(aid)).normal(0, 2e-4, len(y)).astype(np.float32)
            p = out_dir / f"{aid}{tag}.wav"
            return y, p

        def save(y, p, tag):
            sf.write(str(p), np.clip(y, -0.99, 0.99), SR, subtype="PCM_16")
            return _make_lhotse_cut(f"dict-{aid}{tag}", p, len(y) / SR, word, speaker="dict")

        y, p = emit(x, "")
        clean = save(y, p, "")
        if is_test:
            return clean, None
        y, p = emit(np.asarray(_resample_speed(x, rng.uniform(0.84, 1.18)), dtype=np.float32), "_aug")
        y = normalize_to_target_dbfs(y, rng.uniform(-38, -18))
        if noises:
            nz = rng.choice(noises)
            nz = np.resize(nz[rng.randrange(max(1, len(nz) - len(y))):], len(y))
            snr = rng.uniform(8, 25)
            y = y + nz * float(np.sqrt((y**2).mean() / ((nz**2).mean() + 1e-12)) * 10 ** (-snr / 20))
        return clean, save(y, p, "_aug")

    with ThreadPoolExecutor(4) as ex:
        tr = [r for r in ex.map(one, [(a, w, False) for a, w in train]) if r]
        te = [r for r in ex.map(one, [(a, w, True) for a, w in test]) if r]
    _write_jsonl_gz(outs[0], [c for c, _ in tr])
    _write_jsonl_gz(outs[1], [a for _, a in tr])
    _write_jsonl_gz(outs[2], [c for c, _ in te])
    print(f"[v2.2 data] dictionary: train={len(tr)} (+{len(tr)} augmented), held-out test={len(te)}", flush=True)
    return outs


def build_new_cv28(a, out_dir: Path) -> tuple[Path, Path]:
    out_all, out_punct = (a.manifest_dir / f"cv28_v22_new{s}.jsonl.gz" for s in ("", "_punct"))
    if out_all.exists() and out_punct.exists():
        return out_all, out_punct
    md = a.manifest_dir
    held = [md / "cv28_dev.jsonl.gz", md / "cv28_test.jsonl.gz"]
    blocked = collect_blocked_speakers(held)
    held_sent = {sentence_key(c["supervisions"][0]["text"]) for p in held for c in _read_jsonl_gz(p)}
    used_stems, used_sent = set(), set()
    for n in ("cv28_train", "cv28_other_and_conv", "cv28_v21_overflow_other"):
        for c in _read_jsonl_gz(md / f"{n}.jsonl.gz"):
            used_stems.add(Path(c["recording"]["sources"][0]["source"]).stem)
            used_sent.add(sentence_key(c["supervisions"][0]["text"]))
    rows = []
    with next((a.raw_dir / "cv28_tsvs").rglob("validated.tsv")).open(encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            s = normalize_uey((r.get("sentence") or "").strip(), repair_initial_hamza=True, normalize_quotes=True)
            if s and r.get("client_id") and r.get("path") and validate_uey_transcript(s, allow_digits=True, allow_latin=False)[0]:
                rows.append({"path": r["path"].strip(), "client_id": r["client_id"].strip(), "sentence": s})
    pick = select_new_sentences(
        rows, blocked_speakers=blocked, used_stems=used_stems, used_sentences=used_sent,
        held_out_sentences=held_sent, per_speaker=a.per_speaker, limit=a.max_new_cv28,
    )
    print(f"[v2.2 data] CV28: {len(pick)} clips with new sentences from {len({r['client_id'] for r in pick})} speakers", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {Path(r["path"]).name for r in pick if not (out_dir / (Path(r["path"]).stem + ".wav")).exists()}
    n = 0
    if want:
        with tarfile.open(a.drive_root / "raw/1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz", "r|gz") as tf:
            for m in tf:
                bn = Path(m.name).name
                if not m.isfile() or bn not in want:
                    continue
                mp3 = out_dir / bn
                mp3.write_bytes(tf.extractfile(m).read())
                _to_16k_mono_wav(mp3, out_dir / (mp3.stem + ".wav"))
                mp3.unlink()
                n += 1
                if n % 2000 == 0:
                    print(f"    extracted {n}/{len(want)}", flush=True)
                if n >= len(want):
                    break
    cuts = []
    for r in pick:
        wp = out_dir / (Path(r["path"]).stem + ".wav")
        if wp.exists():
            dur = float(sf.info(str(wp)).duration)
            if 1.0 <= dur <= 28.0:
                cuts.append(_make_lhotse_cut(f"cv28-v22-{wp.stem}", wp, dur, r["sentence"], speaker=r["client_id"]))
    if len(cuts) < 0.9 * len(pick):
        raise RuntimeError(f"only {len(cuts)}/{len(pick)} CV28 clips were usable")
    _write_jsonl_gz(out_all, cuts)
    _write_jsonl_gz(out_punct, [c for c in cuts if any(p in c["supervisions"][0]["text"] for p in ".،؟!")])
    return out_all, out_punct


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/tinyasr-uyghur"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/content/raw"))
    ap.add_argument("--audio-dir", type=Path, default=Path("/content/audio_16k"))
    ap.add_argument("--manifest-dir", type=Path, default=Path("/content/manifests"))
    ap.add_argument("--dict-repo", type=Path, default=Path("/content/dict/repo"))
    ap.add_argument("--noise-dir", type=Path, default=Path("/content/noise_wavs_v21"))
    ap.add_argument("--max-new-cv28", type=int, default=30000)
    ap.add_argument("--per-speaker", type=int, default=300)
    a = ap.parse_args()
    md = a.manifest_dir

    d_train, d_aug, d_test = build_dictionary(a.dict_repo, a.audio_dir / "dict_16k", md, a.noise_dir)
    cv_new, cv_new_punct = build_new_cv28(a, a.audio_dir / "cv28_v22_16k")

    g = lambda n: md / f"{n}.jsonl.gz"  # noqa: E731
    _write_normalized_mix(md / "mix_v2_2_s1.json", [
        (g("cv28_train"), 0.22), (g("cv28_other_and_conv"), 0.08), (g("cv28_v21_overflow_other"), 0.15),
        (cv_new, 0.15), (g("thuyg20_train"), 0.02), (g("thuyg20_sre_pseudo"), 0.01), (g("folk_train"), 0.05),
        (g("v21_cal_aug"), 0.20), (d_train, 0.06), (d_aug, 0.06),
    ])
    _write_normalized_mix(md / "mix_v2_2_s2.json", [
        (g("cv28_train"), 0.42), (g("cv28_v21_overflow_punct"), 0.14), (cv_new_punct, 0.14),
        (g("folk_sentences_punct"), 0.06), (g("v21_cal_aug_punct"), 0.20), (d_train, 0.04),
    ])

    out = a.drive_root / "data" / "v2_2"
    out.mkdir(parents=True, exist_ok=True)
    for p in (d_train, d_aug, d_test, cv_new, cv_new_punct, md / "mix_v2_2_s1.json", md / "mix_v2_2_s2.json"):
        shutil.copy2(p, out / p.name)
    for name in ("dict_16k", "cv28_v22_16k"):
        with tarfile.open(out / f"{name}.tar", "w") as tf:
            tf.add(a.audio_dir / name, arcname=f"audio_16k/{name}")
    (out / "v2_2_prep_done.ok").write_text("done\n")
    print("[v2.2 data] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
