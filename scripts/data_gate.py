#!/usr/bin/env python3
"""Block training on mislabelled, duplicated or leaked speech data (see .agents/skills/tinyasr-data-gate).

  python3 scripts/data_gate.py --train a.jsonl.gz b.jsonl.gz --test t.jsonl.gz \
      --model-tzf ug_v1.1.tzf.gz --libtinyasr libtinyasr.so --vad-onnx silero_vad.onnx.gz --out-json gate.json

Exit code 0 = safe to train, 2 = blocked. Gate 1 (files) always runs; gate 2 (labels) needs --model-tzf.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uyghur_script import normalize_uey  # noqa: E402
from uyghur_script.metrics import compute_cer_wer  # noqa: E402

BAD_CLIP_CER = 0.40
MAX_BAD_FRAC = 0.10
MAX_SPEAKERS_FOR_SPLIT = 50


def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Flatten a lhotse .jsonl(.gz) manifest to id / text / speaker / wav / source rows."""
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            c = json.loads(line)
            sup = c["supervisions"][0]
            rows.append({
                "id": c["id"],
                "text": sup["text"],
                "speaker": str(sup.get("speaker") or ""),
                "wav": c["recording"]["sources"][0]["source"],
                "manifest": Path(path).name,
            })
    return rows


def hash_rows(rows: list[dict[str, Any]], workers: int = 8) -> dict[str, str]:
    """sha256 per distinct WAV path. A missing file raises: the manifest is broken."""
    paths = sorted({r["wav"] for r in rows})
    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(paths, ex.map(lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(), paths)))


def find_label_conflicts(rows: list[dict[str, Any]], hashes: dict[str, str]) -> list[list[dict[str, Any]]]:
    """Groups of byte-identical audio that carry different transcripts."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[hashes[r["wav"]]].append(r)
    return [g for g in groups.values() if len({normalize_uey(r["text"]) for r in g}) > 1]


def find_leaks(
    train: list[dict[str, Any]], test: list[dict[str, Any]], hashes: dict[str, str]
) -> list[tuple[str, str]]:
    """(train id, test id) pairs that share identical audio."""
    test_by_hash = {hashes[r["wav"]]: r["id"] for r in test}
    return [(r["id"], test_by_hash[hashes[r["wav"]]]) for r in train if hashes[r["wav"]] in test_by_hash]


def group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group by manifest x clip type, and by speaker too when a manifest has few speakers."""
    speakers: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        speakers[r["manifest"]].add(r["speaker"])
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        # letter-only id parts name the clip type: folk-UYZH-W-0001-S04 -> folk-UYZH-W
        kind = "-".join(p for p in r["id"].split("-")[:3] if re.fullmatch(r"[A-Za-z]+\d?[a-z]*", p)) or "clip"
        key = f"{r['manifest']}|{kind}"
        if len(speakers[r["manifest"]]) <= MAX_SPEAKERS_FOR_SPLIT:
            key += f"|{r['speaker']}"
        out[key].append(r)
    return out


def check_labels(
    rows: list[dict[str, Any]],
    decode: Callable[[str], str],
    *,
    per_group: int = 60,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Decode a sample of every group and report how many clips badly disagree with their label."""
    report = []
    for key, grp in sorted(group_rows(rows).items()):
        sample = random.Random(seed).sample(grp, min(per_group, len(grp)))
        bad = []
        for r in sample:
            ref = normalize_uey(r["text"])
            hyp = normalize_uey(decode(r["wav"]))
            cer = compute_cer_wer([ref], [hyp], strip_punct=True)["cer"]
            if cer > BAD_CLIP_CER:
                bad.append({"id": r["id"], "ref": ref[:120], "hyp": hyp[:120], "cer": round(float(cer), 3)})
        report.append({
            "group": key, "clips": len(grp), "sampled": len(sample), "bad": len(bad),
            # two stray clips never block a tiny group
            "blocked": len(bad) > max(2, MAX_BAD_FRAC * len(sample)),
            "examples": bad[:5],
        })
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--test", type=Path, nargs="*", default=[])
    ap.add_argument("--model-tzf", type=Path)
    ap.add_argument("--libtinyasr", type=Path)
    ap.add_argument("--vad-onnx", type=Path)
    ap.add_argument("--per-group", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args(argv)

    train = [r for p in a.train for r in read_manifest(p)]
    test = [r for p in a.test for r in read_manifest(p)]
    hashes = hash_rows(train + test)
    conflicts = find_label_conflicts(train + test, hashes)
    leaks = find_leaks(train, test, hashes)
    print(f"[gate 1] {len(hashes)} files | conflicting labels: {len(conflicts)} | train/test leaks: {len(leaks)}", flush=True)
    for g in conflicts[:3]:
        print("   ", [(r["id"], r["text"][:50]) for r in g[:3]], flush=True)

    labels: list[dict[str, Any]] = []
    if a.model_tzf:
        from tinyasr_ffi import TinyAsrFFI

        with TinyAsrFFI(a.libtinyasr, a.model_tzf, a.vad_onnx, threads=a.threads) as ffi:
            labels = check_labels(
                train + test,
                lambda w: str(ffi.transcribe_full_context(w, lang="ug", beam=1).get("text") or ""),
                per_group=a.per_group,
            )
        for g in labels:
            print(f"[gate 2] {'BLOCK' if g['blocked'] else 'ok   '} {g['bad']:>3}/{g['sampled']:<3} {g['group']}", flush=True)
    else:
        print("[gate 2] SKIPPED: no --model-tzf, labels were not checked", flush=True)

    blocked = bool(conflicts or leaks or any(g["blocked"] for g in labels))
    if a.out_json:
        a.out_json.write_text(json.dumps({
            "blocked": blocked, "label_check_ran": bool(a.model_tzf),
            "conflicts": [[r["id"] for r in g] for g in conflicts], "leaks": leaks, "labels": labels,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DATA GATE: " + ("BLOCKED, do not train" if blocked else "PASSED"), flush=True)
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
