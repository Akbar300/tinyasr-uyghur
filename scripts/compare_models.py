#!/usr/bin/env python3
"""Score several exported packs on identical clips and gate one against a baseline.

  python3 scripts/compare_models.py --models v1.1 v2.0 v2.1 --out /path/compare.json

Transcripts and scores are cached per model beside the output JSON; delete both after a re-export. Conversation clips are test-only: never train on them.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uyghur_script import normalize_legacy_uly_to_2008, normalize_uey, uly_to_uey  # noqa: E402
from uyghur_script.metrics import compute_cer_wer, strip_punct_for_eval  # noqa: E402

DRIVE = Path("/content/drive/MyDrive/tinyasr-uyghur")
MAN = Path("/content/manifests")
LIB = "/content/dkaraush-tinyasr/target/release/libtinyasr.so"
VAD = "/content/dkaraush-tinyasr/models/silero_vad.onnx.gz"
FILLERS = {uly_to_uey(w) for w in "mm mmm hm hmm he he'e ha haha hahaha hahahaha ah a e em um hehe".split()}


def read_manifest(p: Path) -> list[dict]:
    with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [{
        "id": c["id"], "wav": c["recording"]["sources"][0]["source"],
        "ref": c["supervisions"][0]["text"], "spk": str(c["supervisions"][0].get("speaker") or ""),
    } for c in rows]


def conversation_clips(out: Path = Path("/content/conv_test")) -> list[dict]:
    """Single-speaker turns without overlap, redaction or unclear speech, cut from the four recordings."""
    idx = out / "index.json"
    if idx.exists():
        return json.loads(idx.read_text())
    import numpy as np
    import soundfile as sf

    src = DRIVE / "raw/uyghur_english_family_conv"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(src / "transcripts.zip") as z:
        for n in (1, 2, 3, 4):
            pcm = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(src / f"Conversation{n}.mp3"), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                capture_output=True, check=True).stdout
            a = np.frombuffer(pcm, np.int16)
            root = ET.fromstring(z.read(f"transcripts/Conversation{n}_transcript_final.eaf"))
            ts = {t.get("TIME_SLOT_ID"): int(t.get("TIME_VALUE", -1)) / 1000 for t in root.iter("TIME_SLOT")}
            iu = sorted(
                (ts[x.get("TIME_SLOT_REF1")], ts[x.get("TIME_SLOT_REF2")], t.get("TIER_ID")[8], (x.findtext("ANNOTATION_VALUE") or "").strip())
                for t in root.iter("TIER") if t.get("TIER_ID").startswith("SPEAKER") for x in t.iter("ALIGNABLE_ANNOTATION"))
            turns, cur = [], None
            for s, e, sp, txt in iu:
                bad = not txt or "[" in txt or "xxx" in txt or any(
                    y[2] != sp and min(e, y[1]) - max(s, y[0]) > 0.15 for y in iu if y[0] < e and y[1] > s)
                if cur and (bad or cur[2] != sp or s - cur[1] > 0.8 or e - cur[0] > 15):
                    turns.append(cur)
                    cur = None
                if not bad:
                    cur = [cur[0], e, sp, cur[3] + " " + txt] if cur else [s, e, sp, txt]
            if cur:
                turns.append(cur)
            for i, (s, e, sp, txt) in enumerate(t for t in turns if t[1] - t[0] >= 1.5):
                txt = re.sub(r"\.\.\.|…|[-«»]", " ", txt.replace("’", "'").replace("‘", "'"))
                wav = out / f"c{n}_{i:04d}.wav"
                sf.write(str(wav), a[int(max(0, s - 0.15) * 16000):int((e + 0.15) * 16000)], 16000, subtype="PCM_16")
                rows.append({"id": wav.stem, "wav": str(wav), "spk": f"conv{n}{sp}", "ref": uly_to_uey(normalize_legacy_uly_to_2008(txt))})
    idx.write_text(json.dumps(rows, ensure_ascii=False))
    return rows


def suites() -> dict[str, list[dict]]:
    paths = {
        "cv28_300": Path("/content/cv28_test_300.jsonl"),
        "cv28_unseen": Path("/content/cv28_unseen_400.jsonl"),
        "thuyg": Path("/content/thuyg20_test_300.jsonl"),
        "thuyg_noise": Path("/content/thuyg20_noise_300.jsonl"),
        "bedside": MAN / "cv28_bedside_test_300.jsonl.gz",
        "folk": MAN / "folk_test_400.jsonl.gz",
        "dict_words": MAN / "dict_test_500.jsonl.gz",
    }
    out = {k: read_manifest(p) for k, p in paths.items()}
    out["conversation"] = conversation_clips()
    return out


def clean(text: str, suite: str) -> str:
    t = strip_punct_for_eval(normalize_uey(text))
    return " ".join(w for w in t.split() if w not in FILLERS) if suite == "conversation" else t


def decode(job) -> list[tuple[str, str]]:
    from tinyasr_ffi import TinyAsrFFI

    tzf, items = job
    with TinyAsrFFI(LIB, tzf, VAD, threads=1) as f:
        return [(i, str(f.transcribe_full_context(w, lang="ug", beam=4).get("text") or "")) for i, w in items]


def score(pairs: list[tuple[str, str]]) -> dict:
    m = compute_cer_wer([r for r, _ in pairs], [h for _, h in pairs], strip_punct=True)
    return {
        "n": len(pairs), "cer": round(m["cer"], 4), "wer": round(m["wer"], 4),
        "D": int(m["char_deletions"]), "S": int(m["char_substitutions"]), "I": int(m["char_insertions"]),
        "empty": sum(not h.strip() for _, h in pairs), "exact": round(sum(r == h for r, h in pairs) / len(pairs), 4),
    }


def transcribe(tzf: Path, data: dict[str, list[dict]], workers: int) -> dict[str, str]:
    items = [(f"{s}|{r['id']}", r["wav"]) for s, rows in data.items() for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        return dict(h for part in ex.map(decode, [(str(tzf), items[i::workers * 4]) for i in range(workers * 4)]) for h in part)


def evaluate(hyp: dict[str, str], data: dict[str, list[dict]]) -> dict:
    res = {}
    for s, rows in data.items():
        pairs = [(r["spk"], clean(r["ref"], s), clean(hyp[f"{s}|{r['id']}"], s)) for r in rows]
        pairs = [p for p in pairs if p[1]]
        res[s] = score([(r, h) for _, r, h in pairs])
        each = [compute_cer_wer([r], [h], strip_punct=True) for _, r, h in pairs]
        res[s]["clips"] = [[int(m["char_edits"]), int(m["char_ref_total"])] for m in each]
        if s in ("folk", "conversation"):
            by = defaultdict(list)
            for sp, r, h in pairs:
                by[sp].append((r, h))
            res[s]["speakers"] = {sp: score(v) for sp, v in sorted(by.items())}
    return res


def surely_worse(new: list, base: list, rounds: int = 1000) -> bool:
    """Paired bootstrap over clips: in at least 97.5% of resamples the new model makes more character errors."""
    diff = [n[0] - b[0] for n, b in zip(new, base, strict=True)]
    rng = random.Random(0)
    return sum(sum(rng.choices(diff, k=len(diff))) > 0 for _ in range(rounds)) >= 0.975 * rounds


def regressions(new: dict, base: dict) -> list[str]:
    """Reasons ``new`` must not replace ``base``: a suite or FolkSpeech speaker that clearly got worse."""
    out = []
    for s, b in base.items():
        if s.startswith("_"):
            continue
        n = new[s]
        if n["cer"] > b["cer"] + max(0.003, 0.05 * b["cer"]) and surely_worse(n["clips"], b["clips"]):
            out.append(f"{s}: CER {b['cer']:.4f} -> {n['cer']:.4f}")
        if n["empty"] > b["empty"] + max(2, 0.01 * b["n"]):
            out.append(f"{s}: empty {b['empty']} -> {n['empty']}")
        if s == "folk":
            for sp, v in b["speakers"].items():
                if n["speakers"][sp]["cer"] > v["cer"] + 0.02:
                    out.append(f"folk {sp}: CER {v['cer']:.4f} -> {n['speakers'][sp]['cer']:.4f}")
    return out


def compare(models: list[str], out: Path, workers: int) -> dict:
    res = json.loads(out.read_text()) if out.exists() else {}
    data = None
    for m in models:
        if m not in res:
            data = data or suites()
            hp = out.parent / f"hyps_{m}.json"
            if not hp.exists():
                hp.parent.mkdir(parents=True, exist_ok=True)
                hp.write_text(json.dumps(transcribe(DRIVE / "export" / m / f"ug_{m}.tzf.gz", data, workers), ensure_ascii=False))
            res[m] = evaluate(json.loads(hp.read_text()), data)
            out.write_text(json.dumps(res, ensure_ascii=False))
        print(m, {s: (v["cer"], v["wer"], v["exact"], v["empty"]) for s, v in res[m].items()}, flush=True)
        print("   folk", {k: v["cer"] for k, v in res[m]["folk"]["speakers"].items()}, flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=DRIVE / "export/compare/compare.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    res = compare(a.models, a.out, a.workers)
    for m in a.models[1:]:
        print(f"{m} vs {a.models[0]}:", regressions(res[m], res[a.models[0]]) or "no regressions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
