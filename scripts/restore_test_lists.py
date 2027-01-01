#!/usr/bin/env python3
"""Put the compare_models.py test lists back on a fresh Colab machine, and prove they match the saved scores.

First run: rebuilds them from the manifests and the clip ids in hyps_v2.2c.json, checks every clip's error count against
compare.json, then saves them to Drive data/test_lists. Later runs just copy them back.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

C, MAN = Path("/content"), Path("/content/manifests")
DRIVE = C / "drive/MyDrive/tinyasr-uyghur"
SAVED = DRIVE / "data/test_lists"
BED, BED_WAVS = MAN / "cv28_bedside_test_300.jsonl.gz", C / "audio_16k/cv28_bedside_test_300"
LISTS = {"cv28_300": ("cv28_test_300.jsonl", "cv28_test"), "cv28_unseen": ("cv28_unseen_400.jsonl", "cv28_test"),
         "thuyg": ("thuyg20_test_300.jsonl", "thuyg20_test"), "thuyg_noise": ("thuyg20_noise_300.jsonl", "thuyg20_test_noise")}


def lines(name: str) -> list[str]:
    return gzip.open(MAN / f"{name}.jsonl.gz", "rt", encoding="utf-8").read().splitlines()


def build_bedside() -> None:
    """Same steps and seed as build_v2_data.py; the rustle is as long as the clip, so its offset is always 0."""
    import numpy as np
    import soundfile as sf
    from build_v2_data import _apply_gain_db, _lpf_1st_order, _make_lhotse_cut, _make_rustle_noise, _write_jsonl_gz

    rng, rows, cuts = random.Random(42), [], [json.loads(x) for x in lines("cv28_test")]
    BED_WAVS.mkdir(parents=True, exist_ok=True)
    for i, cut in enumerate(cuts[:: max(1, len(cuts) // 300)][:300]):
        wav, _ = sf.read(cut["recording"]["sources"][0]["source"], dtype="float32")
        wav = _lpf_1st_order(wav, rng.uniform(2400.0, 3200.0))
        seg = _make_rustle_noise(len(wav), rng)
        snr = rng.uniform(6.0, 12.0)
        scale = float(np.sqrt(np.mean(wav**2) + 1e-9)) / (float(np.sqrt(np.mean(seg**2) + 1e-9)) * 10.0 ** (snr / 20.0) + 1e-9)
        wav = _apply_gain_db((wav + seg * scale).astype(np.float32), rng.uniform(-28.0, -22.0))
        out, sup = BED_WAVS / f"bedside_test_{i:04d}.wav", cut["supervisions"][0]
        sf.write(str(out), wav, 16000, subtype="PCM_16")
        rows.append(_make_lhotse_cut(f"{cut['id']}_bedside", out, len(wav) / 16000.0, sup["text"], speaker=sup.get("speaker", "spk")))
    _write_jsonl_gz(BED, rows)


def main() -> int:
    from compare_models import evaluate, suites, transcribe

    if (SAVED / "ok").exists():
        for f, _ in LISTS.values():
            shutil.copy2(SAVED / f, C / f)
        shutil.copy2(SAVED / BED.name, BED)
        with tarfile.open(SAVED / "bedside.tar") as tf:
            tf.extractall(BED_WAVS.parent, filter="data")
        print("TEST LISTS RESTORED")
        return 0

    hyp = json.loads((DRIVE / "export/compare/hyps_v2.2c.json").read_text())
    for suite, (out, src) in LISTS.items():
        want = {k.split("|", 1)[1] for k in hyp if k.startswith(suite + "|")}
        keep = [x for x in lines(src) if json.loads(x)["id"] in want]
        assert len(keep) == len(want), (suite, len(keep), len(want))
        (C / out).write_text("\n".join(keep) + "\n", encoding="utf-8")
    build_bedside()

    data, base, bad = suites(), json.loads((DRIVE / "export/compare/compare.json").read_text())["v2.2c"], []
    res = evaluate(hyp, data)
    for s in data:
        same = res[s]["clips"] == base[s]["clips"]
        print(f"  {s}: {len(data[s])} clips, scores and order {'match' if same else 'DIFFER'}", flush=True)
        bad += [] if same else [s]
    part = {s: r[::10] for s, r in data.items()}  # the audio too: decode one clip in ten again
    got = transcribe(DRIVE / "export/v2.2c/ug_v2.2c.tzf.gz", part, max(1, (os.cpu_count() or 2) // 3))
    for s in part:
        ks = [f"{s}|{r['id']}" for r in part[s]]
        n = sum(got[k] == hyp[k] for k in ks)
        print(f"  {s}: {n}/{len(ks)} transcripts identical", flush=True)
        bad += [] if n >= 0.95 * len(ks) else [s + " audio"]
    if bad:
        print("TEST LISTS FAILED", bad)
        return 3
    SAVED.mkdir(parents=True, exist_ok=True)
    for f, _ in LISTS.values():
        shutil.copy2(C / f, SAVED / f)
    shutil.copy2(BED, SAVED / BED.name)
    with tarfile.open(SAVED / "bedside.tar", "w") as tf:
        tf.add(BED_WAVS, arcname=BED_WAVS.name)
    (SAVED / "ok").write_text("ok\n")
    print("TEST LISTS RESTORED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
