#!/usr/bin/env python3
"""Podcast round 2: let v2.3p listen again to the clips round 1 left out, then train and compare with v2.3p.

Round 1's clips and labels stay as they are. A left-out clip is added, with v2.3p's text, if v2.3p and Whisper differ by at
most 5%, or all three models by at most 10%. Those limits gave 4.2% and 4.5% label error on conversations 1 and 3 with v2.2.
They cannot be measured again with v2.3p, which trained on those conversations, so the real error may differ.
Whisper and W2V transcripts are reused from data/podcast_v1. Results: data/podcast_v2, export/compare/podcast_round2.json.

  python3 scripts/launch_podcast_round2.py            # foreground
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from label_podcasts import cut, distance, plausible, save  # noqa: E402

TEACHER, NAME = "v2.3p", "v2.3b"
PAIR_MAX, ALL_MAX, MIN_NEW_H = 0.05, 0.10, 0.75  # under 45 new minutes a training run would show nothing


def accept(ours: str, whisper: str, w2v: str) -> bool:
    """All three texts already cleaned the same way."""
    ow = distance(ours, whisper)
    return ow <= PAIR_MAX or max(ow, distance(ours, w2v), distance(whisper, w2v)) <= ALL_MAX


def main() -> int:
    from compare_models import DRIVE, clean, transcribe
    from launch_conv_ab import add_source, build_conv_mix, train_and_compare
    from launch_podcast_ab import POD_WEIGHT
    from launch_v2_1 import _run_cmd
    from launch_v2_2 import MAN

    v1, v2 = DRIVE / "data/podcast_v1", DRIVE / "data/podcast_v2"
    pods = json.loads((v1 / "clips.json").read_text())
    whisper, w2v, music = (json.loads((v1 / f"hyp_{n}.json").read_text()) for n in ("whisper", "w2v", "music"))
    with gzip.open(v1 / "podcast_train.jsonl.gz", "rt") as fh:
        old = [json.loads(line) for line in fh]
    have = {c["id"] for c in old}
    left = [r for r in pods if f"pod-{r['id']}" not in have and music[r["id"]] <= 0.5]

    print(f"[round2 1/3] {TEACHER} transcribes {len(left)} left-out clips", flush=True)
    f = v2 / f"hyp_{TEACHER}.json"
    if not f.exists():
        h = transcribe(DRIVE / f"export/{TEACHER}/ug_{TEACHER}.tzf.gz", {"p": left}, max(1, (os.cpu_count() or 2) - 2))
        save(f, {k.split("|", 1)[1]: v for k, v in h.items()})
    ours = json.loads(f.read_text())

    print("[round2 2/3] keep the clips that pass", flush=True)
    new = []
    for r in left:
        text = " ".join(ours[r["id"]].split())
        texts = [clean(h[r["id"]], "conversation") for h in (ours, whisper, w2v)]
        if accept(*texts) and plausible(text, r["dur"]):
            new.append(cut(f"pod-{r['id']}", r["wav"], r["dur"], text, r["ep"]))
    hours = [round(sum(c["duration"] for c in x) / 3600, 2) for x in (old, new)]
    print(f"  added {len(new)} clips, {hours[1]} h, to {len(old)} clips, {hours[0]} h", flush=True)
    save(v2 / "summary.json", {"old_clips": len(old), "old_hours": hours[0], "new_clips": len(new), "new_hours": hours[1]})
    if hours[1] < MIN_NEW_H:
        print("ROUND2 STOPPED: too little new speech to be worth a training run", flush=True)
        return 0
    man = MAN / "podcast_train_r2.jsonl.gz"
    for path in (man, v2 / "podcast_train.jsonl.gz"):
        with gzip.open(path, "wt") as fh:
            fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in old + new)
    _run_cmd(["python3", "scripts/data_gate.py", "--train", man, "--test", MAN / "cv28_dev.jsonl.gz", MAN / "cv28_test.jsonl.gz",
              MAN / "folk_test_400.jsonl.gz", MAN / "dict_test_500.jsonl.gz", "--out-json", v2 / "gate1.json"], cwd=str(REPO))

    print("[round2 3/3] train and compare", flush=True)
    conv_mix, _ = build_conv_mix()
    mix = MAN / "mix_podcast_r2.json"
    mix.write_text(json.dumps(add_source(json.loads(conv_mix.read_text()), str(man), POD_WEIGHT), indent=2))
    train_and_compare(NAME, TEACHER, mix, "ug_zap_v23b_qat", "podcast_round2.json",
                      {"podcast_clips": len(old) + len(new), "podcast_hours": round(sum(hours), 2)})
    print("PODCAST ROUND2 COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
