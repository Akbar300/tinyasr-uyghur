#!/usr/bin/env python3
"""Do machine-labelled podcasts help? One run, compared with v2.2c.

v2.2c is the control: the same start, steps, learning rate and mix, conversations 1 and 3 included. This adds the clips
kept by label_podcasts.py at ``POD_WEIGHT``. Result: export/compare/podcast_ab.json, judged on conversations 2 and 4.

  python3 scripts/launch_podcast_ab.py            # start detached, log in /content/podcast_ab_pipeline.log
  python3 scripts/launch_podcast_ab.py --worker   # foreground
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from launch_conv_ab import add_source, build_conv_mix, train_and_compare  # noqa: E402

NAME, POD_WEIGHT = "v2.3p", 0.10
DATA = Path("/content/drive/MyDrive/tinyasr-uyghur/data/podcast_v1")
LOG = Path("/content/podcast_ab_pipeline.log")


def without(cuts: list[dict], rejected: set[str]) -> list[dict]:
    return [c for c in cuts if c["id"] not in rejected]


def main() -> int:
    if "--worker" not in sys.argv:
        with open(LOG, "a") as fh:
            p = subprocess.Popen([sys.executable, __file__, "--worker"], stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, cwd=str(REPO))
        print("started", p.pid)
        return 0

    from launch_v2_1 import _run_cmd
    from launch_v2_2 import MAN

    with gzip.open(DATA / "podcast_train.jsonl.gz", "rt") as fh:
        cuts = [json.loads(line) for line in fh]
    rej = DATA / "rejected.json"  # clip ids the user's spot check turned down
    cuts = without(cuts, set(json.loads(rej.read_text())) if rej.exists() else set())
    missing = [c["id"] for c in cuts if not Path(c["recording"]["sources"][0]["source"]).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} podcast wavs are missing; unpack podcast_v1.tar into /content/audio_16k")
    man = MAN / "podcast_train.jsonl.gz"
    with gzip.open(man, "wt") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cuts)
    _run_cmd(["python3", "scripts/data_gate.py", "--train", man, "--test", MAN / "cv28_dev.jsonl.gz", MAN / "cv28_test.jsonl.gz",
              MAN / "folk_test_400.jsonl.gz", MAN / "dict_test_500.jsonl.gz", "--out-json", DATA / "gate1.json"], cwd=str(REPO))

    conv_mix, _ = build_conv_mix()
    mix = MAN / "mix_podcast_ab.json"
    mix.write_text(json.dumps(add_source(json.loads(conv_mix.read_text()), str(man), POD_WEIGHT), indent=2))
    train_and_compare(NAME, "v2.2c", mix, "ug_zap_v23p_qat", "podcast_ab.json",
                      {"podcast_clips": len(cuts), "podcast_hours": round(sum(c["duration"] for c in cuts) / 3600, 2)})
    print("PODCAST AB COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
