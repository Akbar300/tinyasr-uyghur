#!/usr/bin/env python3
"""Does training on family conversations 1 and 3 help? One run, compared with v2.2.

v2.2's QAT stage is the control: this repeats it (same soup, steps, learning rate, other sources) with the conversations
mixed in at ``CONV_WEIGHT``. Conversations 2 and 4 stay test-only. Result: export/compare/conv_ab.json.

  python3 scripts/launch_conv_ab.py            # start detached, log in /content/conv_ab_pipeline.log
  python3 scripts/launch_conv_ab.py --worker   # foreground
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NAME = "v2.2c"
CONV_WEIGHT = 0.06
TRAIN_CONVS, TEST_CONVS = ("conv1", "conv3"), ("conv2", "conv4")
MAX_CER = 0.5  # worse than this against v2.2 means a wrong cut or a turn of laughter and fillers
LOG = Path("/content/conv_ab_pipeline.log")


def usable(ref: str, cer: float) -> bool:
    """Uyghur script only (the transcripts hold some pinyin) and roughly what v2.2 hears."""
    return bool(ref.strip()) and cer <= MAX_CER and not re.search(r"[^\W\d_؀-ۿ]|\d", ref)


def add_source(mix: dict[str, float], path: str, weight: float) -> dict[str, float]:
    """Give ``path`` a share of ``weight`` and keep the proportions of everything else."""
    tot = sum(mix.values())
    return {**{p: round(w / tot * (1 - weight), 6) for p, w in mix.items()}, path: weight}


def paired_diff(new: list, base: list, rounds: int = 2000) -> tuple[float, float, float]:
    """CER difference (new - base) and its 95% bootstrap interval over clips; items are [edits, reference length]."""
    rng, n = random.Random(0), len(base)

    def diff(ix) -> float:
        return sum(new[i][0] - base[i][0] for i in ix) / max(1, sum(base[i][1] for i in ix))

    d = sorted(diff([rng.randrange(n) for _ in range(n)]) for _ in range(rounds))
    return diff(range(n)), d[int(0.025 * rounds)], d[int(0.975 * rounds) - 1]


def main() -> int:
    if "--worker" not in sys.argv:
        with open(LOG, "a") as fh:
            p = subprocess.Popen([sys.executable, __file__, "--worker"], stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, cwd=str(REPO))
        print("started", p.pid)
        return 0

    import soundfile as sf
    from compare_models import LIB, VAD, clean, compare, conversation_clips, regressions
    from launch_v2_1 import _run_cmd, run_ambient_hallucination_check, write_runtime_gpu_config
    from launch_v2_2 import EXP, EXPORT, MAN, STEPS
    from uyghur_script.metrics import compute_cer_wer

    hyp = json.loads((EXPORT / "compare/hyps_v2.2.json").read_text())
    clips, cuts = conversation_clips(), []
    for r in clips:
        if not r["spk"].startswith(TRAIN_CONVS):
            continue
        ref, got = clean(r["ref"], "conversation"), clean(hyp[f"conversation|{r['id']}"], "conversation")
        if not ref or not usable(r["ref"], compute_cer_wer([ref], [got], strip_punct=True)["cer"]):
            continue
        info, cid = sf.info(r["wav"]), f"conv-{r['id']}"
        sup = {"id": cid, "recording_id": cid, "start": 0.0, "duration": info.duration, "channel": 0,
               "text": " ".join(r["ref"].split()), "language": "ug", "speaker": r["spk"]}
        cuts.append({"id": cid, "start": 0.0, "duration": info.duration, "channel": 0, "supervisions": [sup],
                     "recording": {"id": cid, "sources": [{"type": "file", "channels": [0], "source": r["wav"]}],
                                   "sampling_rate": info.samplerate, "num_samples": info.frames,
                                   "duration": info.duration, "channel_ids": [0]}, "type": "MonoCut"})
    man, mix = MAN / "conv_train.jsonl.gz", MAN / "mix_conv_ab.json"
    with gzip.open(man, "wt") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cuts)
    mix.write_text(json.dumps(add_source(json.loads((MAN / "mix_v2_2_s2.json").read_text()), str(man), CONV_WEIGHT), indent=2))
    print(f"[conv 1/3] {len(cuts)} clips, {sum(c['duration'] for c in cuts) / 60:.1f} min from {TRAIN_CONVS}", flush=True)

    cfg = Path("/content/zapformer_ug_runtime.json")
    _, max_dur = write_runtime_gpu_config(REPO / "configs/zapformer_ug_c6.json", cfg)
    start, end, exp = STEPS[2], STEPS[3], EXP / "ug_zap_v22c_qat"
    print("[conv 2/3] INT4 QAT with the conversations", flush=True)
    _run_cmd(["python3", "scripts/colab_train_runner.py", "--tinyasr-train-dir", "/content/TinyASR/train",
              "--icefall-root", "/content/icefall", "--config", cfg, "--exp-dir", exp,
              "--init-ckpt", EXP / "ug_zap_v22_s2/soup_fp32.pt", "--tok-dir", "/content/tok_ug", "--mix", mix,
              "--dev", MAN / "cv28_dev.jsonl.gz", "--langs", "ug", "--start-step", start, "--end-step", end,
              "--cooldown", 1000, "--lr-scale", "0.08", "--max-duration", max_dur, "--save-every", 300,
              "--qat", "--bpe-dropout", "0.0"], cwd=str(REPO))
    tzf = EXPORT / NAME / f"ug_{NAME}.tzf.gz"
    tzf.parent.mkdir(parents=True, exist_ok=True)
    ckpt = exp / "epoch-1.pt"
    _run_cmd(["python3", "scripts/export_ug_tzf.py", "--tinyasr-train-dir", "/content/TinyASR/train",
              "--checkpoint", ckpt if ckpt.exists() else exp / f"checkpoint-{end}.pt", "--tok-dir", "/content/tok_ug",
              "--output", tzf, "--vad-on", "0.24", "--vad-off", "0.15"], cwd=str(REPO))

    print("[conv 3/3] compare", flush=True)
    amb = run_ambient_hallucination_check(Path(LIB), tzf, Path(VAD), tzf.parent / "eval_ambient_60s.json", threads=4)
    res = compare(["v2.2", NAME], EXPORT / "compare/compare.json", max(1, (os.cpu_count() or 2) - 2))
    new, base = res[NAME], res["v2.2"]
    # evaluate() leaves out clips whose reference is only fillers, so do the same to line the speakers up
    spk = [r["spk"] for r in clips if clean(r["ref"], "conversation")]
    held = [i for i, s in enumerate(spk) if s.startswith(TEST_CONVS)]
    pick = lambda m: [m["conversation"]["clips"][i] for i in held]  # noqa: E731
    assert len(spk) == len(base["conversation"]["clips"])
    out = {"train_clips": len(cuts), "test_clips": len(held), "held_out_conversation": paired_diff(pick(new), pick(base)),
           "suites": {s: paired_diff(new[s]["clips"], base[s]["clips"]) for s in base if s != "conversation"},
           "regressions": regressions(new, base), "ambient_passed": amb["passed"]}
    (EXPORT / "compare/conv_ab.json").write_text(json.dumps(out, indent=2))
    print("RESULT", json.dumps(out), flush=True)
    print("CONV AB COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
