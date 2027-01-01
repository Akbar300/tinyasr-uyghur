#!/usr/bin/env python3
"""Label podcast speech with three models and keep the clips where they agree.

The agreement rule is set on conversations 1 and 3, which have human transcripts: the loosest rule whose labels stay
under ``MAX_LABEL_CER``. Labels come from v2.2, not v2.2c, because v2.2c trained on those conversations.
Every stage is saved to Drive data/podcast_v1 and skipped on a re-run. Ends with label_done.ok. Nothing is trained here.

  python3 scripts/label_podcasts.py            # start detached, log in /content/podcast_label.log
  python3 scripts/label_podcasts.py --worker   # foreground
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from uyghur_script.metrics import compute_cer_wer  # noqa: E402

SR = 16000
DRIVE = Path("/content/drive/MyDrive/tinyasr-uyghur")
OUT = DRIVE / "data/podcast_v1"
WAVS = Path("/content/audio_16k/podcast_v1")
LOG = Path("/content/podcast_label.log")
WHISPER, W2V = "UyCode/whisper-large-v3-turbo-uyghur", "ElgekAI/W2V-BERT-2.0-Uyghur-UAS"
TAGGER = "MIT/ast-finetuned-audioset-10-10-0.4593"
MODELS = ("v2.2", "whisper", "w2v")
CAL_CONVS = ("conv1", "conv3")
MAX_LABEL_CER, MIN_CAL_CLIPS = 0.05, 40
MIN_S, MAX_S, JOIN_GAP = 2.0, 15.0, 0.5  # the trainer drops clips over 18 s


def join_speech(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Join VAD spans across short pauses into clips of MIN_S to MAX_S seconds."""
    out: list[list[float]] = []
    for s, e in spans:
        if out and s - out[-1][1] <= JOIN_GAP and e - out[-1][0] <= MAX_S:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if MIN_S <= e - s <= MAX_S]


def distance(a: str, b: str) -> float:
    """Letter edits between two transcripts as a share of the longer one; 1.0 if either is empty."""
    if not a.strip() or not b.strip():
        return 1.0
    m = compute_cer_wer([a], [b], strip_punct=True)
    return m["char_edits"] / max(len(a), len(b))


def agreement(h: dict[str, str]) -> dict[str, float]:
    """Disagreement scores for one clip (lower is better): each pair, and the worst pair of all three."""
    d = {f"{a}+{b}": distance(h[a], h[b]) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]}
    return {**d, "all": max(d.values())}


def choose_rule(rows: list[dict], max_cer: float = MAX_LABEL_CER, min_clips: int = MIN_CAL_CLIPS) -> tuple[dict | None, list[dict]]:
    """Loosest (rule, threshold, label model) whose kept calibration clips have label CER <= max_cer.

    rows: {"score": {rule: disagreement}, "err": {model: letter edits}, "n": reference letters}
    """
    table = []
    for rule in rows[0]["score"]:
        for t in (0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4):
            kept = [r for r in rows if r["score"][rule] <= t]
            letters = sum(r["n"] for r in kept)
            if len(kept) < min_clips:
                continue
            for m in MODELS:
                if rule == "all" or m in rule.split("+"):
                    table.append({"rule": rule, "max": t, "label": m, "clips": len(kept), "letters": letters,
                                  "share": round(letters / sum(r["n"] for r in rows), 3),
                                  "cer": round(sum(r["err"][m] for r in kept) / letters, 4)})
    ok = [x for x in table if x["cer"] <= max_cer]
    return (max(ok, key=lambda x: (x["letters"], -x["cer"])) if ok else None), table


def plausible(text: str, seconds: float) -> bool:
    """Uyghur script only, at least 3 words, and a human speaking rate."""
    letters = len(re.sub(r"[\W_]", "", text))
    return not re.search(r"[^\W\d_؀-ۿ]|\d", text) and len(text.split()) >= 3 and 5 <= letters / seconds <= 25


def cut(cid: str, wav: str, seconds: float, text: str, speaker: str) -> dict:
    sup = {"id": cid, "recording_id": cid, "start": 0.0, "duration": seconds, "channel": 0, "text": text,
           "language": "ug", "speaker": speaker}
    return {"id": cid, "start": 0.0, "duration": seconds, "channel": 0, "supervisions": [sup], "type": "MonoCut",
            "recording": {"id": cid, "sources": [{"type": "file", "channels": [0], "source": wav}], "sampling_rate": SR,
                          "num_samples": round(seconds * SR), "duration": seconds, "channel_ids": [0]}}


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def segment() -> list[dict]:
    """Cut every episode at its pauses. The wavs also go to Drive as one tar."""
    idx, tar = OUT / "clips.json", OUT / "podcast_v1.tar"
    if idx.exists():
        if not WAVS.exists():
            with tarfile.open(tar) as tf:
                tf.extractall(WAVS.parent, filter="data")
        return json.loads(idx.read_text())
    import numpy as np
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    vad, rows, total = load_silero_vad(), [], 0.0
    WAVS.mkdir(parents=True, exist_ok=True)
    for ep in sorted(p for p in (DRIVE / "raw/podcasts").glob("*/*") if p.suffix in (".mp3", ".m4a")):
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(ep), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(pcm, np.int16)
        ts = get_speech_timestamps(torch.from_numpy(a.astype(np.float32) / 32768), vad, sampling_rate=SR,
                                   min_silence_duration_ms=250, max_speech_duration_s=MAX_S - 0.5)
        clips = join_speech([(t["start"] / SR, t["end"] / SR) for t in ts])
        for i, (s, e) in enumerate(clips):
            x = a[int(max(0, s - 0.15) * SR):int((e + 0.15) * SR)]
            wav = WAVS / f"{ep.stem}_{i:04d}.wav"
            sf.write(str(wav), x, SR, subtype="PCM_16")
            rows.append({"id": wav.stem, "wav": str(wav), "ep": ep.stem, "start": round(s, 2), "dur": len(x) / SR})
        total += len(a) / SR
        print(f"  {ep.stem}: {len(a) / SR / 60:.0f} min, {len(clips)} clips", flush=True)
    print(f"  total {total / 3600:.1f} h -> {sum(r['dur'] for r in rows) / 3600:.1f} h in {len(rows)} clips", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar, "w") as tf:
        tf.add(WAVS, arcname=WAVS.name)
    save(idx, rows)
    return rows


def run_batches(rows: list[dict], size: int, fn) -> dict:
    """fn(list of float32 arrays) -> list of results, longest clips first so a memory problem shows at once."""
    import soundfile as sf

    order, out = sorted(rows, key=lambda r: -r["dur"]), {}
    for i in range(0, len(order), size):
        part = order[i:i + size]
        out.update(zip((r["id"] for r in part), fn([sf.read(r["wav"], dtype="float32")[0] for r in part]), strict=True))
        if i // size % 50 == 0:
            print(f"    {i + len(part)}/{len(order)}", flush=True)
    return out


def whisper_labels(rows: list[dict]) -> dict[str, str]:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(WHISPER)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, dtype=torch.bfloat16).cuda().eval()

    def fn(xs):
        b = proc.feature_extractor(xs, sampling_rate=SR, return_attention_mask=True, return_tensors="pt")
        with torch.inference_mode():
            ids = model.generate(input_features=b.input_features.to("cuda", torch.bfloat16), attention_mask=b.attention_mask.cuda(),
                                 language="ug", task="transcribe", num_beams=3, do_sample=False, max_new_tokens=300)
        return [t.strip() for t in proc.tokenizer.batch_decode(ids, skip_special_tokens=True)]

    return run_batches(rows, 16, fn)


def w2v_labels(rows: list[dict]) -> dict[str, str]:
    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    proc = Wav2Vec2BertProcessor.from_pretrained(W2V)
    model = Wav2Vec2BertForCTC.from_pretrained(W2V, dtype=torch.bfloat16).cuda().eval()

    def fn(xs):
        b = proc(xs, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.inference_mode():
            ids = model(input_features=b["input_features"].to("cuda", torch.bfloat16),
                        attention_mask=b["attention_mask"].cuda()).logits.argmax(-1)
        return [t.strip() for t in proc.batch_decode(ids.cpu())]

    return run_batches(rows, 16, fn)


def music_scores(rows: list[dict]) -> dict[str, float]:
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    fx = ASTFeatureExtractor.from_pretrained(TAGGER)
    model = ASTForAudioClassification.from_pretrained(TAGGER).cuda().eval()
    k = model.config.label2id["Music"]

    def fn(xs):
        with torch.inference_mode():
            return model(fx(xs, sampling_rate=SR, return_tensors="pt").input_values.cuda()).logits.sigmoid()[:, k].tolist()

    return run_batches(rows, 16, fn)


def main() -> int:
    if "--worker" not in sys.argv:
        with open(LOG, "a") as fh:
            p = subprocess.Popen([sys.executable, __file__, "--worker"], stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, cwd=str(REPO))
        print("started", p.pid)
        return 0

    from compare_models import clean, conversation_clips, transcribe

    print("[label 1/4] cut the episodes at pauses", flush=True)
    pods = segment()
    import soundfile as sf

    cal = [{**r, "dur": sf.info(r["wav"]).duration} for r in conversation_clips() if r["spk"].startswith(CAL_CONVS)]
    rows = cal + pods

    print(f"[label 2/4] {len(rows)} clips through three models", flush=True)

    def cached(name: str, fn) -> dict:
        f = OUT / f"hyp_{name}.json"
        if not f.exists():
            save(f, fn())
        print(f"  {name} done", flush=True)
        return json.loads(f.read_text())

    def ours() -> dict[str, str]:
        h = transcribe(DRIVE / "export/v2.2/ug_v2.2.tzf.gz", {"p": rows}, max(1, (os.cpu_count() or 2) - 2))
        return {k.split("|", 1)[1]: v for k, v in h.items()}

    hyp: dict[str, dict] = {}
    with ThreadPoolExecutor(1) as ex:  # v2.2 runs on the CPU while the GPU does the other two
        job = ex.submit(cached, "v2.2", ours)
        hyp["whisper"] = cached("whisper", lambda: whisper_labels(rows))
        hyp["w2v"] = cached("w2v", lambda: w2v_labels(rows))
        music = cached("music", lambda: music_scores(pods))
        hyp["v2.2"] = job.result()

    print("[label 3/4] set the agreement rule on conversations 1 and 3", flush=True)
    scored = []
    for r in cal:
        ref, h = clean(r["ref"], "conversation"), {m: clean(hyp[m][r["id"]], "conversation") for m in MODELS}
        if ref:
            err = {m: compute_cer_wer([ref], [h[m]], strip_punct=True) for m in MODELS}
            scored.append({"score": agreement(h), "err": {m: int(v["char_edits"]) for m, v in err.items()},
                           "n": int(err["v2.2"]["char_ref_total"])})
    letters = sum(r["n"] for r in scored)
    alone = {m: round(sum(r["err"][m] for r in scored) / letters, 4) for m in MODELS}
    rule, table = choose_rule(scored)
    save(OUT / "calibration.json", {"clips": len(scored), "cer_alone": alone, "rule": rule, "table": table})
    print("  alone", alone, "\n  rule", rule, flush=True)
    if rule is None:
        print("LABEL STOPPED: no rule keeps the label CER under the limit; see calibration.json", flush=True)
        return 2

    print("[label 4/4] keep the podcast clips that pass", flush=True)
    cuts, drop = [], {"disagree": 0, "music": 0, "implausible": 0}
    for r in pods:
        text = " ".join(hyp[rule["label"]][r["id"]].split())
        if agreement({m: clean(hyp[m][r["id"]], "conversation") for m in MODELS})[rule["rule"]] > rule["max"]:
            drop["disagree"] += 1
        elif music[r["id"]] > 0.5:
            drop["music"] += 1
        elif not plausible(text, r["dur"]):
            drop["implausible"] += 1
        else:
            cuts.append(cut(f"pod-{r['id']}", r["wav"], r["dur"], text, r["ep"]))
    random.Random(0).shuffle(cuts)
    with gzip.open(OUT / "podcast_train.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cuts)
    print(f"  kept {len(cuts)} of {len(pods)} clips, {sum(c['duration'] for c in cuts) / 3600:.2f} h; dropped {drop}", flush=True)

    spot = random.Random(1).sample(cuts, min(20, len(cuts)))
    (OUT / "spotcheck").mkdir(exist_ok=True)
    for i, c in enumerate(spot, 1):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", c["recording"]["sources"][0]["source"], "-b:a", "48k",
                        str(OUT / f"spotcheck/{i:02d}.mp3")], check=True)
    save(OUT / "spotcheck/list.json", [{"n": i, "id": c["id"], "text": c["supervisions"][0]["text"]} for i, c in enumerate(spot, 1)])
    (OUT / "label_done.ok").write_text("done\n")
    print("LABEL COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
