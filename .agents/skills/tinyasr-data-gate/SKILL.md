---
name: tinyasr-data-gate
description: Mandatory checks before any new or changed speech dataset enters a tinyasr-uyghur training mix, and before a run moves past Stage A. Catches mislabelled or duplicated audio (the v2.0 FolkSpeech failure). Use when adding a corpus, editing build_*_data.py or launch_*.py, or when a model starts dropping or inventing text.
---

# TinyASR Data Gate

## Why this exists
`mustafakali/UyZh-FolkSpeech` ships 953 `S04` word files that are byte-for-byte copies of `S01` *sentence* recordings,
labelled with unrelated short phrases. v2.0 trained on them and learned to skip clauses: on folk `S01`, CER went
2.8% (v1.1) -> 46% (after Stage A) -> 19.7% (final). Overall CER on every other test set improved, so only the per-speaker
breakdown showed it. VAD, beam, loudness and QAT were all ruled out.

## Gate 1: files (before training, CPU only)
- Read the corpus's own manifest notes. FolkSpeech flagged the bad rows as `missing_file;used_alt_ref`.
- Hash every source file (sha256). Identical audio with different text: keep the label only if it is provably the true one,
  otherwise drop the whole group. `drop_conflicting_duplicate_audio()` in `scripts/build_v2_data.py` does this for
  FolkSpeech **only**; call it, or an equivalent, from every new corpus builder.
- No audio hash may be in both train and test. Disjoint IDs are not enough: 96 test recordings leaked this way in v2.0.
- Clean the test set too (22 of the 400 `folk_test_400` clips were mislabelled; 378 remain).

## Gate 2: labels (before training, a few minutes)
- Decode about 60 random clips per **speaker x clip type** (sentence, word, stitched, augmented) with the last good model
  (`beam=1`), and count clips whose CER against the label is over 40%.
- **Stop if more than 10% of any group disagrees**, and read the REF/HYP pairs. Bad group: 58/60. Normal groups: 0-2/60.
- Never average over groups. Mixed with good sentences, the bad word clips are easy to miss.

## Gate 3: model (after Stage A, before Stage B and QAT)
- Export the Stage A checkpoint and compare it with the last good model **per speaker**, with D / S / I counts and empty hyps.
- **Stop if any speaker's CER rises by more than 3 points, or deletions double.** Post-hoc quantization is fine here: v1.1's
  float soup scored 2.77% this way against 2.67% for its QAT export.

## If a model regresses
1. Split by speaker and by D / S / I before forming a theory.
2. Decode the worst speaker with each stage's checkpoint to find the stage that introduced it.
3. Run Gates 1 and 2 on the data that stage introduced.
4. Restart from the last clean checkpoint, not the poisoned one. Use a clean model as pseudo-label teacher as well.
5. If the new start never saw some good data the old one did, add that data back to the mix explicitly.

## Run it
`python3 scripts/data_gate.py --train <manifests> --test <manifests> --model-tzf <last good model> --libtinyasr ... --vad-onnx ...`
runs Gates 1 and 2 and exits 2 when blocked. On v2.0's FolkSpeech data it blocks only the `S04` word groups (29/30 and 22/22 bad).
Call it with `check=True` from every new `launch_*.py` between data prep and training. `launch_v2_1.py` was already running
when this was written, so it does not call it. Gate 3 is still manual.
