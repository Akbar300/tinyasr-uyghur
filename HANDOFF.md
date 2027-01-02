# `tinyasr-uyghur` — Current Status & Agent Handoff (`2027-01-01 22:28 EST`)

> Goal, history and decisions in plain words: [STATUS.md](STATUS.md). Update both when a run ends.

> **This section supersedes everything below it where they disagree.** Also read `.agents/skills/tinyasr-data-gate/SKILL.md`.

## 0. Status
- **v2.2e (v2.2c + end-of-turn head, with 1.6 s capped WASM) is the default** on `anatil.app/asr-test.html`; v2.2c, v2.2, v2.1, v1.1, v2.0 and v1.0 stay selectable.
  Tested on the live page in Chrome with files and a simulated microphone. Not yet tested by a person speaking.
- All models were scored on the same clips by `scripts/compare_models.py` (stripped CER %, Drive `export/compare/compare.json`):

| suite | v1.1 | v2.0 | v2.1 | v2.2 | v2.2 - v2.1, 95% interval |
|---|---|---|---|---|---|
| cv28_300 | 2.65 | 1.88 | 1.69 | 1.62 | -0.29 to +0.15 |
| cv28_unseen | 2.33 | 2.05 | 1.78 | 1.55 | -0.39 to -0.05 |
| thuyg | 3.40 | 3.08 | 2.78 | 2.52 | -0.44 to -0.09 |
| thuyg_noise | 14.88 | 12.57 | 11.56 | 11.42 | -0.64 to +0.36 |
| bedside | 5.49 | 3.16 | 3.41 | 3.18 | -0.51 to +0.03 |
| folk | 4.35 | 8.09 | 2.76 | 2.52 | -0.41 to -0.06 |
| dict_words | 18.26 | 14.38 | 14.08 | 3.73 | -12.05 to -8.73 |
| conversation (all 4) | 18.39 | 18.14 | 16.51 | 15.89 | -0.95 to -0.28 |

- **dict_words caveat:** train and test words are different, but all seem to come from the same one speaker. Other voices may gain less.

## 0.1 Conversation A/B: done, it helps (`v2.2c`, published)
- `scripts/launch_conv_ab.py` repeated v2.2's QAT stage with conversations 1 and 3 (424 clips, 48.7 min) at 6% of the mix.
- Held-out conversations 2 and 4 (163 clips): CER 25.6% -> 22.1%, 95% interval of the change -4.4 to -2.6 points; WER 55.0% -> 49.2%.
  No regressions on the other 7 suites; ambient check passed.
- **The `conversation` figure for v2.2c in `compare.json` (8.95%) includes its training clips. Do not quote it.**
- Model: Drive `export/v2.2c/ug_v2.2c.tzf.gz`, sha1 `a845c2ffabf8079a51a053287793ab78536b6ffd`. 
  The user confirmed on 2027-01-01 that the speakers are OK with a public model. R2: `asr/ug-v2.2c.tzf.gz`, sha256 `84265c6f...e4fba7c6`.

## 0.2 Podcast A/B: done, no clear gain (`v2.3p`, not published)
- Result (`export/compare/podcast_ab.json`): held-out conversations 2 and 4 changed by -0.25 points, 95% interval -0.83 to +0.27.
  Other suites level; `dict_words` 3.75% -> 4.01% (interval includes 0). Ambient check passed.
- The logged regression (`conversation` 8.95% -> 9.78%) includes conversations 1 and 3, which both models trained on. Do not read it as real.
- `scripts/launch_podcast_round2.py` (v2.3p relabels the left-out clips) is written and unit-tested but was not run, because round 1 did not help.
- Timing on an L4: setup 24 min, training 20 min, comparison 5 min.

### How the podcasts were labelled
- Audio: Drive `raw/podcasts/` (24 UyCast, 2 UYUL files). The user confirmed on 2027-01-01 that the owners agreed to training a public model. Trained on once, in v2.3p (not published).
- Labels (`scripts/label_podcasts.py`, output in Drive `data/podcast_v1/`): 1,057 of 4,407 clips kept (3.10 of 13.4 h). Rule: v2.2 and UyCode Whisper differ by at most 5%, v2.2's text is the label. Estimated label error 4.2%, from only 73 calibration clips.
- Spot check of 20 clips: "mostly all good", relayed through another session, no per-clip answers, so there is no `rejected.json`.
- To set up a fresh L4: `scripts/setup_colab_label.sh`, then `scripts/setup_colab_train.sh` (unpacks data, restores the test lists from Drive `data/test_lists/`, uses the decoder pinned to dkaraush/tinyasr `c2e03f2`), then `python3 scripts/launch_podcast_ab.py`. Publish v2.3p only if it beats v2.2c on conversations 2+4 with no regressions.
- Plan: several models label the audio; keep clips where they agree, with the threshold set on conversations 1 and 3 using v2.2 (not a model
  trained on them); data gate; the user checks about 20 clips; then an A/B like the one above.
- The setup scripts do not unpack the podcast audio: extract `data/podcast_v1/podcast_v1.tar` into `/content/audio_16k` first.
- Both teachers are MIT on their model cards: UyCode/whisper-large-v3-turbo-uyghur and ElgekAI/W2V-BERT-2.0-Uyghur-UAS.
- The L4 session has ended. A new one needs the user to approve Drive access in the browser (`colab drivemount`).

## 0.25 End-of-turn head: 1.6 s cap verified (`v2.2e`, `scripts/eou_head.py`)
- Original 3 s fallback (`export/compare/eou_head.json`): cv28_test 1.72 -> 0.60 s (81% under 0.8 s, 19% over 2.5 s); conversations 2 and 4 1.72 -> 3.08 s (28% under 0.8 s, 71% over 2.5 s).
- **1.6 s cap verified (`web/dkaraush_tinyasr_eou_cap16.patch`, Drive `export/compare/eou_head_cap16.json`):**
  - `cv28_test` (300 clips): median **1.72 -> 0.60 s**, p90 **1.76 -> 1.72 s**, under 0.8 s **0.0% -> 81.0%**, over 2.5 s **0.3% -> 0.0%**, sentences/clip `1.04 -> 1.06`.
  - `conversation_2_4` (163 clips): median **1.72 -> 1.68 s**, p90 **1.80 -> 1.80 s**, under 0.8 s **0.6% -> 27.6%**, over 2.5 s **8.0% -> 7.4%**, sentences/clip `1.025 -> 1.074`.
  - No regressions on the eight offline suites (`compare.json`). Model sha1 `39a59f47...adc`, Drive `export/v2.2e/`.
- All 4 WASM binaries (`tinyasr.wasm`, `tinyasr-relaxed.wasm`, `tinyasr-mt.wasm`, `tinyasr-mt-relaxed.wasm`) with `v21_ffi.patch` + `eou_cap16.patch` and `ug-v2.2e.tzf.gz` (`sha256: a1a2dcff...556e`) are uploaded to R2 (`media.anatil.app/asr/`), with `?v=cap16` cache busting in `anatil-studio/asr-test.html`. `tinyasr-cpu` stopped cleanly.
- The whole run took 48 min on an L4.
- Without a head the engine ends a sentence after 1.6 s of silence; with one, after 0.48 s on a yes and 3 s on a no (not 0.28 s, as older plans say).
- `patch` adds a C call that returns the head's exact inputs; `run` builds examples, trains, attaches the head to v2.2c's file without
  touching its tensors, then measures the live wait and all suites. Result: Drive `export/compare/eou_head.json`.
- Checked locally: the engine and PyTorch give the same probability to 5 decimals, and a head that always says yes cuts the measured wait from about 1.7 s to 0.6 s.
- Publish only if the wait drops, sentences are not split more often, and there are no regressions.

## 0.3 Traps found tonight
- **GPU memory:** one long clip pads its whole batch (17 clips padded to 26.7 s = 454 s, over `MAX_DUR=320`). `v5-max-dur` is now 18.
- `--v5-distill` checkpoints pickle the teacher, so checkpoint prep needs the recipe dir on `PYTHONPATH` (fixed in `colab_train_runner.py`).
- Stage end steps must be multiples of `--save-every`, or the soup finds too few checkpoints.
- `pgrep -f name` inside a `colab exec` shell command matches that command itself; anchor the pattern.
- Fake-microphone tests in Chrome need `--disable-features=AudioServiceSandbox`, or the page records silence.
- One long `colab exec` blocks every later one. Start long work detached, with its output in a file.
- Closing the Mac's lid or restarting it kills the local watchdog; the Colab job itself keeps running for a while.

## 0.4 Open items
- ~~`asr-test.html`: Mic Boost also enables `echoCancellation`, which probably removes sound played by the same computer.~~ **Fixed** in `anatil-studio/asr-test.html` (`echoCancellation: false` when Mic Boost is on; keeps `noiseSuppression` + `autoGainControl`).
- ~~Data gate 2 flags 23 of 100 dictionary training words, scored with v1.1, which is weak on single words. Re-run it with v2.2.~~ **Done (`Drive/data/v2_2/gate2_dict_v2_2.json`):** PASSED (`blocked: false`, 0 conflicts, 0 leaks) — `dict_train` **3/100** flagged, `dict_test_500` **1/100** flagged; all 4 flagged examples are close phonetic/loanword misses, confirming the dictionary labels are clean.

---

# Earlier handoff (`2026-12-31 15:38 EST`)

> **For Claude Code / any fresh coding agent:** Read this file + [AGENTS.md](AGENTS.md) + [.agents/skills/tinyasr-colab-training/SKILL.md](.agents/skills/tinyasr-colab-training/SKILL.md) + [docs/ARCHITECTURE_V2_AND_BEYOND.md](docs/ARCHITECTURE_V2_AND_BEYOND.md). You have 100% of the verified project state here—zero guessing required.

---

## 1. Current Verified State

### Repositories & Commits
- **Main repo:** `/Users/akbar/Desktop/tinyasr-uyghur` → `https://github.com/Akbar300/tinyasr-uyghur` (`main`, `cbcf3ab` + this `HANDOFF.md`).
  - Local tests: `.venv/bin/pytest -q` → **`108 passed`** (`0` failures).
  - Hard rule (`AGENTS.md`): **NEVER** download `.safetensors`, `.tzf.gz`, `.pt`, or raw audio archives locally on this Intel Mac (`x86_64`, no Homebrew).
- **Web demo repo:** `/Users/akbar/Desktop/anatil-studio` → `https://github.com/Akbar300/anatil-studio` (`main`, pulled to **`002933e`**, `asr-test.html` rebuilt through **`59fc5b8`** — do NOT overwrite `asr-test.html`, run `git pull` first and only add `v2.0` to its model list).
  - **Unlisted live demo:** **`https://anatil.app/asr-test.html`** (`<meta name="robots" content="noindex, nofollow">`, zero edits to `index.html`, `games.html`, `build/`, `content/`, or `src/`).
  - Features live right now: `v1.1` & `v1.0` model selector, IndexedDB local model caching, live voice visualizer, Mic Boost (AGC + NS), default Beam 4, editable ContextGraph hotwords + Ana Til Vocabulary Preset, optional Smart Numbers/ITN toggle, `COOP: same-origin` + `COEP: credentialless` scoped strictly to `/asr-test.html` in `vercel.json` (ready for `tinyasr-mt*.wasm` with automatic ST fallback).
  - **R2 assets (`r2:anatil-assets/asr/` → `https://media.anatil.app/asr/`):**
    - `ug-v1.1.tzf.gz` (`35.78 MB`), `ug-v1.0.tzf.gz` (`35.78 MB`), `silero_vad.onnx.gz` (`1.94 MB`), `tinyasr.wasm` (`881 KB`), `tinyasr-relaxed.wasm` (`876 KB`).
    - Local `rclone` remote `r2:` is already configured and verified.
  - **GitHub Releases & Hugging Face:** Nothing published yet (models currently live on Google Drive + Cloudflare R2 only).

### Verified `v1.0` vs `v1.1` Benchmarks (2 CPU threads, `libtinyasr.so`)
| Test Set | `v1.0` Punct CER | `v1.1` Norm CER | `v1.1` Punct CER | `v1.1` Norm WER | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `cv28_test_300` (`beam=4`) | 3.22% | **2.65%** | 3.32% | **9.56%** | Punct F1 **88.58%**, RTF `0.151` |
| `cv28_test_30` (`streaming_320ms`) | 3.47% | **2.42%** | **2.96%** | **9.09%** | Punct F1 **88.70%** |
| `thuyg20_test_300` (`beam=4`) | 3.43% | 3.40% | 4.79% | 12.84% | Refs unpunctuated |
| `thuyg20_noise_300` (`beam=4`) | 21.63% | **14.88%** | **16.27%** | **31.97%** | **−5.36% CER** vs `v1.0` |
| `cv28_bedside_test_300` (`beam=4`) | — | 5.49% | 6.14% | 15.69% | `v1.1` baseline (`1/300` empty) |
| `folk_test_400` (`beam=4`) | — | 8.66% | 10.78% | 19.76% | `v1.1` baseline (proverbs/idioms) |

### Active Colab Run (`v2.0` on `NVIDIA L4`)
- **Session:** `tinyasr-gpu` (`NVIDIA L4`, `23 GB` VRAM, `12 vCPUs`, `52 GiB` RAM, `253 GB` SSD, Drive mounted at `/content/drive/MyDrive/tinyasr-uyghur`, `~129 CU` remaining at `2.73 CU/hr`).
- **Profile:** `MAX_DUR=1000`, `use-bf16=1`, `zap-compile-enc=1`, `num-workers=4`, `EVAL_THREADS=4`.
- **Progress (`15:37 EST`):** `build_v2_data.py` finished FolkSpeech (`7,720` clips) + CV28 `other` & `conv_overflow` (`12,000` cuts), now running 120h bedside synthesis (Stage 3/4), then skips already-saved `v1.1` baselines and auto-resumes Stage 1 GPU training from **`exp/ug_zap_v20_s1/checkpoint-27500.pt`** (`27,500 → 29,500` S1 → `29,500 → 31,000` S2 → Soup → `31,000 → 32,200` QAT → Dual-VAD export `ug_v2.0.tzf.gz` + `ug_v2.0_vad50.tzf.gz` → 5-dataset FFI eval → `export/ALL_DONE_V2_0.ok`).
- **Watchdog:** Running locally under `caffeinate -di` (`scripts/watch_tinyasr.sh tinyasr-gpu`, log: `tinyasr_watch.log`) with a hard **60s local macOS Python wall-clock timeout** around `colab exec` so hung websockets can never freeze it. Auto-stops the L4 VM when `v2_0_pipeline_bg.py` exits.

---

## 2. Exact Next Actions (In Order)

### Step A — Close Out `v2.0` (Once `tinyasr_watch.log` Shows Finished / Stopped)
1. Check `export/v2.0/eval_v2.0_*.{json,md}` on Drive vs `export/v1.1/eval_v1.1_*.{json,md}`.
2. **Watch for the known `v2.0` Stage B soup caveat:** `launch_v2_0.py` averaged `checkpoint-29500.pt` (pre-Stage-B `s1_final`) into `soup_fp32.pt`. If `cv28_test_300` Punct F1 drops `< 87.0%`, re-soup `{30500, 31000}` + 15-min QAT.
3. Run two quick 3-min post-export checks before promoting:
   - `ug_v2.0_vad50.tzf.gz` on `thuyg20_noise_300` (compare vs `0.22/0.14` VAD)
   - 60s pure-ambient non-speech hallucination check (`0` emitted chars)
4. **Upgrade live web app (`anatil.app/asr-test.html`):**
   - On Colab (with Rust nightly + `rust-src` + `wasm32-unknown-unknown`), apply `web/dkaraush_tinyasr_v21_ffi.patch` to `dkaraush/tinyasr`, run `bash web/build.sh` to build `tinyasr.wasm`, `tinyasr-relaxed.wasm`, `tinyasr-mt.wasm`, and `tinyasr-mt-relaxed.wasm`.
   - Upload `ug-v2.0.tzf.gz` + the 4 WASM files to `r2:anatil-assets/asr/` (`rclone copyto ... r2:anatil-assets/asr/...`, never storing `.tzf.gz` in the `tinyasr-uyghur` git repo).
   - Add `ug-v2.0.tzf.gz` to `MODELS` in `anatil-studio/asr-test.html` and push.

### Step B — Launch `v2.1` (`~3.5 hrs` on Colab L4 — Already Coded & Tested in `cbcf3ab`!)
Everything is already written and unit-tested (`108/108` pytest passing):
- **`scripts/build_v2_1_data.py`:** Downloads OpenSLR SLR22 `data_thuyg20_sre.tar.gz` (`Apache-2.0`, `>20h`, `353` speakers, 10–30s turns) + mines untapped CV28 rare-BPE overflow (`CC0-1.0`, `~35–45h`), strictly speaker-disjoint, triple-teacher consensus (`UyCode Whisper MIT` + `ElgekAI OmniASR-CTC-300M+KenLM Apache-2.0` + `tinyasr v2.0`, `CER <= 5%`), absolute target-dBFS (`[-38, -14] dBFS`), 15% high-pitch (`+2..+4.5 st`) aug for child/high-pitch robustness, and **persists all prepared WAV tar shards + manifests + `v2_1_prep_done.ok` to `MyDrive/tinyasr-uyghur/data/v2_1/`**.
- **`scripts/launch_v2_1.py`:** Dynamic L4/T4 `RUNTIME_CFG`, `--v5-distill 1 --v5-distill-langs ug`, `--save-every 250` **cooldown-tail-only Stage B soup**, INT4 QAT, `streaming_320ms --beam 4`, 60s ambient hallucination gate (`0` chars), `export/ALL_DONE_V2_1.ok`.
- **Optional `v2.1` P3:** Train & export tiny ~150 KB `eou_head` (cuts live turn-commit latency `1.6s → 0.28s`).
- **Promotion Gates:** `cv28_test_300` CER `<= 2.45%`, Punct F1 `>= 88.5%`; `streaming_320ms` (`beam=4`) CER `<= 2.75%`; `folk_test_400` `>= 10%` rel CER drop vs `v2.0`; `-25 dBFS` bedside CER `<= 4.5%`; `thuyg20_noise_300` CER `<= 19.5%`; 60s non-speech `= 0` chars.

### Step C — `v3.0` & Public Release (See `docs/ARCHITECTURE_V2_AND_BEYOND.md`)
1. Fine-tune `facebook/omniASR-CTC-1B-v2` (`Apache-2.0`) super-teacher on ~530h verified `UEY` → triple-teacher label **200–400h** of license-verified, LID-gated `CC-BY` spontaneous Uyghur podcasts/interviews/talks.
2. Train 2-block **`en,ug`** (`vocab=2080`, `first_block_all=1`, `V5_MIXED_SPLIT=1`) Zapformer v10 c6 (~36.2 MiB) for native inline English tech terms (`ChatGPT`, `Wi-Fi`, `Python`) + export `tinylid.bin.gz` with `"ug"`.
3. Publish final `ug.tzf.gz` + eval card to **Hugging Face** (`Apache-2.0`) and **GitHub Releases** on `Akbar300/tinyasr-uyghur`.

---

## 3. Verified Non-Negotiables / Traps to Avoid
- **Do NOT train the acoustic encoder on Ana Til Studio TTS clips** (use `ContextGraph` hotwords via `tinyasr_session_set_phrases` instead — zero acoustic drift).
- **Verified absent / non-commercial / leaky corpora (never ingest):** `google/fleurs` (NO `ug`), `facebook/omnilingual-asr-corpus` (NO `uig`), `VoxLingua107` (NO `ug`), `CV Spontaneous` (`0h ug`), `espnet/yodas3` (dropped `ug000`), `anke01/uyghur-whisper-finetune` (exact `UyZh-FolkSpeech` duplicate that leaks `folk_test_400`), `M2ASR` (academic DUA only), `facebook/mms-1b-all` (`CC-BY-NC-4.0`).
- **Never default `anatil.app` to `"auto"` LID** (`tinylid.bin.gz` lacks `"ug"` and routes Uyghur to `uz`/`kk`). Always pin `lang="ug"`.
- **Always persist prepared data shards to Drive** before GPU training (`SKILL.md` Section 5).
