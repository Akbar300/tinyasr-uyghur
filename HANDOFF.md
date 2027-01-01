# `tinyasr-uyghur` — Current Status & Agent Handoff (`2026-12-31 20:45 EST`)

> **This section supersedes everything below it where they disagree.** Also read `.agents/skills/tinyasr-data-gate/SKILL.md`.

## 0. Status tonight
- **v2.0: done, not promoted.** Better than v1.1 on every set except folk, where it skips clauses (clean 378-clip folk set: 8.09% CER vs 4.35%).
  Cause: FolkSpeech ships 953 `S04` word files that are copies of `S01` sentences with wrong labels. Not caused by attenuation, VAD, beam or QAT.
  It is on `anatil.app/asr-test.html` as a labelled preview; **v1.1 is the default**.
- **WASM:** all 4 `v21_ffi` builds are on R2 and in `export/wasm/`. MT is 2.7x faster than relaxed ST in Node on Colab.
- **v2.1: relaunched 20:28 EST** (PID 624132, `/content/v2_1_pipeline.log`), in data prep at the time of writing. It starts from the **v1.1** soup with
  v1.1 as teacher 3, drops the bad clips, and adds back the 12k `cv28_other_and_conv` clips. Labels are copied to
  `data/v2_1_partial/` every 2 min; the full prep goes to `data/v2_1/` before training; checkpoints go to `exp/ug_zap_v21_*`.
- **Watchdogs (local, zero tokens):** an `AUTO_STOP=0` watchdog pings every 8 min. `~/Library/Logs/tinyasr/arm_autostop.sh` starts the
  `AUTO_STOP=1` one when training starts, or after about 30 min of the job being dead. See `~/Library/Logs/tinyasr/arm.log`.

## 0.1 When `export/ALL_DONE_V2_1.ok` exists
1. Compare `export/v2.1/eval_v2.1_*` with v1.1 and v2.0, **per folk speaker** and with D/S/I and empty hyps. v2.1's folk set has 378 clips, so
   rescore the v1.1 and v2.0 hyps on those same IDs.
2. Promote only if: folk `S01` CER is near v1.1's 2.67% (v2.0: 19.70%), no speaker is more than 3 points worse than v1.1, `cv28_test_300` CER <= 2.45% and
   Punct F1 >= 88.5%, `thuyg20_noise_300` CER <= 19.5% (v2.0 reached 12.57%), and the 60 s ambient check emits 0 characters.
3. Test the live page in a real browser with a microphone, not only with files, then put v2.1 first in `MODELS`.

## 0.2 If v2.1 failed
- Crash in prep: read the log copy in `data/v2_1_partial/`. Crash in training: rerun `scripts/launch_v2_1.py` on a new L4; it resumes from `exp/`.
- Labelling needs CUDA 12 libraries, which the script installs in a private folder. Blank teacher output now aborts the run.

## 0.3 Open items
- `asr-test.html`: Mic Boost also enables `echoCancellation`, which probably removes sound played by the same computer (YouTube). Not changed yet.
- Turn data gates 2 and 3 into code that blocks training before starting v3.0.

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
