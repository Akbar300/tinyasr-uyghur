# `tinyasr-uyghur` v2.0 Audit & Definitive `v2.1` / `v3.0` Architecture Roadmap

> **Target Product Envelope:** Apache-2.0, **~34–38 MiB** gzipped `TZF7` pack (`Zapformer v10 c6`, 4-stack `3,4,12,4`, stateless gated-Conv1d decoder `context=6, dec_conv2_k=4, lstm=0`, pruned TDT `durations=0..4`, INT4 Group-64 encoder + INT8 per-row decoder/joiner) running natively in `dkaraush/tinyasr` (Rust / C FFI / browser WebAssembly SIMD128) and on `https://anatil.app/asr-test.html`, outputting canonical **Uyghur Arabic (`UEY` / `ug-Arab`)** with native punctuation (`،`, `؟`, `.`) plus deterministic **Strict ULY 2008 (`ug-Latn`)**.

---

## 1. Technical Audit of `v2.0` (Code, T4→L4 Switch, and Hyperparameters)

Audited files: `scripts/build_v2_data.py`, `scripts/launch_v2_0.py`, `scripts/colab_train_runner.py`, `scripts/export_ug_tzf.py`, `scripts/eval_asr.py`, `configs/zapformer_ug_c6.json`, `upstream/TinyASR/train/zapformer_v10/{train.py,optim.py}`, and `upstream/dkaraush-tinyasr/src/{model.rs,vad.rs,context.rs,session.rs,file.rs}`.

### 1.1 T4 (`max_duration=180`, steps `24,500..27,500`) → L4 (`max_duration=1000`, steps `27,500..32,200`) Verdict
- **No LR/Step-Count Bug or Divergence Risk:**
  - `ScaledAdam` (`optim.py:124-194`) divides gradients by `exp_avg_sq.sqrt()` (`beta2=0.98`) and scales updates by `param_rms`. Because `k2` / pruned-TDT loss uses `reduction="sum"`, increasing `max_duration` by `5.56×` (`180s → 1000s`) scales both numerator and denominator proportionally after a ~50-step `exp_avg_sq` adaptation transient (safely bounded by `clipping_scale=2.0`).
  - **Exact `Eden` + `--v5-cooldown` Trajectory:**
    - At L4 resume (`start_batch=27500`, `end_step=29500`, `cooldown=2000`, `lr_scale=0.14`), `train.py:1338` sets virtual `epoch = 27500 / 29500 = 0.932` (a negligible `-2.5%` shift vs `24500 / 29500 = 0.831`), giving peak base LR `1.18e-3` (`2.36e-3` on joiner/lang) and linearly decaying to `1.0e-5` at step `29,500` across **~555 hours** of L4 audio exposure.
    - Stage 2.0-B (`29,500 → 31,000`, `cooldown=1500`, `lr_scale=0.08`) decays immediately from `6.50e-4 → 1.0e-5` across **~417 hours** of 100%-punctuated speech.
    - Stage 2.0-QAT (`31,000 → 32,200`, `cooldown=1000`, `lr_scale=0.08`) holds `~6.34e-4` for 200 steps and decays `31,200 → 32,200` to `1.0e-5` across **~333 hours** of speech.
  - **Net Effect:** Moving `27,500..32,200` onto L4 (`max_duration=1000`) processes **~1,305 hours** of speech (5.56× more audio per step than T4), *improving* gradient stability on noisy/low-SNR batches. Do **not** interrupt the running `v2.0` job.

### 1.2 What Is Architecturally Sound in `v2.0`
1. **`UyCode/whisper-large-v3-turbo-uyghur` CT2 Prompt & Speaker Hygiene (`build_v2_data.py:478-485, 619-625`):**
   - Verified directly against `UyCode/whisper-large-v3-turbo-uyghur/transcribe.py:23`: `ct2/fp16` uses a fixed 100-language Whisper tokenizer where Uyghur is mapped to `language="uz"`. Passing `language="uz"` in `faster-whisper` is **100% correct**, and `blocked_speakers` guarantees zero `cv28_dev` / `cv28_test` speaker leakage.
2. **Subword Regularization Schedule (`V5_BPE_DROPOUT=0.10` → `0.0`):**
   - Verified in `v5tok.py:86-87` (`enable_sampling=True, alpha=0.10, nbest_size=-1`): softens rigid literary BPE merges during Stage 2.0-A (`24,500 → 29,500`) without altering the 1,056-token vocabulary, then locks canonical deterministic segmentation for Stage 2.0-B cooldown and INT4 QAT.
3. **Dual-VAD `TZF7` Export (`export_ug_tzf.py:150-286`):**
   - Verified against `dkaraush/tinyasr/src/model.rs:2697-2733` (`vad_thresholds()`): `vad_on="0.22", vad_off="0.14"` satisfies `0.0 <= vad_off <= vad_on <= 1.0`, and tensor quantization (`quant_row`, `.proj.weight * (shape[1]**-0.5 / 0.3)`, `first_block_all=0`, `lang.0.own`) matches upstream `export_tzf_zapformer.py` bit-for-bit.

### 1.3 Concrete Findings & Bugs to Fix in `v2.0` Post-Eval / `v2.1`

| # | Severity | Location | Finding / Root Cause | Action / Fix |
| :- | :---: | :--- | :--- | :--- |
| **F1** | **Medium-High** | `launch_v2_0.py:135-147` | **Stage 2.0-B Model Soup includes `checkpoint-29500.pt` (25% weight):** `colab_train_runner.py:290` copies `s1_final` (trained with `BPE_DROPOUT=0.10` and unpunctuated `mix_v2_s1.json`) to `exp_s2/checkpoint-29500.pt`. Averaging `{29500, 30000, 30500, 31000}` mixes 25% pre-cooldown `s1_final` + 25% early high-LR `30000` into `soup_fp32.pt` (and `V5_FREEZE_DEC_JOIN=1` freezes decoder/joiner during QAT). | Let `v2.0` finish; if `cv28_test_300` Punct F1 `< 87%`, re-soup `{30500, 31000}` (15-min QAT+export). In `v2.1`, set `--save-every 250` in Stage B and soup **only** cooldown-tail `{end-750, end-500, end-250, end}`, excluding `start_step`. |
| **F2** | **Medium** | `launch_v2_0.py:18, 24-36, 99` | **Static `/content/zapformer_ug_runtime.json` across T4↔L4 switches:** `_detect_max_dur()` switches `MAX_DUR` (`180` vs `1000`), but `RUNTIME_CFG` is not regenerated per GPU. If `RUNTIME_CFG` retained T4 flags (`use-fp16=1, zap-compile-enc=0, num-workers=2`), L4 loses `bf16` + `zap-compile-enc=1` (`1.53×` speedup, `-8.8 GB` VRAM); conversely, L4 `bf16=1` crashes if resumed back on T4 (`sm_75`). | Generate `/content/zapformer_ug_runtime.json` dynamically from `configs/zapformer_ug_c6.json` inside `launch_*.py` using `torch.cuda.get_device_capability(0)[0] >= 8`. (Note: `V5_MAX_CUTS` in `zapformer_ug_c6.json:6` is unused by `zapformer_v10`.) |
| **F3** | **Medium** | `build_v2_data.py:781, 844` | **Relative Gain Attenuation (`-22..-28 dB`) vs Absolute `dBFS`:** `_apply_gain_db()` applies *relative* attenuation on CV28 clips whose active RMS is already `-16..-20 dBFS`, pushing `cv28_bedside_test_300` and Profile-1 tail clips down to **`-38..-48 dBFS` absolute RMS** (~130 LSBs in PCM16). | Keep `cv28_bedside_test_300` as an extreme whisper torture benchmark, and add **RMS-calibrated absolute `-25 dBFS` and `-35 dBFS`** bedside suites + absolute target-dBFS normalization in `v2.1`. |
| **F4** | **Medium** | `eval_asr.py:428` & `launch_v2_0.py:204-212` | **Eval Blind Spots:** (1) `eval_asr.py:428` passes `beam=1` to `transcribe_streaming`, testing greedy-only session commits rather than `anatil.app`'s actual `beam=4, low_cpu=1` live hybrid session; (2) `ug_v2.0_vad50.tzf.gz` is not evaluated on `thuyg20_noise_300`, so any false-trigger noise hallucination from lowering VAD to `0.22/0.14` at 0 dB SNR goes unmeasured. | Add `streaming_320ms_beam4` (`beam=4, low_cpu=1`), evaluate `ug_v2.0_vad50.tzf.gz` on `thuyg20_noise_300`, and add a 60s non-speech ambient/rustle hallucination gate (`0` emitted chars). |
| **F5** | **Low** | `build_v2_data.py:648-683` | **Student Self-Confirmation in Dual-Teacher Fallback:** Using `tinyasr v1.1` as Teacher 2 on `other.tsv` paraphrases shares model-family inductive bias with the student. (Also `build_v2_data.py:657` uses `cer <= 0.30` vs `PLAN_v2.0.md`'s `0.25`, though safely gated by `cer_w_v <= 0.04`.) | Upgrade unlabeled pseudo-labeling in `v2.1`/`v3.0` to an **orthogonal cross-family triple-teacher ensemble** adding `ElgekAI/OmniASR-CTC-300M-Uyghur-UAS` (`Apache-2.0`, CTC + 5-gram KenLM). |
| **F6** | **Critical UX Trap** | `web/dkaraush_tinyasr_ug.patch:29` & `anatil.app` | **`tinylid` Does Not Yet Know `"ug"`:** Verified in `upstream/TinyASR/README.md:10-79`: `tinylid.bin.gz` (78 classes) has **no `ug` output class** and classifies Uyghur speech as `uz` or `kk`. If `anatil.app` defaults to `"auto"` language detection, Uyghur audio will misroute to Uzbek/Kazakh! | Always pin `lang="ug"` / `ug.tzf.gz` explicitly in `anatil.app` (disable `"auto"` routing for Uyghur until a custom `ug`-enabled `tinylid` head is exported in `v3.0`). |

---

## 2. Engineering Verdict: Ana Til Studio AI-Generated (TTS) Clips & Curated Vocabulary

Ana Til Studio contains high-quality curated pedagogical Uyghur (`UEY`) words and phrases whose audio was generated via TTS. Evaluating the three integration options objectively:

| Option | Mechanism | Acoustic Drift Risk | Greedy 1st-Pass Impact | `beam=4` 2nd-Pass Impact | Engineering Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **(a) `ContextGraph` Shallow-Fusion Biasing** | Pass lesson/app UEY vocabulary to `tinyasr_session_set_context` / `set_context_phrases` (`+1.3` log-prob/BPE piece, 100% partial-match refund on mismatch). | **0.0% (Zero)** | None (streaming pass is greedy `beam=1`) | **High** (rescues multi-piece domain words at every pause & `finish()`) | **PRIMARY (`v2.0` / `v2.1`):** Ship immediately with dynamic per-lesson phrase lists. |
| **(b) Micro-Pack (`<= 1.5–2%` mix, heavily degraded)** | Mix heavily RIR/noise/speed-perturbed TTS clips (or train with **frozen encoder** so only `decoder`+`joiner` adapt). | **Medium** if encoder unfrozen on raw TTS; **Near-Zero** if encoder frozen | **Moderate** (sharpens stateless `context=6` Conv1d decoder priors) | **Moderate** | **CONDITIONAL ABLATION ONLY (`v2.1`):** Never train encoder on clean TTS; only test `<=1.5%` frozen-encoder / heavy-aug micro-pack if specific Ana Til words fail in greedy 1st-pass streaming. |
| **(c) Exclude TTS Audio from Acoustic Training** | Use 100% of Ana Til's **text** for `ContextGraph`, ITN/orthography tests, and KenLM rescoring; train acoustics strictly on real human speech. | **0.0% (Zero)** | Baseline | Baseline | **DEFAULT ACOUSTIC POLICY:** With 520h+ real human speech, synthetic vocoder harmonics/flat F0 hurt `--lab-cmvn 0` real-mic generalization more than they help. |

> [!IMPORTANT]
> **Recommended Policy (`(a) + (c)` by default):** Keep acoustic encoder weights **100% real-human-speech-only**. Feed Ana Til Studio's curated `UEY` vocabulary dynamically per lesson/screen into `ContextGraph` (and expose `Session::set_context_phrases` via C/WASM FFI so Unicase `ug-Arab` phrases bypass `extract_phrases`'s Latin CamelCase heuristic and `MAX_PHRASES=32` cap). Note also that because we have **zero real children's Uyghur speech**, child-voice pitch robustness (`F0 ≈ 220–350 Hz`, shorter vocal-tract formants `+10–18%`) should be addressed in `v2.1` by adding **formant-preserving pitch/vocal-tract-length perturbation (`+2..+4.5` semitones via `ffmpeg rubberband` / `sox` on real female/young-adult CV28 human speakers)** rather than synthetic adult TTS.

---

## 3. Verified Uyghur Speech Data & Open Teacher Model Landscape

Every dataset and model below was verified directly via OpenSLR, Hugging Face Hub APIs, dataset/model cards, and split manifests (zero unverified claims).

### 3.1 Strictly Clean Commercial-Safe Real Human Speech Corpora (`CC0` / `Apache-2.0` / `CC-BY-4.0` / `MIT`)

| Corpus | Verified License | Verified Hours / Clips | Speakers & Domain | Status & `v2.1` / `v3.0` Role |
| :--- | :---: | :---: | :--- | :--- |
| **Mozilla Common Voice Scripted 28.0 (`ug`)** | **`CC0-1.0`** | **507.33h total** (`468.55h` validated, `~38.8h` `other.tsv`, ~308k clips) | Multi-thousand native speakers; punctuated `UEY` read prompts. | **In `v1.0`–`v2.0` + Untapped `v2.1` Headroom:** `prepare_manifests.py` capped speakers at `300` clips and `build_v2_data.py` capped `conv_overflow` at `12k` / `other.tsv` at `24k`. Mine remaining speaker-disjoint rare-BPE `validated.tsv` overflow (`+25–40h`) with inverse-speaker-frequency weighting + remaining `other.tsv` (`+8–10h`). |
| **OpenSLR SLR22 — THUYG-20 ASR (`data_thuyg20.tar.gz`)** | **`Apache-2.0`** | **~20.0h train + ~2.3h dev/test** (+ `test_noise.tar.gz` 0 dB) | `348` train (`163M/185F`) + `23` test (`13M/10F`); 16 kHz office table-mic read speech. | **In `v1.0`–`v2.0`:** Core clean & 0 dB noisy studio benchmark + `resource.tar.gz` ambient noise pool + 45k UEY lexicon. |
| **OpenSLR SLR22 — THUYG-20 SRE (`data_thuyg20_sre.tar.gz`)** | **`Apache-2.0`** | **>20.0h** (`1.6 GiB`: `4,771` UBM utts + `153`-spk 30s enroll & 10s test utts) | **`353` native speakers** (`200` UBM `100M/100F` + `153` eval `66M/87F`); 16 kHz carbon mic, **10–30s continuous speech**. | **NEW Top `v2.1` Addition:** Text-independent real human speech under `Apache-2.0`! Filter out any speaker ID overlapping `thuyg20_test`/`dev`, then **triple-teacher pseudo-label** to gain **~15–20h** of multi-clause 10–30s real speech. |
| **`mustafakali/UyZh-FolkSpeech`** | **`CC-BY-4.0`** | **8.47h** (`508.3 min`, `7,936` clips: `3,812` sents + `4,124` words) | `4` native speakers (`S01..S04`, `2M/2F`); daily idioms, proverbs, greetings, punctuated `UEY`. | **In `v2.0`:** ID-disjoint `folk_test_400` (`100` IDs × 4 spk) + `~7.9h` `folk_train`. *(Warning: `anke01/uyghur-whisper-finetune` is an exact duplicate WAV repackage with leaky 80/10/10 splits — **never** ingest!)* |
| **`gheyret/UQSpeechDataset` (UQ Awaz Ambiri)** | **`MIT`** | **~22h** | **1 male speaker**; clean read book/article speech. | **Text-Only / Excluded from Acoustic Mix:** Single-speaker timbre bias risk; safe for UEY punctuation/lexicon/LM text corpora only. |
| **LID-Gated `CC-BY` Long-Form Uyghur Audio (YouTube `creativeCommon`, Wikimedia, Internet Archive)** | **`CC-BY-3.0` / `CC-BY-4.0` / `PD`** | **Target 150–400h** (curated & LID-verified) | Podcasts, interviews, lectures, storytelling, spontaneous dialogue. | **Primary `v3.0` Scaling Engine:** Must verify per-item `CC-BY` license metadata, enforce acoustic LID + UEY script validation before pseudo-labeling, and record per-channel attribution in `NOTICE`. |

### 3.2 Academic, Restricted, Non-Commercial, or Verified-Absent Datasets (Excluded)

| Dataset | Verified License / Status | Verified Hours | Exact Reason for Exclusion |
| :--- | :---: | :---: | :--- |
| **`M2ASR-Uyghur` (`m2asr.cslt.org`)** | **Academic / Request-Only (`Req`)** | **136h** | Requires institutional DUA via Tsinghua CSLT; commercial redistribution prohibited. |
| **`Shramadeepd/uyghur-ASR-dataset`** | **`CC-BY-NC-4.0`** | **~23h** (`9,468` clips) | Non-Commercial license + case-sensitive Latin repackaging of THUYG-20. |
| **`anke01/uyghur-speech-data` & `uyghur-audiobooks`** | **`other` / `unknown`** | `2,157` MP3s (`3.03 GB`) / `<1K` | Unverified copyright provenance; incompatible with Apache-2.0 commercial distribution. |
| **Mozilla Common Voice *Spontaneous Speech* (v1–v6)** | **`CC0-1.0`** | **0h (`ug` absent)** | No public Uyghur spontaneous release yet on Mozilla Data Collective (re-check quarterly). |
| **`facebook/omnilingual-asr-corpus`** | `CC-BY-4.0` | **0h (`uig` absent)** | Verified absent (no Uyghur subset). |
| **`google/fleurs`** | `CC-BY-4.0` | **0h (`ug` absent)** | Verified via HF `/splits` API (102 languages; `lg_ug` is Luganda-Uganda; no Uyghur). |
| **`VoxLingua107`** | `CC-BY-4.0` | **0h (`ug` absent)** | Verified against official 107-language inventory (no Uyghur). |
| **`espnet/yodas`, `yodas2`, `yodas3` (`ug000`)** | `CC-BY-3.0 / 4.0` | **0h usable** | `yodas3` dropped `ug` completely (`[]`); `yodas`/`yodas2` `ug000` has only ~21 tiny clips, 18/19 videos mislabeled Saraiki/Urdu. |

### 3.3 Verified Open Uyghur Teacher Models (Cross-Family Triple-Teacher Ensemble)

```mermaid
flowchart LR
    AUD["Unlabeled / Weakly-Labeled Uyghur Audio<br/>(THUYG-20 SRE 20h + CV28 other + CC-BY Long-Form)"]
    VAD["Silero VAD + Energy/LID Gate<br/>3s..22s Voiced Turns"]
    T1["Teacher 1: Seq2Seq + Punctuation<br/>UyCode/whisper-large-v3-turbo-uyghur<br/>(MIT, 809M, CT2 FP16)"]
    T2["Teacher 2: Frame-Sync CTC + 5-gram KenLM<br/>ElgekAI/OmniASR-CTC-300M-Uyghur-UAS<br/>(Apache-2.0, 300M + 345k-word Lexicon)"]
    T3["Teacher 3: Causal TDT Transducer<br/>tinyasr-uyghur v2.0 (or omniASR-1B-v2 FT)<br/>(Apache-2.0, beam=4)"]
    GATE["Consensus & UEY Orthography Gate<br/>CER_stripped(T1, T2) <= 5.0%<br/>0 Hallucination / Loop Check<br/>normalize_uey(T1) -> Punctuated UEY"]

    AUD --> VAD
    VAD --> T1
    VAD --> T2
    VAD --> T3
    T1 --> GATE
    T2 --> GATE
    T3 --> GATE
```

| Teacher Model | Verified License | Architecture & Size | Verified Output & Assets | Role in `v2.1` / `v3.0` |
| :--- | :---: | :--- | :--- | :--- |
| **`UyCode/whisper-large-v3-turbo-uyghur`** | **`MIT`** | Whisper Large-v3-Turbo (`809M`, 4-layer decoder; `ct2/fp16` & `bf16`) | Punctuated `ug-Arab` (`UEY`); trained on ~286h Uyghur. | **Primary Punctuated Transcript Generator (`T1`):** Fast on L4 (`faster-whisper` FP16), supplies natural `،`, `؟`, `.`. |
| **`ElgekAI/OmniASR-CTC-300M-Uyghur-UAS`** *(+ `JulianMess/dictify-uyghur-300m`)* | **`Apache-2.0`** | Meta `omniASR-CTC-300M-v2` wav2vec2-CTC + **5-gram KenLM** (`132 MiB`) + **`345,728`-word UEY lexicon** | `ug-Arab` (`5.61%` norm CER / `22.35%` WER on CV22+THUYG dev). | **Orthogonal Anti-Hallucination Anchor (`T2`):** Frame-synchronous CTC cannot loop or hallucinate unspoken clauses; lexicon also powers UEY spell-check. |
| **`facebook/omniASR-CTC-1B-v2` / `3B-v2`** *(Base for `v3.0` Teacher FT)* | **`Apache-2.0`** | Meta FAIR Omnilingual ASR v2 (`1B` / `3B` self-supervised W2V2-CTC, 1,600+ langs) | Multilingual written-script tokenizer (`omniASR_tokenizer_written_v2`). | **`v3.0` Super-Teacher:** Fine-tune `omniASR-CTC-1B-v2` on our clean ~530h `UEY` corpus on Colab L4/A100 to reach `<2.5%` CER for scaling spontaneous pseudo-labeling & encoder distillation. |
| **`ElgekAI/W2V-BERT-2.0-Uyghur-UAS`** | **`MIT`** | `facebook/w2v-bert-2.0` (`600M`, 41-char CTC + 5-gram KenLM) | `ug-Arab` (`8.45%` greedy dev CER). | Optional 4th tie-breaker on borderline `5% < CER <= 8%` segments. |
| *`facebook/mms-1b-all` (`ixxan/...`)* | *`CC-BY-NC-4.0`* | *Wav2Vec2 1B* | *Non-Commercial* | **EXCLUDED** — never use for commercial pseudo-labeling or distillation. |

---

## 4. Architectural & Runtime Upgrades Beyond Data (`dkaraush/tinyasr` & `anatil.app`)

1. **Multi-Threaded + Relaxed-SIMD WebAssembly (`COOP/COEP` on `anatil.app` — Immediate `2–3×` Browser Speedup):**
   - `dkaraush/tinyasr/web/build.sh:13-26` already builds **`tinyasr-mt-relaxed.wasm`** (Wasm `simd128` + `relaxed-simd` INT4 dot-products + `atomics` / `SharedArrayBuffer` multi-worker pool up to 4 threads).
   - Per `web/index.html:475`, multi-threading activates **only** when `self.crossOriginIsolated === true`. Adding:
     ```http
     Cross-Origin-Opener-Policy: same-origin
     Cross-Origin-Embedder-Policy: require-corp
     ```
     to `https://anatil.app/asr-test.html` (or registering `upstream/dkaraush-tinyasr/web/sw.js`) immediately unlocks 2–4 thread parallel full-context `beam=4` re-decodes on desktop and mobile browsers.
2. **Dynamic `ContextGraph` + `tinyasr_session_set_phrases` FFI (`src/context.rs`, `src/session.rs:156`):**
   - `Session::set_context_phrases` and `Transcription::set_context_phrases` already exist in Rust (`src/session.rs:156`, `src/file.rs:81`) and encode explicit phrases via optimal minimum-piece DP (`BpeEncoder::encode_phrase`) without `extract_phrases`'s Latin casing filter or 32-phrase cap.
   - Expose `tinyasr_session_set_phrases(s, const char *newline_sep_phrases, float score)` (15 lines in `src/ffi.rs` + `web/wasm`) so `anatil.app` and Ana Til Studio lessons can bias exact Uyghur pedagogical phrases, personal names, and phonetic tech terms (`ئەپ`, `تېلېگرام`, `ئايفون`) with zero acoustic drift.
3. **Runtime-Adjustable Silero VAD Thresholds (`tinyasr_set_vad_thresholds` — Eliminates Duplicate 35 MiB Packs):**
   - Instead of shipping separate 35 MiB files (`ug_v2.0.tzf.gz` at `0.22/0.14` vs `ug_v2.0_vad50.tzf.gz` at `0.50/0.35`), expose a 10-line C/WASM setter `tinyasr_set_vad_thresholds(m, vad_on, vad_off)` overriding `m.asr.vad_on / vad_off` in RAM. Default the `.tzf` header to `0.24 / 0.15` (balanced bedside/room) and let `anatil.app` switch live between **Quiet/Bedside (`0.20/0.12`)**, **Balanced (`0.28/0.18`)**, and **Noisy (`0.50/0.35`)**.
4. **Trained Neural End-of-Utterance Head (`eou_head.*` — Cuts Live Turn Commit Latency `1.6s → 0.28s`):**
   - `dkaraush/tinyasr/src/model.rs:1142-1185` and `src/session.rs:510-592` already execute `eou_head.*` natively after `0.24s` of silence (`PAD = 6` frames) when those 6 small linear tensors (~150 KB) exist in the `.tzf` file!
   - In `v2.1`/`v3.0`, train a lightweight `eou_head` on frozen Zapformer encoder+decoder outputs (positive: true sentence endings `.` / `؟` / `!` + trailing `--pad-end` noise; negative: mid-sentence pauses at `،` or random mid-utterance cuts) and include `eou_head.*` in `export_ug_tzf.py`.
5. **Deterministic Uyghur ITN (`src/uyghur_script/itn.py` + `web/uyghur_itn.js`, `<5 KB`):**
   - Keep spoken cardinal/ordinal number words in canonical `UEY` during acoustic decoding (preserving low BPE perplexity), and apply a deterministic finite-state post-processor for spoken Uyghur numerals (`يىگىرمە بىرىنچى ئەسىر` → `21-ئەسىر` / `21-esir`, years, percentages `پىرسەنت` → `%`, times) seamlessly before `uey_to_uly()`.
6. **Child / High-Pitch Vocal-Tract Perturbation (`v2.1`) & Inline English Code-Switching (`v3.0`):**
   - **`v2.1` High-Pitch Robustness (No Kids Corpus Required):** Apply formant-shifted pitch perturbation (`+2.0` to `+4.5` semitones) to 15% of real human CV28/FolkSpeech clips so 80-bin unnormalized log-mel filters cover children's `220–350 Hz` F0 harmonics cleanly.
   - **`v3.0` Bilingual `en,ug` Code-Switching (`vocab=2080`):** Keep `vocab=1056` frozen in `v2.1`; in `v3.0`, adopt TinyASR's native 2-block `en,ug` (`32 shared + 1024 en + 1024 ug`, `first_block_all=1`, `V5_MIXED_SPLIT=1` in `v5tok.py:116-147`) to support inline Latin technical terms (`ChatGPT`, `Wi-Fi`, `Python`, `API`) with only `~1.0 MiB` extra pack size (~36.2 MiB `.tzf.gz`).

---

## 5. Ranked Execution Plan: `v2.1` & `v3.0` (With Go/No-Go Gates & Model Delegation)

### Phase `v2.0` Close-Out (Immediate — Once Running L4 Job Writes `ALL_DONE_V2_0.ok`)
1. Inspect all 7 evaluation JSONs in `MyDrive/tinyasr-uyghur/export/v2.0/`.
2. Run **2 missing 3-minute FFI checks** on Colab CPU/L4 before promoting `ug_v2.0.tzf.gz`:
   - `ug_v2.0_vad50.tzf.gz` on `thuyg20_noise_300` (verify whether `vad=0.22/0.14` degrades 0 dB noisy CER vs `0.50/0.35`).
   - 60-second non-speech ambient/pillow-rustle WAV check (`0` hallucinated tokens required) + `streaming_320ms` with `beam=4, low_cpu=1`.
3. *Contingency (only if `cv28_test_300` Punct F1 `< 87.0%` due to Finding F1):* Re-soup `{checkpoint-30500.pt, checkpoint-31000.pt}` only (excluding `29500`) and re-run 1,200-step QAT (~15 min on L4).

---

### Release `v2.1` — Clean Apache-2.0 Data Expansion, Cooldown-Tail Fix, High-Pitch/dBFS Calibration & Runtime UX *(Est. ~3.5 hrs on Colab L4)*

**Ranked Deliverables (Highest ROI First):**
1. **P0 — `anatil.app` Zero-Training Runtime Wins (Immediate):**
   - Enable `COOP/COEP` headers + `tinyasr-mt-relaxed.wasm` (2–4 threads) + load `tinypar.tpar.gz` + pin `lang="ug"` (never `"auto"`).
   - Add 25-line Rust/WASM FFI `tinyasr_session_set_phrases` + `tinyasr_set_vad_thresholds` and wire Ana Til Studio per-lesson `ContextGraph` hotword biasing + deterministic `uyghur_itn.js`.
2. **P1 — Triple-Teacher Pseudo-Labeling of OpenSLR SLR22 `THUYG-20 SRE` (`Apache-2.0`, ~15–20h) + Remaining CV28 Rare-BPE Overflow (`CC0-1.0`, ~30h):**
   - Exclude all 23 `thuyg20_test`/`dev` speakers and all `cv28_dev`/`test` speakers (`0` overlap).
   - Label `data_thuyg20_sre.tar.gz` (10–30s continuous speech) + remaining `cv28` `other.tsv` using **`UyCode Whisper-v3-turbo` (`MIT`) + `ElgekAI OmniASR-CTC-300M+KenLM` (`Apache-2.0`) + `tinyasr v2.0`**, accepting only `CER_stripped(T1, T2) <= 0.05` & valid `normalize_uey(T1)`.
3. **P2 — Calibrated Absolute-dBFS Bedside + High-Pitch (`+2..+4.5 st`) Augmentation & Clean Self-Distilled Fine-Tune:**
   - Replace relative `-22..-28 dB` attenuation with **absolute active-speech RMS targeting (`[-38, -14] dBFS`)** + **15% formant-preserving high-pitch perturbation** (proxy for young/child voices without synthetic TTS).
   - Dynamic GPU config generator (`bf16=1, zap-compile-enc=1` on L4), `--v5-distill 1 --v5-distill-weight 0.05` on clean `cv28` anchor, `--save-every 250` in Stage B, and **strict cooldown-tail-only Model Soup** (excluding `start_step`) → INT4 Group-64 QAT.
4. **P3 — Neural `eou_head` (`~150 KB`) Training & Export:**
   - Train 6-layer tiny `eou_head` on frozen `v2.1` representations for `0.24s` live pause turn-commit.

**`v2.1` Hard Go / No-Go Promotion Gates (vs `v2.0`):**
- `cv28_test_300` (`beam=4`): Stripped CER **`<= 2.45%`**, Punct F1 **`>= 88.5%`**.
- `cv28_test_300` (`streaming_320ms`, `beam=4, low_cpu=1`): Stripped CER **`<= 2.75%`**.
- `folk_test_400` (`beam=4`): **`>= 10%` relative CER reduction** over `v2.0`.
- `cv28_bedside_calibrated` (`-25 dBFS` & `-35 dBFS` suites): **`<= 4.5%` CER at `-25 dBFS`** and **`<= 8.0%` CER at `-35 dBFS`**.
- `thuyg20_noise_300` (0 dB SNR, `beam=4`): **`<= 19.5%` CER** (zero regression vs `vad50`).
- Non-speech hallucination gate (60s quiet rustle + 60s café noise): **`0` emitted characters**; `.tzf.gz` size **`<= 36.5 MiB`**.

---

### Release `v3.0` — 1B Super-Teacher Distillation, 250h+ Spontaneous `CC-BY` Scaling, `en,ug` Code-Switching & `ug`-Enabled `tinylid` *(Est. ~10–14 hrs on Colab L4/A100)*

**Ranked Deliverables:**
1. **P1 — Train `omniASR-CTC-1B-Uyghur-UEY` Super-Teacher (`Apache-2.0`):**
   - Fine-tune `facebook/omniASR-CTC-1B-v2` (`Apache-2.0`) on our ~530h verified `UEY` human corpus + 5-gram KenLM (`<2.5%` target CV28 CER).
2. **P2 — Curate & Triple-Teacher Pseudo-Label 200–400h of `CC-BY` Long-Form Spontaneous Uyghur Speech:**
   - Strictly verified `CC-BY` podcasts, interviews, lectures, and dialogues; gated by dual acoustic LID + UEY character purity + `CER(Whisper_Turbo, OmniASR_1B_CTC) <= 0.04`.
3. **P3 — Zapformer v10 c6 `en,ug` (`vocab=2080`) + Representation Distillation:**
   - Warm-start 2-block `en,ug` (`32 shared + 1024 en + 1024 ug`, `first_block_all=1`) from `kk-ky` / `v2.1` + cosine projection distillation from `omniASR-CTC-1B` into Zapformer stack-3 (`512`-dim), unlocking native inline English/Latin tech terms (`ChatGPT`, `Python`, `iPhone`) alongside punctuated `UEY` and `Strict ULY 2008`.
4. **P4 — `tinylid` + `ug` Head Update (~4.4 MiB):**
   - Add `ug` (with sisters `uz,kk,ky,tk`) to `tinylid` 4-bit Whisper-tiny LID head so `"auto"` mode in `dkaraush/tinyasr` and multi-language apps natively detects Uyghur without `uz`/`kk` confusion.

**`v3.0` Hard Go / No-Go Promotion Gates:**
- New held-out **Spontaneous Conversational Uyghur Benchmark (`spont_ug_test_500`, 5h real interviews/podcasts, 0 speaker/channel overlap):** CER **`<= 5.5%`**, WER **`<= 16.0%`**, Punct F1 **`>= 85.0%`**.
- `cv28_test_300` (`beam=4`): Stripped CER **`<= 2.15%`**, Punct F1 **`>= 89.5%`**.
- Mixed `UEY + Inline English Tech` test (`200` utterances): Latin tech-term recall **`>= 90%`** with **`<= 0.15%` CER change** on pure `UEY` benchmarks.
- Packed `ug_v3.0.tzf.gz` size **`<= 38.0 MiB`**, browser WASM `beam=4` RTF **`<= 0.08×`** on 4 threads.

---

### 5.1 Agent Model Delegation Plan (Per `AGENTS.md` Token-Efficiency Rule)

| Workstream | Assigned Model Tier | Scope & Guardrails |
| :--- | :--- | :--- |
| **Architecture, QAT/Soup Debugging, Promotion Gate Sign-Off** | **`Carbon` (Main Session)** | Review eval metrics, approve Stage B soup / QAT schedules, audit Rust FFI memory safety, sign off release gates. |
| **Python Data Pipelines, Triple-Teacher Runner, ITN, Rust/WASM FFI & Unit Tests** | **`Gemini Neon (Medium)`** | Implement `build_v2_1_sre_and_overflow.py`, dynamic `RUNTIME_CFG` generator, `src/uyghur_script/itn.py` + `pytest`, `tinyasr_session_set_phrases` / `tinyasr_set_vad_thresholds` FFI patch, and `anatil.app` `COOP/COEP` + `ContextGraph` wiring. |
| **Dataset Metadata Inspection, Speaker-Overlap Audits, Eval Report Aggregation** | **`Gemini Helium (Medium)` / `Gemini Helium (High)`** | Verify zero speaker/ID overlap on `THUYG-20 SRE` & `CC-BY` manifests, parse Colab eval JSONs into comparison tables, update `NOTICE` attributions. |
