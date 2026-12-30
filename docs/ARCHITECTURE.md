# `tinyasr-uyghur` System Architecture & Phased Execution Plan

> **Goal:** Build a production-grade, Apache-2.0, ~34–36 MiB INT4 streaming + second-pass Uyghur (`ug`) ASR pack (`ug.tzf.gz`) targeting `dkaraush/tinyasr` (native Rust/C + browser WebAssembly SIMD128), outputting canonical **Uyghur Arabic (`UEY` / `ug-Arab`)** with native punctuation and an optional deterministic **Strict ULY 2008 (`ug-Latn`)** dual-script output layer.

---

## 1. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data["Raw Speech Corpora (488.5h Total)"]
        CV["Common Voice 28.0 ug<br/>468.55h punctuated UEY<br/>(Drive tar.gz -> /content/ SSD)"]
        THU["THUYG-20 OpenSLR SLR22<br/>~20h studio + clean/0dB test<br/>(extracted to /content/ SSD)"]
        NOISE["Noise Pool<br/>SLR22 noise + MUSAN<br/>(/content/noise_wavs)"]
    end

    subgraph Prep["Phase 2 & 3: Orthography, Splits & Tokenizer"]
        NORM["src/uyghur_script<br/>NFC + Presentation Forms -> U+06xx<br/>Canonical ھ/ە/ئ + Script Filter"]
        SPLIT["Speaker-Disjoint Lhotse Cuts<br/>cv28_train ~458h / dev ~4h / test ~5h<br/>thuyg20 train/dev/test/test_noise<br/>16kHz mono WAV shards cached on Drive"]
        TOK["ug-Arab SentencePiece BPE<br/>vocab=1056 (32 shared + 1024 ug)<br/>punct: ، ؟ ؛ . ! , - + own.json"]
    end

    subgraph Init["Surgical Warm-Start Initialization"]
        DONOR["kk-ky Zapformer v10 c6<br/>model.safetensors (original fp32)<br/>4-stack 3,4,12,4 | context=6 | lstm=0"]
        SURG["scripts/prepare_init_ckpt.py<br/>Copy encoder + conv dec + joiner projs<br/>Preserve shared rows 0..31 + TDT dur<br/>Map mean(kk,ky) -> lang_embed[0]<br/>Fresh init ug BPE rows 32..1055"]
    end

    subgraph Train["Phase 4 & 5: Colab L4 (24 GB VRAM) Training, QAT & Export"]
        S1["Stage 1: 0 -> 18,000 steps<br/>bf16 + --zap-compile-enc 1<br/>Pruned TDT (s_range=10)<br/>Mix: 96% CV28 + 4% THUYG-20<br/>v5-pad-end + SpecAugment + auto-resume"]
        S2["Stage 2 Cooldown: 18,000 -> 22,000 steps<br/>Mix: 100% CV28 (punctuated UEY)<br/>Model Soup: avg last 4-5 ckpts"]
        QAT["INT4 Group-64 QAT: 1,500 steps<br/>all=4g64,join=8,dec=8,embed=8<br/>V5_FREEZE_DEC_JOIN=1 | lr_scale=0.105"]
        EXP["Patched export_tzf_zapformer.py<br/>(with load_model_state fix)<br/>gzip -9 -n -> ug.tzf.gz (~34-36 MiB)"]
    end

    subgraph Runtime["Phase 6: Evaluation & Deployment"]
        RUST["dkaraush/tinyasr Runtime<br/>Native Rust/C + WASM SIMD128<br/>Streaming (chunk=16) + 2nd-Pass (beam=4)"]
        OUT["Dual-Script Output<br/>Primary: RTL UEY (ug-Arab) + Punct<br/>Optional: Deterministic UEY -> ULY 2008"]
    end

    CV --> NORM
    THU --> NORM
    NORM --> SPLIT
    SPLIT --> TOK
    DONOR --> SURG
    TOK --> S1
    SURG --> S1
    SPLIT --> S1
    NOISE --> S1
    S1 --> S2
    S2 --> QAT
    QAT --> EXP
    EXP --> RUST
    RUST --> OUT
```

### Key Architectural Decisions (Locked by Phase 0 & 1 Audits)

| Decision | Choice | Rationale |
| :--- | :--- | :--- |
| **Target Script & Tokenizer** | **Path B:** Native `ug-Arab` (`UEY`) 1,024-token BPE (`vocab=1056`) | `uz` tokenizer drops 88% of ULY sentences (`<unk>`); `ug-Arab` aligns 100% with 488.5h ground truth and converts deterministically to Strict ULY 2008. |
| **Primary Architecture & Donor** | **Zapformer v10 c6** (`TZF7`, `arch=1`) warm-started from **`kk-ky/model.safetensors`** | Original float32 Turkic checkpoint; 4-stack (`3,4,12,4`) causal encoder; stateless gated-Conv1d decoder (`context=6, dec_conv2_k=4, lstm_hidden=0`); pruned TDT (`s_range=10`); `--zap-compile-enc 1` (1.53× faster, −8.8 GB VRAM on L4). |
| **Optional A/B Baseline** | `uz/model.safetensors` (`zipformer_v9a`) on THUYG-20 only | Verifies whether Karluk Turkic proximity offsets Zipformer v9a's older 6-stack + LSTM + unpruned-TDT design. |
| **Runtime Format** | `TZF7` gzipped (`ug.tzf.gz`, ~34–36 MiB) | Zero Rust changes required in `dkaraush/tinyasr`; native support for `؟`, `،`, `؛` and RTL `unicode-bidi: plaintext`. |

---

## 2. Phase-by-Phase Execution Plan (Phases 2–6)

### Phase 2: `src/uyghur_script` Orthography Engine & Unit Tests (Local)

Build a pure-Python, zero-dependency text normalization and transliteration library under `src/uyghur_script/` backed by a comprehensive `pytest` suite (`tests/`):

1. **`ug-Arab` (`UEY`) Canonical Normalizer (`src/uyghur_script/normalize.py`):**
   - **Unicode Normalization:** Apply NFC, then explicitly decompose/map **Arabic Presentation Forms A & B** (`U+FB50..U+FDFF`, `U+FE70..U+FEFF`, including isolated/initial/medial/final forms and `لا`/`ئا` ligatures) to standard `U+06xx` Uyghur codepoints.
   - **Canonical Uyghur Letter Mapping:**
     - Enforce Uyghur `ھ` (`U+06BE`, Doachashmee Heh for `/h/`) vs Uyghur vowel `ە` (`U+06D5`, Ae for `/e/`). Disambiguate legacy `ه` (`U+0647`) contextually (or flag/repair based on Uyghur syllable structure).
     - Enforce canonical `ې` (`U+06D0`), `ۆ` (`U+06C6`), `ۈ` (`U+06C8`), `ۇ` (`U+06C7`), `ى` (`U+0649`, vowel `i`), `ي` (`U+064A`, consonant `y`), `ئ` (`U+0626`), `ك` (`U+0643`), `گ` (`U+06AF`), `ڭ` (`U+06AD`), `چ` (`U+0686`), `پ` (`U+067E`), `ژ` (`U+0698`).
     - Map Persian/Arabic lookalikes (`ی U+06CC` Farsi dotless Yeh → `ى U+0649` while strictly preserving `ي U+064A` for `/j/`; `ک U+06A9` → `ك U+0643`; `ۀ U+06C0` / `ة U+0629` → `ە U+06D5`).
   - **Hamza (`ئ` `U+0626`) Validation & Repair:** Ensure mandatory word-initial hamza before Uyghur vowels (`ئا، ئە، ئو، ئۇ، ئۆ، ئۈ، ئې، ئى`) and preserve word-medial hiatus hamza (`سائەت`, `ئائىلە`, `مەسئۇل`).
   - **Noise Stripping:** Remove ZWNJ (`U+200C`), ZWJ (`U+200D`), tatweel/kashida (`U+0640`), Arabic harakat/tashkil diacritics (`U+064B..U+065F`, `U+0670`), and control/bidi marks (`U+200E..U+200F`, `U+202A..U+202E`).
   - **Strict Script Filter:** Reject utterances containing `ug-Cyrl` (`U+0400..U+04FF`), CJK (`U+4E00..U+9FFF`), or non-Uyghur Arabic letters (`ث، ح، ذ، ص، ض، ط، ظ، ع`) unless explicitly whitelisted for diagnostic analysis.
   - **Punctuation Normalization:** Standardize and preserve clean native punctuation (`،`, `؟`, `؛`, `.`, `!`, `-`, `«»`), normalizing ASCII `,` / `?` / `;` to `،` / `؟` / `؛` in `ug-Arab` context while collapsing repeated punctuation and whitespace.
2. **Deterministic Converters (`src/uyghur_script/transliterate.py`):**
   - **`uey_to_uly(text)` (Strict ULY 2008):**
     - Vowels: `a, e, o, u, ö, ü, ë, i` (**never** `ä`, `é`, `ǒ`).
     - Word-initial `ئ` dropped; word-medial `ئ` → `'` (hiatus).
     - Strict cluster disambiguation: `ن+گ → n'g` vs `ڭ → ng`; `گ+ھ → g'h` vs `غ → gh`; `س+ھ → s'h` vs `ش → sh`; `ج → j`, `ژ → zh`, `چ → ch`.
   - **`uly_to_uey(text)` helper:** Best-effort reverse converter for testing and synthetic data checks.
   - **`cslt_to_uey(text)` verifier/converter:** Maps THUYG-20 CSLT ASCII transliteration to canonical `UEY` and cross-checks against THUYG-20's provided Uyghur Arabic transcripts.
3. **Unit Tests (`tests/test_uyghur_script.py`):** 100% edge-case coverage across presentation forms, `ھ/ە/ه` disambiguation, hamza rules, `n'g/ng`, `g'h/gh`, `s'h/sh`, hiatus apostrophes, punctuation preservation, and Cyrillic/CJK rejection.

---

### Phase 3: Data Pipeline, Tokenizer, Surgical Init & THUYG-20 Smoke Test (Colab L4)

1. **Local SSD Extraction & Reusable 16 kHz Audio Shard Cache:**
   - **Never extract raw tarballs inside Google Drive.** Copy `MyDrive/tinyasr-uyghur/raw/1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz` and `data_thuyg20.tar.gz` to Colab's local NVMe SSD (`/content/raw/`), extract there, and transcode once to 16 kHz mono 16-bit PCM WAV tar shards (~2–4 GB/shard).
   - Persist the transcoded shards to `MyDrive/tinyasr-uyghur/data/audio_16k_shards/` so every subsequent Colab session restores `/content/audio/` via fast sequential copy in ~2 minutes.
2. **Speaker-Disjoint Corpus Splits (`scripts/prepare_manifests.py`):**
   - **Common Voice 28.0 (`ug`, 468.55h):** Partition strictly by `client_id` (zero speaker overlap across splits):
     - `cv28_train.jsonl.gz`: ~458h, with per-speaker duration capping/temperature smoothing so power-contributors do not dominate acoustic gradients.
     - `cv28_dev.jsonl.gz`: ~4h (~90 held-out speakers).
     - `cv28_test.jsonl.gz`: ~5h (~110 held-out speakers).
   - **THUYG-20 (OpenSLR SLR22):** Official splits normalized through `src/uyghur_script`:
     - `thuyg20_train.jsonl.gz` (~20h), `thuyg20_dev.jsonl.gz`, `thuyg20_test.jsonl.gz` (clean, ~2h), and `thuyg20_test_noise.jsonl.gz` (0 dB SNR).
   - Persist all Lhotse `.jsonl.gz` manifests to `MyDrive/tinyasr-uyghur/data/manifests/`.
3. **`ug-Arab` SentencePiece BPE Tokenizer (`scripts/train_ug_tokenizer.py`):**
   - Train **strictly on `cv28_train` + `thuyg20_train` normalized text** (zero dev/test leakage).
   - Hyperparameters: `model_type='bpe'`, `vocab_size=1024`, `character_coverage=1.0`, `normalization_rule_name='identity'`, `split_digits=True`, `user_defined_symbols=[',', '.', '?', '!', ':', '…', '—', '-', '"', '،', '؟', '؛']`.
   - Generate `tok_dir/ug/tokenizer.model` and `tok_dir/own.json` listing all canonical `ug-Arab` letters + digits + Latin fallback chars (`A-Za-z0-9`) + Arabic punctuation (`،؟؛`), mirroring `checkpoints/float32/fa/config.json`.
   - Verify **0.0% `<unk>` rate** across `cv28_train`, `cv28_dev`, `cv28_test`, and all THUYG-20 splits.
4. **Surgical Warm-Start Checkpoint (`scripts/prepare_init_ckpt.py`):**
   - Load `kk-ky/model.safetensors` (Zapformer v10 c6).
   - Transfer all matching encoder, `decoder.conv*`, and `joiner.{encoder_proj,decoder_proj,duration_linear}` tensors (note: TDT's 5 duration logits live in the separate `joiner.duration_linear` `[5, 512]` module, which transfers intact).
   - Slice and preserve **shared token rows `0..31`** in `decoder.embedding.weight`, `joiner.output_linear.{weight,bias}`, and `simple_{am,lm}_proj.{weight,bias}`.
   - Initialize `lang_embed.weight[0]` and `lang_dec.weight[0]` to the mean of donor `kk` (row 0) and `ky` (row 1) embeddings; zero rows `1..15`.
   - Cleanly initialize Uyghur BPE rows `32..1055` (`normal_(0, 0.02)` / Xavier scale matching donor norms).
   - *(Optional A/B)*: Build a parallel `uz` Zipformer v9a surgical init (`uz-Latn` row 1 → row 0) to compare 2,000-step THUYG-20 convergence against `kk-ky` Zapformer v10.
5. **End-to-End THUYG-20 Smoke Test:**
   - Run 1,500–2,000 bf16 steps on `thuyg20_train` → 200-step QAT smoke check → export `ug_smoke.tzf.gz` via patched `export_tzf_zapformer.py` → decode `thuyg20_dev` with compiled `dkaraush/tinyasr` CLI. Confirms zero runtime/export/Unicode regressions before committing to the 488h run.

---

### Phase 4: Full 488h Training, Punctuation-Safe Mixing & Noise Augmentation (Colab L4)

1. **Two-Stage `mix.json` Punctuation-Preservation Schedule:**
   THUYG-20 lacks native punctuation, whereas CV 28.0 is richly punctuated. Mixing THUYG-20 too heavily during cooldown degrades punctuation F1 and `<eou>` timing.
   - **Stage 1 — Main Adaptation (`0 → 18,000` steps):**
     ```json
     {"cv28_train.jsonl.gz": 0.96, "thuyg20_train.jsonl.gz": 0.04}
     ```
     Injects studio acoustic diversity from THUYG-20 while keeping punctuated CV 28.0 dominant.
   - **Stage 2 — Punctuation-Clean Cooldown (`18,000 → 22,000` steps):**
     ```json
     {"cv28_train.jsonl.gz": 1.0}
     ```
     LR cosine/linear cooldown (`--v5-cooldown 18000,4000,1e-5`) on 100% punctuated `ug-Arab` speech sharpens `،`, `؟`, `.`, and `<eou>` emissions.
2. **Read-Speech Robustness & Augmentation:**
   - **Trailing Silence/Noise Padding:** `--v5-pad-end 0.5,0.2,1.0,/content/noise_wavs` prevents utterance-final Uyghur agglutinative suffix truncation when Silero VAD closes a segment in streaming mode.
   - **Acoustic Augmentation:** SpecAugment enabled + background noise mixing from SLR22 noise files and MUSAN noise subset staged on `/content/noise_wavs`.
3. **Colab L4 (24 GB VRAM) Compute & Auto-Resume Configuration:**
   - Flags: `--use-bf16 1`, `--zap-compile-enc 1`, `--tdt-prune-range 10`, `--max-duration 1000` (tune up to `1200` if VRAM headroom permits), `--save-every-n 500`, `--keep-last-k 12`, `--v5-lr-scale 0.30`.
   - **Multi-Session Auto-Resume (`scripts/colab_train_runner.py`):** Bypasses `train/run.py:88`'s empty-directory guard by detecting the latest `checkpoint-<N>.pt` in `MyDrive/tinyasr-uyghur/exp/ug_zap_v10/` and invoking `zapformer_v10/train.py --start-batch N` directly (restoring `model`, `model_avg`, `ScaledAdam`, `Eden`, and `GradScaler`). Syncs checkpoints to Drive every 500 steps.

---

### Phase 5: Model Soup, INT4 Group-64 QAT & Patched `TZF7` Export

1. **Cooldown Model Soup:**
   Average the last 4–5 cooldown checkpoints (`checkpoint-20000.pt` .. `checkpoint-22000.pt`) via `upstream/TinyASR/train/checkpoint.py` into `exp/ug_zap_v10/soup_fp32.pt`.
2. **1,500-Step INT4 Group-64 QAT (`22,000 → 23,500` steps):**
   - Initialize from `soup_fp32.pt` with `V5_FREEZE_DEC_JOIN=1` (keeps decoder & joiner INT8-calibrated while encoder adapts to INT4 group-64 quantization noise).
   - Flags: `--qat-scheme all=4g64,join=8,dec=8,embed=8`, `--v5-lr-scale 0.105`, `--v5-cooldown 22500,1000,1e-5`, Stage 2 `mix.json` (`100% cv28_train`).
3. **Patched `TZF7` Export (`scripts/export_ug_tzf.py`):**
   - Supplies the missing `load_model_state()` helper (handling `.pt`/`.safetensors`, stripping `module.`, unwrapping `.parametrizations.weight.original -> .weight`) before delegating to `export_tzf_zapformer.py` with `--langs ug --tok-size 1024 --own-pieces ug --int4 1 --int8 0` (matching `qat_and_export.sh`).
   - Compresses deterministically with `gzip -9 -n` to `MyDrive/tinyasr-uyghur/export/ug.tzf.gz` (~34–36 MiB).

---

### Phase 6: Dual-Metric Evaluation & Native + Browser WASM Verification

1. **Dual-Metric Evaluation Protocol (`scripts/eval_asr.py`):**
   Evaluate both **`soup_fp32.pt` (float32)** and **`ug.tzf.gz` (INT4 runtime)** across three held-out test sets (`cv28_test`, `thuyg20_test` clean, `thuyg20_test_noise` 0 dB) in both **streaming (`chunk=16`, 320 ms)** and **full-context second-pass (`beam=4`)** modes:
   - **Metric Suite 1 (Normalized Punctuation-Stripped CER / WER):** Standard acoustic accuracy benchmark; target **< 0.5% absolute CER degradation** between float32 soup and INT4 `ug.tzf.gz`.
   - **Metric Suite 2 (Punctuated CER / WER & Punctuation F1):** Precision / Recall / F1 for `،`, `؟`, and `.` on `cv28_test`, plus end-to-end **deterministic `UEY → Strict ULY 2008`** round-trip output verification.
2. **Native Rust/C & Browser WebAssembly SIMD128 Verification:**
   - Run `dkaraush/tinyasr` native CLI against `ug.tzf.gz` to verify RTF, peak RAM (~100 MiB), word timestamps, and Silero VAD segmentation.
   - Load `ug.tzf.gz` in `dkaraush/tinyasr/web/index.html` (with the 3-line `MODELS` entry) and verify real-time Chrome WASM SIMD128 streaming, RTL `UEY` rendering via `unicode-bidi: plaintext`, and an optional live JS `UEY → ULY 2008` script toggle.

---

## 3. Planned Repository Layout (`tinyasr-uyghur`)

```text
tinyasr-uyghur/
├── AGENTS.md                           # Agent operating rules, compute & orthography guardrails
├── README.md                           # Project overview, model card, quickstart & attribution
├── docs/
│   ├── uz_baseline_audit.md            # Phase 0: License, Turkic inventory, code & runtime audit
│   ├── uz_tokenizer_report.md          # Phase 1: Path A vs Path B verdict & uz tokenizer stress-test
│   ├── uz_tokenizer_eval.json          # Raw JSON metrics from scripts/eval_uz_tokenizer.py
│   └── ARCHITECTURE.md                 # End-to-end architecture & Phases 2-6 execution blueprint
├── src/
│   └── uyghur_script/
│       ├── __init__.py
│       ├── normalize.py                # Canonical UEY (ug-Arab) Unicode normalizer & script filter
│       ├── transliterate.py            # Deterministic UEY -> Strict ULY 2008, ULY -> UEY, CSLT -> UEY
│       └── metrics.py                  # Punct-stripped & punctuated CER/WER + Punct F1 helpers
├── scripts/
│   ├── eval_uz_tokenizer.py            # Phase 1 uz tokenizer & v5tok benchmark script
│   ├── prepare_manifests.py            # Speaker-disjoint CV 28.0 + THUYG-20 Lhotse manifest builder
│   ├── train_ug_tokenizer.py           # 1,024-token ug-Arab SentencePiece BPE + own.json generator
│   ├── prepare_init_ckpt.py            # Surgical kk-ky Zapformer v10 (and optional uz) init builder
│   ├── colab_train_runner.py           # Multi-session Colab L4 auto-resume & Drive sync launcher
│   ├── export_ug_tzf.py                # Patched TZF7 Zapformer exporter (with load_model_state fix)
│   └── eval_asr.py                     # Float32 vs INT4 streaming & 2nd-pass dual-metric evaluator
├── notebooks/
│   ├── 01_data_and_tokenizer.ipynb     # Colab: SSD extraction, 16kHz shard cache, manifests & BPE
│   ├── 02_smoke_test_thuyg20.ipynb     # Colab L4: 2k-step THUYG-20 smoke test (+ optional uz A/B)
│   └── 03_train_qat_export_eval.ipynb  # Colab L4: 488h Stage 1/2 training, soup, QAT, TZF7 & eval
├── tests/
│   ├── test_uyghur_script.py           # Orthography, presentation forms, hamza & ULY 2008 tests
│   └── test_prepare_init_ckpt.py       # Surgical tensor slicing & lang_embed mapping unit tests
└── upstream/                           # Local read-only mirrors (metadata/code only, no weights)
    ├── TinyASR/
    └── dkaraush-tinyasr/
```
