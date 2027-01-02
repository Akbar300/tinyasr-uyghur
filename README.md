# tinyasr-uyghur

Compact, offline, streaming **Uyghur (`ug`, UEY / `ug-Arab`)** speech recognition pack (`ug.tzf.gz`, ~34–36 MiB INT4 group-64 quantized) built on [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (Zapformer v10 TDT) and [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) (zero-dependency Rust/C/WASM runtime).

- **Native Uyghur Arabic Script (`UEY`)** with punctuation (`،`, `؟`, `؛`, `.`, `!`, `-`) and end-of-utterance (`<eou>`) detection.
- **Deterministic Strict ULY 2008 (`ug-Latn`)** transliteration via `src/uyghur_script/` (no separate Latin ASR head required).
- **100% Apache-2.0 / CC0-1.0 / CC-BY-3.0 open-source pipeline** designed for Google Colab L4 (24 GB VRAM) + Google Drive persistence.

## Latest Release: `v2.2e`

Download prebuilt INT4 model weights (`ug-v2.2e.tzf.gz`, **34.6 MiB**) and WebAssembly binaries from [GitHub Releases](https://github.com/Akbar300/tinyasr-uyghur/releases/tag/v2.2e). Full details, training provenance, and limitations are in [MODEL_CARD.md](MODEL_CARD.md).

| Evaluation Suite (`beam=4`, stripped CER) | `v1.1` | `v2.1` | `v2.2` | **`v2.2e`** |
| :--- | ---: | ---: | ---: | ---: |
| Common Voice 28.0 (`cv28_300`) | 2.65% | 1.69% | 1.62% | **1.65%** |
| Unseen Common Voice (`cv28_unseen`) | 2.33% | 1.78% | 1.55% | **1.55%** |
| THUYG-20 clean (`thuyg`) | 3.40% | 2.78% | 2.52% | **2.52%** |
| THUYG-20 0 dB noise (`thuyg_noise`) | 14.88% | 11.56% | 11.42% | **11.01%** |
| Quiet / bedside (`bedside`) | 5.49% | 3.41% | 3.18% | **3.18%** |
| FolkSpeech cleaned (`folk`) | 4.35% | 2.76% | 2.52% | **2.52%** |
| Dictionary words (`dict_words`, 1 speaker) | 18.26% | 14.08% | 3.73% | **3.73%** |
| Held-out everyday conversation (2 & 4) | — | — | 25.6% | **22.1%** |

**Live end-of-turn wait (with 1.6 s capped WASM):** `0.60 s` median on read sentences (`1.72 s` without head; `81%` under `0.8 s`, `0%` over `2.5 s`) and `1.68 s` median on everyday conversation (p90 `1.80 s`, never slower than `v2.2c`).

## Documentation & Design Audits

- [STATUS.md](STATUS.md) — The goal, what has been tried, what is next, in plain words. Start here.
- [MODEL_CARD.md](MODEL_CARD.md) — Full model card, score card, quick start, and known limitations.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — End-to-end architecture, Zapformer v10 (`c6`) specs, surgical `kk-ky` warm-start, two-stage training + INT4 QAT schedule, and `TZF7` format details.
- [docs/uz_baseline_audit.md](docs/uz_baseline_audit.md) — Audit of upstream `uz` (`uz-Latn` / `uz-Cyrl`) checkpoint and rationale for selecting `kk-ky` as the Uyghur donor.
- [docs/uz_tokenizer_report.md](docs/uz_tokenizer_report.md) — Tokenizer fertility & `<unk>` analysis establishing the 1,024-token `ug-Arab` SentencePiece BPE design.

## Repository Layout

```text
tinyasr-uyghur/
├── configs/
│   └── zapformer_ug_c6.json          # Zapformer v10 c6 recipe config (1056 vocab)
├── docs/                             # Architecture & baseline audit reports
├── notebooks/
│   ├── 01_data_and_tokenizer.ipynb   # CV 28.0 + THUYG-20 manifests, 16 kHz shards, BPE
│   ├── 02_smoke_test_thuyg20.ipynb   # 2k-step bf16 + 300-step QAT + TZF7 + FFI smoke test
│   └── 03_train_qat_export_eval.ipynb# Full 488h S1 -> S2 -> Soup -> QAT -> TZF7 -> Eval
├── scripts/
│   ├── prepare_manifests.py          # Speaker-disjoint CV 28.0, THUYG-20 & Lhotse CutSets
│   ├── train_ug_tokenizer.py         # 1024-token ug-Arab SP BPE + v5tok verifier
│   ├── prepare_init_ckpt.py          # Surgical kk-ky -> ug warm-start checkpoint builder
│   ├── colab_train_runner.py         # Auto-resuming Colab L4 training & QAT launcher
│   ├── export_ug_tzf.py              # Patched TZF7 exporter + read_tzf round-trip verifier
│   ├── tinyasr_ffi.py                # Python ctypes FFI wrapper for libtinyasr (tinyasr.h)
│   └── eval_asr.py                   # Dual-metric UEY/ULY evaluator + Markdown/JSON reports
├── src/uyghur_script/                # UEY normalization, ULY 2008 transliteration & metrics
└── tests/                            # Offline pytest suite (orthography, pipeline, FFI, CLI contracts)
```

## Local Setup & Unit Tests

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --only-binary=sentencepiece sentencepiece numpy soundfile safetensors pytest
.venv/bin/pytest -v
```

> **Note:** Local development never downloads large model weights or raw audio archives. All training runs on Colab L4.

## Google Drive Layout (Colab L4 Training)

```text
MyDrive/tinyasr-uyghur/
├── raw/
│   └── 1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz
├── data/
│   ├── audio_16k_shards/   # Reusable 16 kHz mono WAV tar shards (CV 28.0 + THUYG-20)
│   ├── manifests/          # Lhotse CutSet .jsonl.gz + mix_*.json
│   ├── noise_wavs/         # SLR22 resource.tar.gz ambient noise WAVs (--pad-end)
│   └── tok_ug/             # 1024-token ug-Arab SentencePiece + own.json + tokens.json
├── exp/                    # Resumable checkpoints & launch_history.jsonl
└── export/                 # Final ug.tzf.gz + dual-metric eval reports
```

## 3-Notebook Colab L4 Workflow

1. **`notebooks/01_data_and_tokenizer.ipynb`** — Extracts Common Voice 28.0 (`ug`) and OpenSLR SLR22 THUYG-20 on Colab local SSD (`/content/`), builds speaker-disjoint manifests and Lhotse `.jsonl.gz` cuts, caches 16 kHz WAV tar shards + SLR22 noise WAVs to Drive, and trains/verifies the 1,024-token `ug-Arab` BPE tokenizer (`0.0% <unk>`).
2. **`notebooks/02_smoke_test_thuyg20.ipynb`** — Fetches `train/**` and `kk-ky` float32 donor weights, runs surgical warm-start (`prepare_init_ckpt.py --donor-type kk-ky --target-vocab 1056`), executes a 2,000-step bf16 + 300-step INT4 QAT smoke test on THUYG-20, exports `ug_smoke.tzf.gz`, builds `libtinyasr.so`, and verifies end-to-end decoding via `eval_asr.py --libtinyasr`.
3. **`notebooks/03_train_qat_export_eval.ipynb`** — Auto-resumable full 488h training:
   - **Stage 1 (`0 → 18,000`):** 96% CV 28.0 + 4% THUYG-20 with `--pad-end` noise augmentation.
   - **Stage 2 (`18,000 → 22,000`):** 100% punctuated CV 28.0 cooldown.
   - **Model Soup + INT4 QAT (`22,000 → 23,500`):** Averages `checkpoint-{20000..22000}.pt` and runs 1,500-step group-64 INT4 QAT (`all=4g64,join=8,dec=8,embed=8`, `V5_FREEZE_DEC_JOIN=1`).
   - **Export & Evaluation:** Exports `ug.tzf.gz` and evaluates `cv28_test`, `thuyg20_test_clean`, and `thuyg20_test_noise_0db` in both streaming (320 ms) and full-context (`beam=4`) modes.

## Native Rust/C & WebAssembly Deployment

[`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) is a library crate exposing the C API in `include/tinyasr.h`.

### Build Shared Library (`libtinyasr.so` / `libtinyasr.dylib`)

```bash
git clone --depth 1 https://github.com/dkaraush/tinyasr.git
cd tinyasr
cargo rustc --release --features c-api -- --crate-type cdylib
```

### Run In-Process Python FFI Evaluation

```bash
python3 scripts/eval_asr.py \
  --ref-jsonl /content/manifests/cv28_test.jsonl.gz \
  --hyp-jsonl /content/drive/MyDrive/tinyasr-uyghur/export/hyps_cv28_test.jsonl \
  --libtinyasr /path/to/tinyasr/target/release/libtinyasr.so \
  --model-tzf /path/to/ug.tzf.gz \
  --vad-onnx /path/to/tinyasr/models/silero_vad.onnx.gz \
  --lang ug --threads 4 --mode streaming_320ms
```

### WebAssembly (Browser / Offline Web App)

`ug.tzf.gz` is a standard `TZF7` pack (`lang.0 = "ug"`). Drop `ug.tzf.gz` alongside `silero_vad.onnx.gz` into `dkaraush/tinyasr`'s WASM build (`wasm32-unknown-unknown` with SIMD128) and pass `"ug"` to `tinyasr_session_new` / `tinyasr_file_new`.

## License & Attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party model, runtime, and dataset attributions.
