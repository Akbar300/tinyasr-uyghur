---
language:
- ug
license: apache-2.0
library_name: tinyasr
pipeline_tag: automatic-speech-recognition
tags:
- automatic-speech-recognition
- speech-recognition
- uyghur
- ug-Arab
- tinyasr
- zapformer
- zipformer
- tdt
- int4
- wasm
- offline
- streaming
metrics:
- cer
- wer
base_model: TelegramMessenger/TinyASR
---

# TinyASR Uyghur (`ug-v2.2e.tzf.gz`)

A compact, offline, streaming **Uyghur (`ug`, Arabic script / UEY / `ug-Arab`)** speech recognition model built on [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (Zapformer v10 TDT, `c6` architecture, INT4 group-64 quantized) and compatible with the zero-dependency Rust/C/WebAssembly runtime [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr).

- **Download size:** `34.6 MiB` (`36,266,859` bytes, gzipped `TZF7` pack)
- **Script:** Native Uyghur Arabic Script (`UEY` / `ug-Arab`) with native punctuation (`،`, `؟`, `؛`, `.`, `!`, `-`)
- **Latin (`ULY 2008`):** Deterministic conversion via [`src/uyghur_script/`](src/uyghur_script/) (no separate Latin ASR head required)
- **End-of-turn (EOU) head:** Built-in `eou_head.*` tensors attached without altering the speech weights (byte-identical acoustic/decoder weights to `v2.2c`)
- **Runs anywhere:** Phones, laptops, and browsers (WebAssembly SIMD128 / Relaxed-SIMD, single-threaded or multi-threaded) with no cloud API required

## Benchmark Score Card

### 1. Recognition Accuracy (Full-Context, `beam=4`, Stripped CER %)

All models were evaluated on identical held-out clips using `libtinyasr` (`dkaraush/tinyasr` `c2e03f2`) via `scripts/compare_models.py`:

| Evaluation Suite | Domain | `v1.1` | `v2.1` | `v2.2` | **`v2.2c` / `v2.2e`** | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `cv28_300` | Common Voice 28.0 read speech | 2.65% | 1.69% | 1.62% | **1.65%** | ~93% word accuracy |
| `cv28_unseen` | Unseen Common Voice sentences | 2.33% | 1.78% | 1.55% | **1.55%** | Speaker- & text-disjoint |
| `thuyg` | THUYG-20 clean benchmark | 3.40% | 2.78% | 2.52% | **2.52%** | OpenSLR SLR22 |
| `thuyg_noise` | THUYG-20 0 dB noisy speech | 14.88% | 11.56% | 11.42% | **11.01%** | Room echo & noise |
| `bedside` | Quiet / low-volume read speech | 5.49% | 3.41% | 3.18% | **3.18%** | Quiet phone mic simulation |
| `folk` | UyZh-FolkSpeech proverbs & idioms | 4.35% | 2.76% | 2.52% | **2.52%** | Cleaned 378-clip test set |
| `dict_words` | Isolated dictionary headwords | 18.26% | 14.08% | 3.73% | **3.73%** | Single-speaker caveat* |
| `conversation` (2 & 4) | Held-out everyday conversation (163 clips) | — | — | 25.6% | **22.1%** | WER `55.0% → 49.2%` |

*\*`dict_words` caveat: train and test words are disjoint, but recordings come from a single speaker; other voices may see smaller gains on isolated single words.*

### 2. Live End-of-Turn Latency (`v2.2c` vs `v2.2e`)

Measured by streaming clips with 4 s of trailing background audio through `tinyasr_session_push` (`beam=4`):

| Suite | Metric | `v2.2c` (no EOU head) | `v2.2e` (stock 3.0 s fallback) | **`v2.2e` (1.6 s capped WASM)** |
| :--- | :--- | :---: | :---: | :---: |
| **`cv28_test`** (300 read clips) | Median wait after speech | `1.72 s` | `0.60 s` | **`0.60 s`** |
| | p90 wait | `1.76 s` | — | **`1.72 s`** |
| | Finished under `0.8 s` | `0.0%` | `81%` | **`81.0%`** |
| | Over `2.5 s` | `0.3%` | `19%` | **`0.0%`** |
| | Sentences / clip | `1.04` | `1.06` | **`1.06`** |
| **`conversation_2_4`** (163 clips) | Median wait after speech | `1.72 s` | `3.08 s` | **`1.68 s`** |
| | p90 wait | `1.80 s` | — | **`1.80 s`** |
| | Finished under `0.8 s` | `0.6%` | `28%` | **`27.6%`** |
| | Over `2.5 s` | `8.0%` | `71%` | **`7.4%`** |
| | Sentences / clip | `1.025` | `1.031` | **`1.074`** |

> **Recommendation for live dictation:** Use `ug-v2.2e.tzf.gz` with the 1.6 s fallback cap (`web/dkaraush_tinyasr_eou_cap16.patch`, included in the release WASM binaries). It keeps the 0.60 s read-sentence finish while ensuring casual conversation never waits longer than the default 1.6 s silence timeout.

## Quick Start

### Stock `dkaraush/tinyasr` (Rust / C / Python FFI)

`ug-v2.2e.tzf.gz` loads directly in stock [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) with `lang = "ug"` and Silero VAD (`silero_vad.onnx.gz`) — no runtime changes required.

```python
from scripts.tinyasr_ffi import TinyAsrFFI

with TinyAsrFFI("libtinyasr.so", "ug-v2.2e.tzf.gz", "silero_vad.onnx.gz", threads=4) as asr:
    res = asr.transcribe_full_context("sample_16k.wav", lang="ug", beam=4)
    print(res["text"])
```

### Browser (WebAssembly)

Drop `ug-v2.2e.tzf.gz` alongside `silero_vad.onnx.gz` and the release `tinyasr*.wasm` binaries:
- `tinyasr.wasm` / `tinyasr-relaxed.wasm` — single-threaded SIMD128 / Relaxed-SIMD
- `tinyasr-mt.wasm` / `tinyasr-mt-relaxed.wasm` — multi-threaded SIMD128 / Relaxed-SIMD (requires `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` or `require-corp`)

Pass `lang = "ug"` explicitly (do not use `"auto"`, as `tinylid` does not currently include a `"ug"` class).

## Training Summary & Data Provenance

- **Warm-start donor:** `TelegramMessenger/TinyASR` (`kk-ky` float32 checkpoint, Apache-2.0, YODAS v3 CC BY 3.0) with a 1,024-token `ug-Arab` SentencePiece BPE vocabulary (`0.0% <unk>`).
- **Training corpora (all open-licensed or explicitly permitted, no synthetic/AI-generated voices):**
  - Mozilla Common Voice 28.0 (`ug`, CC0-1.0) — speaker-disjoint splits + dual-teacher consensus (`UyCode/whisper-large-v3-turbo-uyghur` MIT + `ElgekAI/W2V-BERT-2.0-Uyghur-UAS` MIT)
  - OpenSLR SLR22 THUYG-20 (Apache-2.0) — clean speech & ambient noise padding
  - OpenSLR SLR28 RIRS_NOISES (Apache-2.0) — room impulse response & noise augmentation
  - `mustafakali/UyZh-FolkSpeech` (CC BY 4.0) — deduplicated & cleaned via Data Gate 1 & 2
  - `uyghur-language/data` dictionary recordings — 20,427 single-word clips (verified clean via Data Gate 2: `3/100` flagged with `v2.2`)
  - Human-transcribed Uyghur family conversations (recordings 1 & 3, 48.7 min; explicit speaker permission confirmed 2027-01-01; recordings 2 & 4 held out strictly for testing)
- **Quantization:** Group-64 INT4 QAT (`all=4g64,join=8,dec=8,embed=8`) exported to `TZF7`.

## Known Limitations

- **Fast, casual conversation:** Held-out everyday conversation CER is `22.1%` (WER `49.2%`). More human-transcribed conversational data is the main lever for future improvement.
- **Code-switching:** Trained on Uyghur Arabic script (`UEY`) only; English/Chinese words spoken inside Uyghur sentences are transliterated or missed.
- **Language ID (`tinylid`):** Always pass `lang="ug"` explicitly rather than `"auto"`.
- **Single-speaker dictionary set:** `dict_words` (`3.73%` CER) reflects one speaker's voice; generalization to other voices on isolated single words has not been separately measured.

## License & Attribution

Licensed under the **[Apache License 2.0](LICENSE)**. Full third-party model, runtime, and dataset attributions are listed in [NOTICE](NOTICE).
