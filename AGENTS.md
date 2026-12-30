# AGENTS.md — tinyasr-uyghur Agent Operating Rules

## 1. Delegation & Token-Efficiency Rule
- Keep the main **Carbon** session focused on high-level architecture, design decisions, code review, tricky PyTorch/QAT debugging, and synthesizing results.
- Delegate routine execution — fetching metadata/scripts, reading long upstream files, writing/running inspection scripts, scaffolding folders, and writing boilerplate/tests — to subagents using lighter models:
  - **`Gemini Helium (Medium)` / `Gemini Helium (High)`**: Fast file/repo inspection, metadata fetching, dataset exploration, and simple utility scripts.
  - **`Gemini Neon (Medium)`**: Standard Python/JS/TS coding, data pipelines, scripts, notebooks, and unit tests.

## 2. Environment & Compute Constraints
- **Local Machine (`x86_64` Intel Mac, macOS):**
  - Python 3.12 inside `.venv` (`python3 -m venv .venv`).
  - **No Homebrew** (Intel bottles dropped). Install packages via `.venv/bin/pip` only (use `--only-binary=sentencepiece` if installing `sentencepiece`).
  - **Hard Local Rule:** **NEVER** download large model weights (`.safetensors`, `.tzf`, `.tzf.gz`, `.pt`) or audio archives locally. Fetch only metadata, configs, tokenizers, and `train/**` scripts locally.
- **Training Compute (Google Colab L4 24 GB VRAM + 5 TB Google Drive):**
  - Raw CV 28.0 archive lives at `MyDrive/tinyasr-uyghur/raw/1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz`.
  - **Always extract raw audio archives to Colab's local SSD (`/content/`)** for fast I/O — never extract tarballs inside Google Drive.
  - Persist prepared manifests/tokenizer (`MyDrive/tinyasr-uyghur/data/`), resumable checkpoints/logs (`MyDrive/tinyasr-uyghur/exp/`), and final exports/eval reports (`MyDrive/tinyasr-uyghur/export/`).

## 3. Uyghur (`ug`) Orthography Guardrails
- **Arabic Script (`UEY` / `ug-Arab`) ONLY for Arabic targets:**
  - Drop `ug-Cyrl` and non-Uyghur Arabic characters/diacritics.
  - Apply strict Unicode normalization (NFC, decompose/map Arabic Presentation Forms `U+FE70..U+FEFF` to standard Uyghur codepoints, enforce canonical Uyghur codepoints such as `ھ` `U+06BE` vs `ه` `U+0647`, `ې` `U+06D0`, `ۆ` `U+06C6`, `ۈ` `U+06C8`, and consistent word-initial/hiatus hamza `ئ` `U+0626`).
- **Strict ULY 2008 (`ug-Latn`) when Latin is used:**
  - Vowels: `a, e, o, u, ö, ü, ë, i` (**never** `ä`, `é`, `ǒ`).
  - Apostrophe disambiguation preserved strictly: `n'g` vs `ng`, `g'h` vs `gh`, `s'h` vs `sh`, and hiatus apostrophes.
- **Punctuation Preservation:**
  - Preserve clean punctuation (`،`, `؟`, `؛`, `.`, `!`, `-`) where present so TinyASR learns native punctuation cleanly without cross-corpus pollution.
