# `tinyasr-uyghur` Post-v1.0 Roadmap (`v1.1` & `v2.0`)

> **Status:** `v1.0` (`CV 28.0` + `THUYG-20` + `SLR22 noise`) is actively training on Colab T4 (finishing ~8:00 AM EST). Do **not** interrupt `v1.0` — snapshot its `ug.tzf.gz` and `eval_report.md` cleanly as the baseline before starting `v1.1`.

---

## v1.0 — Baseline Release *(In Progress)*
- **Data:** Common Voice 28.0 (`ug-Arab`, 468.55h, CC0-1.0, speaker-disjoint) + THUYG-20 (~20h, Apache-2.0) + SLR22 `resource.tar.gz` ambient noise WAVs (`--pad-end`).
- **Artifacts (`MyDrive/tinyasr-uyghur/export/`):**
  - `ug.tzf.gz` (~34–36 MiB `TZF7`, INT4 group-64 encoder / INT8 decoder+joiner)
  - `eval_report.md` (streaming 320 ms + full-context `beam=4` across `cv28_test`, `thuyg20_test_clean`, `thuyg20_test_noise_0db`)
  - Reusable float32 base: `exp/ug_zap_v10_s2/soup_fp32.pt`

---

## v1.1 — Real-World Room & Noise Robustness *(~1.5–2 hrs on T4, Pure Apache-2.0)*
**Goal:** Improve accuracy on phone mics, room echo/reverb, background chatter, and 0 dB noisy speech while preserving `v1.0`'s clean `CV 28.0` CER/WER and punctuation F1 (`،`, `؟`, `.`).

### 1. New Data (Download to `/content/` SSD only — never into Drive)
- **OpenSLR SLR28 (`rirs_noises.zip`, 1.2 GiB, Apache-2.0):**
  - URL: `https://www.openslr.org/resources/28/rirs_noises.zip` (mirror: `openslr.trmal.net/resources/28/rirs_noises.zip`)
  - Contents: simulated & real Room Impulse Responses (RIRs) + point-source & isotropic background noises (16 kHz / 16-bit mono WAV).
  - *Strict hygiene:* **Never** touch THUYG-20 `test_noise.tar.gz` for training or augmentation.

### 2. Offline-Precomputed Noisy/Reverb Training View
- Take a stratified **~120h subset** of `cv28_train` (preserving speaker balance and punctuation distribution).
- Apply on `/content/` SSD (or `lhotse` `CutSet.perturb_volume` + `reverb_with_impulse_response` + `mix` with SLR28 point-source/isotropic noises):
  - **40%** clean original (keeps clean studio/read speech razor sharp)
  - **30%** RIR reverb only (room echo / distance mic simulation)
  - **30%** RIR + background noise mixed at random **SNR ∈ [5, 20] dB**
- Keep `--v5-pad-end 0.5,0.2,1.0,/content/noise_wavs` combining SLR22 + SLR28 noise pools.

### 3. Training & QAT Recipe (Starting From `v1.0`'s `soup_fp32.pt`)
- **Backup v1.0 first:** Copy `export/ug.tzf.gz` → `export/v1.0/ug_v1.0.tzf.gz` and `eval_report.md` → `export/v1.0/eval_report_v1.0.md`.
- **Float Polish (`22,000 → 24,500` steps, `~40 min` on T4):**
  - `mix_v1.1.json`: `{"cv28_train_clean.jsonl.gz": 0.50, "cv28_train_slr28_aug.jsonl.gz": 0.50}`
  - `--lr-scale 0.12`, `--cooldown 1500`, `num_workers=2`, `v9-manual-gc=20`, `max_duration=180`.
- **Model Soup (`23,500..24,500`) + INT4 Group-64 QAT (`24,500 → 25,500`, `~20 min` on T4):**
  - `V5_FREEZE_DEC_JOIN=1`, `--qat-scheme all=4g64,join=8,dec=8,embed=8`, `--lr-scale 0.08`.
- **Export & Compare:** Export `export/v1.1/ug_v1.1.tzf.gz` (from `epoch-1.pt`) and run the exact same 6-job FFI eval (`cv28_test`, `thuyg20_test_clean`, `thuyg20_test_noise_0db`).
- **Promote `v1.1` → `ug.tzf.gz`** only if `thuyg20_test_noise_0db` improves meaningfully with **≤ 0.2% absolute CER regression** on `cv28_test`.

---

## v2.0 — Conversational, Kids' & Domain Adaptation *(Highest Long-Term Leverage)*
1. **Check `facebook/omnilingual-asr-corpus` (`CC-BY-4.0`):** Inspect in Colab whether a `uig_Arab` subset exists (do not download blindly).
2. **Optional `mustafakali/UyZh-FolkSpeech` (~8.5h, `CC-BY-4.0`):** Add idiom/proverb coverage if CC-BY-4.0 attribution is acceptable in `NOTICE`.
3. **Teacher-Student Pseudo-Labeling (Biggest Accuracy Jump Beyond 500h):**
   - Collect CC-BY / owned conversational Uyghur, podcast, news, and **AnaTil / kids' speech** audio (strictly zero overlap with test speakers).
   - Run an Apache-2.0 teacher model (e.g., `ElgekAI/OmniASR-CTC-300M-Uyghur-UAS` or Whisper/MMS) to generate draft transcripts, filter through `src/uyghur_script` (`normalize_uey` + `validate_uey_transcript`) + confidence/agreement filtering.
   - Fine-tune from `v1.1`'s `soup_fp32.pt` with replay (`50%` pseudo-labeled new domain + `50%` clean punctuated `cv28_train`) so punctuation (`،`, `؟`, `.`) stays sharp.
4. **Explicitly Excluded:**
   - `gheyret/UQSpeechDataset` (single male speaker — voice bias risk)
   - `sarulab-speech/commonvoice22_sidon` (same CV speakers — test leakage risk)
   - `M2ASR` (unclear commercial/Apache-2.0 redistribution terms)
   - Non-commercial/synthetic repos (`sayiwen/aopcode-sarvinaz-*`, `piyazon/ug-tts-30k`, `Shramadeepd/uyghur-ASR-dataset`)
