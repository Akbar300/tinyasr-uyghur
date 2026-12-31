# `tinyasr-uyghur` v2.0 Architecture & Autonomous Execution Plan

## 1. Root-Cause Diagnosis (From Real Bedside Phone-Mic Testing)
1. **Unnormalized Log-Mel Energy Shift + Hard Silero VAD Gate (`0.50 / 0.35`):**
   - `dkaraush/tinyasr` (`src/fbank.rs`) uses raw unnormalized Kaldi log-mel energies (`--lab-cmvn 0`). A `-25 dB` quiet/bedside voice shifts all 80 mel bins down by `-5.76` log units, outside CV28/THUYG-20's `-20..-12 dBFS` training distribution.
   - Default Silero VAD (`vad_on=0.50 / vad_off=0.35`) excises quiet/whispery syllables as silence before full-context re-decode. Injecting `"vad_on": "0.22", "vad_off": "0.14"` into `TZF7` fixes this with zero Rust/WASM changes.
2. **Rigid Literary BPE Merges (`V5_BPE_DROPOUT=0.0`) + Zero Hesitation/Colloquial Exposure:**
   - Keep the exact 1,024-token `ug-Arab` BPE (`vocab=1056`, zero reset weights).
   - Enable `V5_BPE_DROPOUT="0.10"` in Stage 2.0-A to unlock compositional subword decoding for colloquial contractions (`چىقارغانتىم`), fast clitics (`بىر دەپ`), and phonetic tech loanwords (`ئەپنى`, `لىنكنى`), then return to `0.0` for Stage 2.0-B cooldown and QAT.
3. **Client-Side Mic & Decoding Defaults (`anatil-studio/asr-test.html`):**
   - Default browser `autoGainControl` + `noiseSuppression` + `echoCancellation` ON (`#mic-boost`), plus an in-worklet 70 Hz HPF + noise-floor-gated soft RMS AGC (capped at `8x` / `+18 dB`) and quiet-file normalization.
   - Default `#beam4` ON with `low_cpu=1` in live sessions (fast greedy partials + full `beam=4` + `ContextGraph` at pauses & Stop).
   - Wire `tinyasr_session_set_context` / `tinyasr_file_set_context` with default Uyghur conversational & phonetic tech hotwords.

## 2. Verified Open Uyghur Data Sources (Apache-2.0 / CC0-1.0 / CC-BY-4.0 Only)
- **`mustafakali/UyZh-FolkSpeech` (`CC-BY-4.0`, 8.47h, 7,936 clips):**
  - 4 native speakers (`S01..S04`), 953 daily conversational sentences & proverbs (`UYZH-S-*`, punctuated UEY) + 1,031 colloquial words/phrases (`UYZH-W-*`).
  - Partition strictly by immutable `id`: hold out 100 `UYZH-S-*` IDs × 4 speakers = **400 clips (`folk_test_400`)**; use ~7.9h for `folk_train` (stitch 2–3 same-speaker `UYZH-W-*` short words with `0.15–0.35s` pause + `، ` / `.`).
  - Add `CC-BY-4.0` attribution to `NOTICE`.
- **Common Voice 28.0 `other.tsv` (already in Drive tarball, `CC0-1.0`, ~38.8h raw -> ~26–30h verified):**
  - Strictly exclude all `cv28_dev` and `cv28_test` `client_id`s (0 speaker overlap).
  - Dual-teacher verification with **`UyCode/whisper-large-v3-turbo-uyghur`** (`MIT`, `ct2/fp16` via `faster-whisper`, `language="uz"`, `beam_size=3`) + **`tinyasr-uyghur v1.1`** (`libtinyasr.so`, `beam=4`).
  - Accept `prompt_ref` when `min(CER(whisper, ref), CER(v11, ref)) <= 0.06`; accept `normalize_uey(hyp_whisper)` when speaker paraphrased (`0.06 < CER <= 0.25`) AND `CER(whisper, v11) <= 0.04` with `avg_logprob >= -0.35`, `no_speech_prob < 0.40`, `compression_ratio <= 2.0`.
- **Common Voice 28.0 Speaker-Overflow Conversational & Loanword Mine (`CC0-1.0`, ~12–18h):**
  - Mine dropped speaker-disjoint `validated.tsv` clips (above `max_clips_per_speaker=300`, capped at <=150 extra/spk) containing greetings, colloquial contractions, questions (`؟`), discourse markers, and phonetic tech words.
- **Verified Absent / Excluded:** `facebook/omnilingual-asr-corpus` (no `uig`), `google/fleurs` (no `ug`), `espnet/yodas2` `ug000` (18/19 videos are mislabeled Saraiki/Urdu), `facebook/mms-1b-all` (CC-BY-NC), `UQSpeechDataset` (single speaker), `CV22` (leakage).

## 3. Offline 120h Acoustic Robustness Suite (`/content/v2_aug_wavs/`)
Stratified from 75% `cv28_train` + 25% (`folk_train` + `cv28_other_verified` + `cv28_conv_mined`):
1. **Quiet / Whispery Bedside Close-Mic (35% = ~42h):** Gain `-28..-10 dB`, pillow LPF (`2.4–3.8 kHz`) or breathy spectral tilt, synthetic fabric-rustle bursts + mic-handling transients + SLR28 room floor at SNR `3–15 dB`.
2. **Conversational Cadence Speed Perturbation & Turn Stitching (25% = ~30h):** Speed `{0.88, 0.90, 0.94, 1.06, 1.10, 1.14}`, gain `-18..+3 dB`, 35% two-sentence turn stitching (`<= 18s`) with `0.18–0.55s` ambient gap.
3. **Hard Low-SNR Noise (0–12 dB), Reverb & Mobile Codec (25% = ~30h):** SLR28 RIR + SLR28/SLR22 noise at `0–12 dB` SNR, gain `-20..+3 dB`, 50% mobile band-pass (`80..3600–5500 Hz`).
4. **Non-Lexical Hesitation / Breath / Lip-Smack `<blk>` Immunity (15% = ~18h):** Prepend/splice non-lexical breath/mic-thump/low-energy hesitation hums (`0.20–0.75s`) with zero added label tokens + gain `-24..+2 dB`.

## 4. Training Stages (Starting From `exp/ug_zap_v11_slr28/soup_fp32.pt`, Step `24,500`)
- **Stage 2.0-A (`exp/ug_zap_v20_s1`, `24,500 -> 29,500` on T4):** `--lr-scale 0.14`, `--cooldown 2000`, `V5_BPE_DROPOUT=0.10`, `--pad-end 0.55,0.25,1.1,/content/noise_wavs_v2`, mix `0.38 cv28 + 0.02 thuyg20 + 0.25 folk_and_conv + 0.35 v2_bedside_aug`.
- **Stage 2.0-B (`exp/ug_zap_v20_s2`, `29,500 -> 31,000` on T4):** `--lr-scale 0.08`, `--cooldown 1500`, `V5_BPE_DROPOUT=0.0`, 100% punctuated mix (`0.55 cv28 + 0.15 folk_sentences_punct + 0.30 v2_bedside_punct_only`) + 4-ckpt Model Soup -> `soup_fp32.pt`.
- **Stage 2.0-QAT (`exp/ug_zap_v20_qat`, `31,000 -> 32,200` on T4):** `--qat`, `V5_FREEZE_DEC_JOIN=1`, `V5_BPE_DROPOUT=0.0`, mix `mix_v2_s2.json`, `--lr-scale 0.08`, `--cooldown 1000`.
- **Export:** `export/v2.0/ug_v2.0.tzf.gz` (`--vad-on 0.22 --vad-off 0.14`) and `ug_v2.0_vad50.tzf.gz` (`--vad-on 0.50 --vad-off 0.35`).
- **Estimated Total Cost (T4):** ~3.3 hrs (~6.5 CU).

## 5. Promotion Gates vs `v1.1`
1. `cv28_test_300` (`beam=4`) Norm CER `<= 2.70%`; `cv28_test_30` (`streaming_320ms`) Norm CER `<= 3.00%`.
2. `cv28_test_300` (`beam=4`) Punct F1 `>= 87.0%`.
3. `cv28_bedside_test_300` (deterministic `-22..-28 dB` + pillow LPF + rustle): `>= 25%` relative CER reduction (or `>= 3.0%` abs improvement) over `v1.1`.
4. `folk_test_400`: `>= 15%` relative CER/WER reduction over `v1.1`.
5. `thuyg20_noise_300` (`beam=4`): `< 20.97%` CER and `<= +0.50%` abs vs `v1.1`.
