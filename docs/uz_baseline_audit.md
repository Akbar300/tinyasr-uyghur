# Phase 0 Audit: Upstream TinyASR Baseline, Turkic Pack Inventory & Training/Runtime Code Review

> **Scope:** Local static audit of `TelegramMessenger/TinyASR` (`upstream/TinyASR/`) and `dkaraush/tinyasr` (`upstream/dkaraush-tinyasr/`) to select the optimal warm-start architecture, verify licensing compatibility, and identify upstream training/export edge cases before launching Colab L4 GPU runs for Uyghur (`ug`).

---

## 1. License & Attribution Audit

All upstream code, runtime weights, float32 checkpoints, and target Uyghur speech corpora are permissively licensed and fully compatible with publishing the resulting `ug.tzf.gz` runtime model and fine-tuning scripts under **Apache-2.0**.

| Component | Upstream Source | License | Key Attribution / Compliance Requirements |
| :--- | :--- | :--- | :--- |
| **TinyASR Models & Checkpoints** | `TelegramMessenger/TinyASR` (`upstream/TinyASR/LICENSE`, `README.md:265-274`) | **Apache-2.0** | Covers both quantized `models/*.tzf.gz` and `checkpoints/float32/*` (`model.safetensors` and `model.dequantized.safetensors`). |
| **Upstream Training Corpus** | ESPnet [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (`README.md:269`) | **CC BY 3.0** | Upstream TinyASR models were trained primarily on YODAS v3; retain attribution in model card / `NOTICE`. |
| **Uzbek Pack Attribution** | [kotib.ai](https://kotib.ai/) (`README.md:274`) | Attribution | If `uz/model.safetensors` is used (e.g., Phase 3 A/B baseline), retain `kotib.ai` dataset/benchmark collaboration credit. |
| **Inference Runtime & WASM** | `dkaraush/tinyasr` (`upstream/dkaraush-tinyasr/LICENSE`) | **Apache-2.0** | Pure Rust + C API + WebAssembly SIMD128 runtime; zero external runtime dependencies. |
| **Voice Activity Detection** | [Silero VAD](https://github.com/snakers4/silero-vad) (`models/silero_vad.onnx.gz`, `README.md:269`) | **MIT** | Compatible with Apache-2.0; retain MIT copyright notice if redistributing `silero_vad.onnx.gz`. |
| **Common Voice Scripted Speech 28.0 (`ug`)** | Mozilla Common Voice 28.0 (`1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz`) | **CC0-1.0** | Public domain dedication; 468.55h Uyghur speech, no redistribution restrictions. |
| **THUYG-20** | OpenSLR [SLR22](https://www.openslr.org/22/) (Tsinghua CSLT) | **Apache-2.0** | ~20h studio read speech + clean/0 dB noise test sets; cleanly compatible with Apache-2.0. |

**Verdict:** Clean **Apache-2.0** redistribution chain for `ug.tzf.gz`, float32 checkpoints, and all `tinyasr-uyghur` training/evaluation code (with `NOTICE` citing `TelegramMessenger/TinyASR`, `dkaraush/tinyasr`, YODAS v3 CC BY 3.0, Silero VAD MIT, THUYG-20 Apache-2.0, and Common Voice 28.0 CC0-1.0).

---

## 2. Model Inventory: Turkic & Arabic-Script Comparison

Data verified directly from `upstream/TinyASR/checkpoints/manifest.json`, `upstream/TinyASR/checkpoints/float32/<pack>/config.json`, `upstream/TinyASR/README.md`, and `upstream/TinyASR/train/recipes/{zapformer_c6,zipformer_tdt}.json`.

| Pack | Format | Architecture (Recipe) | Weight Origin (`checkpoints/float32/<pack>/`) | Float32 Bytes | Runtime `.tzf.gz` | `n_langs` | `shared` / `lang_size` / `vocab` | `first_block_all` | `context` / `dec_conv2_k` | `lstm_hidden` | `text_config` Language Tags |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :---: | :---: | :---: | :--- |
| **`kk-ky`** *(Primary)* | `TZF7` | **Zapformer** 4-stack (`zapformer_v10` c6, `arch=1`) | **original** (`model.safetensors`) | 274,593,604 (261.9 MiB) | 36.0 MiB | 2 | `3104` / `0` / `3104` | `1` | `6` / `4` | `0` | `lang.0="kk"`, `lang.1="ky"` |
| **`tt-ba`** | `TZF7` | **Zapformer** 4-stack (`zapformer_v10` c6, `arch=1`) | **original** (`model.safetensors`) | 274,593,604 (261.9 MiB) | 36.0 MiB | 2 | `3104` / `0` / `3104` | `1` | `6` / `4` | `0` | `lang.0="tt"`, `lang.1="ba"` |
| **`tk`** | `TZF7` | **Zapformer** 4-stack (`zapformer_v10` c6, `arch=1`) | **original** (`model.safetensors`) | 266,192,700 (253.9 MiB) | 35.1 MiB | 1 | `2080` / `0` / `2080` | `1` | `6` / `4` | `0` | `lang.0="tk"` |
| **`uz`** *(A/B Baseline)* | `TZF3` | **Zipformer** 6-stack (`zipformer_v9a`) | **original** (`model.safetensors`) | 281,689,408 (268.6 MiB) | 32.6 MiB | 4 | `32` / `1024` / `4128` | `—` | `2` / `—` | `512` | `lang.0="en"`, `lang.1="uz-Latn"`, `lang.2="uz-Latin-Russian"`, `lang.3="uz-Cyrl"` |
| **`tr-az`** *(Disqualified)* | `TZF4` | **Zipformer** 6-stack (`zipformer_v9a`) | **dequantized** (`model.dequantized.safetensors`) | 243,784,616 (232.5 MiB) | 29.9 MiB | 2 | `32` / `1024` / `2080` | `—` | `2` / `—` | `512` | `lang.0="tr"`, `lang.1="az"` |
| **`fa`** *(Arabic-script ref)* | `TZF7` | **Zapformer** 4-stack (`zapformer_v10` c6, `arch=1`) | **original** (`model.safetensors`) | 257,791,772 (245.8 MiB) | 34.2 MiB | 1 | `32` / `1024` / `1056` | `0` | `6` / `4` | `0` | `lang.0="fa"` |
| **`ar`** *(Arabic-script ref)* | `TZF7` | **Zipformer** 6-stack (`zipformer_v9a`) | **dequantized** (`model.dequantized.safetensors`) | 243,784,616 (232.5 MiB) | 29.8 MiB | 12 | `32` / `1024` / `12320` | `—` | `2` / `—` | `512` | `lang.0="ar"` .. `lang.11="ar-MR"` |

### Architectural Deep Dive: `kk-ky` (`zapformer_v10` c6) vs `uz` (`zipformer_v9a`)

1. **Why `tr-az` (and `ar`) are immediately disqualified:**
   Both ship only `model.dequantized.safetensors` (`weight_origin: "dequantized"` in `manifest.json`), meaning their weights have already suffered irreversible INT4/INT8 quantization noise and lack full-precision master weights for fine-tuning and subsequent QAT.
2. **Why `kk-ky` (`zapformer_v10` c6 / `TZF7`) is selected as the Primary warm-start donor:**
   - **Modern 4-Stack Causal Zapformer Encoder (`zapformer_c6.json`):** `num-encoder-layers="3,4,12,4"`, `downsampling-factor="1,2,4,2"`, `encoder-dim="256,384,512,384"`, `feedforward-dim="1024,1536,1536,1536"`, `cnn-module-kernel="31,31,0,31"`, `num-heads=4`, `query-head-dim=48`, `value-head-dim=64`, `pos-head-dim=4`. Stronger capacity at the 4× downsampled bottleneck (12 layers at dim 512) with 320 ms streaming chunks (`chunk=16`, `left_context=128`).
   - **Stateless Gated-Conv1d Decoder (`context=6`, `dec_conv2_k=4`, `lstm_hidden=0`):** Replaces the recurrent 512-dim LSTM decoder of Zipformer v9a with a wider 6-token causal conv context, yielding cleaner streaming/second-pass beam search and lower decode latency in Rust/WASM.
   - **Pruned TDT (`tdt-prune-range=10`):** `zapformer_c6.json:29` enables pruned Token-and-Duration Transducer loss (`durations=0,1,2,3,4`), drastically reducing joiner VRAM and speeding up training steps compared to `zipformer_v9a`'s unpruned TDT.
   - **Compiled Encoder Optimization (`--zap-compile-enc 1`):** As documented at `zapformer_v10/train.py:506`, per-layer `torch.compile(default, dynamic=True)` on `ZapformerEncoderLayer` runs **1.53× faster** and saves **8.8 GB VRAM** — a decisive advantage on a 24 GB Colab L4 GPU.
   - **Native QAT & Shape-Inferred `TZF7` Export:** Supports `V5_FREEZE_DEC_JOIN=1` + `all=4g64,join=8,dec=8,embed=8` QAT out of the box and exports via `export_tzf_zapformer.py` directly from tensor shapes (no brittle `pos_dim` metadata dependency).
   - **Acoustic Proximity:** Kazakh (`kk`) and Kyrgyz (`ky`) are Central Asian Turkic languages sharing front/back vowel harmony (`ö/ü`), uvulars (`q/ğ`), and agglutinative prosody with Uyghur, while `kk-ky/model.safetensors` is an **original** float32 checkpoint (261.9 MiB).
3. **Role of `uz` (`zipformer_v9a` / `TZF3`):**
   Uzbek is Karluk Turkic (closest lexical/phonological sister to Uyghur) and has an **original** float32 checkpoint (`281.7 MB`), but runs on the older 6-stack Zipformer (`2,2,3,3,3,2`, `downsampling=1,2,4,8,4,2`, `context=2`, `lstm_hidden=512`, unpruned TDT). It is retained strictly as an **optional Phase 3 THUYG-20 A/B comparison baseline** to validate whether Karluk acoustic proximity ever outweighs Zapformer v10's architectural advantages.

---

## 3. Direct Code Audit: `run.py`, `--partial-init`, Resume, QAT & Export

### 3.1 Exact `--partial-init` (`--v5-init`) Execution Trace

1. **`train/run.py:52-53`:** `if a.init and not a.start_step:` requires a positive `--start-step` when `--init` is passed.
2. **`train/run.py:69-78`:** When `--partial-init` is set, `run.py` rewrites the launch arguments:
   - Sets `args['v5-init'] = str(a.exp_dir / 'init.pt')`.
   - Resets `start-batch` to `0`, computes `steps = a.end_step - a.start_step`, and sets `v5-max-steps = steps`, `v5-steps-per-epoch = steps`, `v5-cooldown = f'{steps-a.cooldown},{a.cooldown},1e-5'`.
3. **`train/run.py:91-94`:** Invokes `train/checkpoint.py` to convert the input `.safetensors` or `.pt` into `exp_dir/init.pt` (a slim `{"model": state_dict, ...}` float32 `.pt` file).
4. **`train/zapformer_v10/train.py:1649-1656`** (and identically in **`train/zipformer_v9a/train.py:1490-1495`**):
   ```python
   if params.v5_init:
       src = torch.load(params.v5_init, map_location="cpu", weights_only=True)
       src = src.get("model", src)
       own = model.state_dict()
       keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
       res = model.load_state_dict(keep, strict=False)
   ```
   When adapting a multi-language donor (`kk-ky` `vocab=3104` or `uz` `vocab=4128`) to a 1-language `ug-Arab` target (`vocab=1056`), shape-filtering **automatically skips** vocab-dependent tensors (`decoder.embedding.weight`, `joiner.output_linear.{weight,bias}`, `simple_am_proj.*`, `simple_lm_proj.*`).

### 3.2 Four Critical Upstream Gotchas Caught in Code Review

#### Gotcha 1: Fixed-Shape `lang_embed.weight` (`[16, d0]`) & `lang_dec.weight` (`[16, 512]`) Trap
- In `zapformer_v10/train.py:1610-1613`, `lang_embed` (`[16, d0]`) and `lang_dec` (`[16, 512]`) always have 16 fixed rows regardless of `n_langs`.
- Because `16 == 16`, raw `--v5-init` blindly copies all 16 rows from the donor. For `uz`, row `0` is **English (`lang.0="en"`)**, *not* Uzbek (`lang.1="uz-Latn"`). For `kk-ky`, row `0` is `kk` and row `1` is `ky`.
- Worse: if initializing from a **1-language** donor with `vocab=1056` (such as `fa`), `decoder.embedding.weight` (`[1056, 512]`) and `joiner.output_linear.{weight,bias}` (`[1056, 512]` / `[1056]`) have **identical shapes** to `ug`, so raw `--v5-init` would silently load Persian BPE rows `32..1055` onto unrelated Uyghur BPE IDs!

#### Gotcha 2: Loss of Shared Rows `0..31` Calibration
- Tokens `0..31` (`<blk>`, `<sos/eos>`, `<unk>`, `▁`, `, . ? ! : … — -`, `<eou>`, `« »`, `% $ & + / № € £`) are **100% identical** across `kk-ky`, `uz`, `tr-az`, and `fa` (`v5tok.py:15-19`).
- Because `3104 != 1056` (or `4128 != 1056`), raw `--v5-init` discards the entire `decoder.embedding.weight` and `joiner.output_linear.{weight,bias}` tensors, throwing away well-calibrated `<blk>`, `▁`, punctuation, and `<eou>` weights in rows `0..31` (while `joiner.duration_linear.{weight,bias}` `[5, 512]` / `[5]` is a separate module and *is* preserved).
- **Solution:** Build a surgical initializer (`scripts/prepare_init_ckpt.py`) that copies the encoder backbone + `decoder.conv*` + `joiner.{encoder_proj,decoder_proj,duration_linear}`, slices and preserves shared rows `0..31` in `decoder.embedding` and `joiner.output_linear` (and `simple_{am,lm}_proj` if present), maps the donor's Turkic language embedding (e.g., mean of `kk` row 0 and `ky` row 1, or `uz-Latn` row 1) into target row `0` of `lang_embed`/`lang_dec`, and cleanly initializes Uyghur BPE rows `32..1055`.

#### Gotcha 3: Colab Multi-Session Resume Blocker in `train/run.py:88`
- `train/run.py:88-89` explicitly refuses to run on a non-empty `exp_dir`:
  ```python
  if a.exp_dir.exists() and any(a.exp_dir.iterdir()):
      p.error('Use an empty experiment directory; this example does not resume optimizer state')
  ```
- On Google Colab (where L4 sessions disconnect after ~12h), `run.py` cannot resume training.
- **Solution:** Use `run.py` (or `scripts/colab_train_runner.py`) only to generate `launch.json` / start step 0, and for any subsequent resume call `zapformer_v10/train.py` directly with `--start-batch N` (without `--v5-init`). `load_checkpoint_if_available()` (`zapformer_v10/train.py:887-915`) loads `checkpoint-N.pt` with full `model`, `model_avg`, `ScaledAdam` optimizer, `Eden` LR scheduler, and `GradScaler` state.

#### Gotcha 4: `ImportError` Bug in Upstream `train/export_tzf_zapformer.py:19` (and `export_tzf2.py` `pos_dim`)
- `upstream/TinyASR/train/export_tzf_zapformer.py:19` executes:
  ```python
  from model_io import load_model_state  # noqa: E402
  ```
- However, `upstream/TinyASR/train/model_io.py` (94 lines) **only defines `read_tzf()`** and never defines `load_model_state` — causing an immediate `ImportError` at export time!
- **Required Fix (15 lines in our export wrapper / patched `model_io.py`):**
  ```python
  def load_model_state(path: str) -> dict:
      p = Path(path)
      if p.suffix == ".safetensors":
          from safetensors.torch import load_file
          sd = load_file(str(p))
      else:
          import torch
          ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
          sd = ckpt.get("model", ckpt)
      out = {}
      for k, v in sd.items():
          k = k[7:] if k.startswith("module.") else k
          k = k.replace(".parametrizations.weight.original", ".weight")
          out[k] = v
      return out
  ```
- *(Secondary Zipformer note)*: If running the optional `uz` Zipformer v9a A/B baseline, `train/support/export_tzf2.py:132` reads `c["pos_dim"]` from the checkpoint dict; `train/checkpoint.py` strips training hyperparameters when averaging, causing `KeyError: 'pos_dim'` unless hyperparams are preserved or passed explicitly. Zapformer's `export_tzf_zapformer.py` avoids this entirely by inferring all dimensions from tensor shapes.

---

## 4. `dkaraush/tinyasr` Native Rust & WebAssembly Compatibility Audit

Auditing `upstream/dkaraush-tinyasr/` confirms that a `TZF7` `ug.tzf.gz` Zapformer model requires **zero Rust library code changes** for native or WASM inference:

| Module / File | Exact Lines | Verified Behavior for Uyghur (`ug`, Arabic Script) |
| :--- | :--- | :--- |
| **`src/model.rs`** | `L292-301`, `L1491-1492` | Accepts `TZF1`..`TZF7`; detects Zapformer via `text["arch"] == "zapformer" \|\| cfg["arch"] == 1` and dispatches to `src/zapformer.rs`. |
| **`src/model.rs`** | `L1423-1448`, `L1623` | `file_langs()` dynamically parses `lang.0 = "ug"` and `lang.0.own` directly from the `.tzf` text header — no hardcoded language enum or recompilation required. |
| **`src/text.rs`** | `L29-48` | `words()` joins UTF-8 SentencePiece tokens natively (`▁` starts a word; punctuation attaches to the preceding word; `EOU_TOKEN = 12` is filtered out). |
| **`src/text.rs`** | `L224-227`, `L245-247` | **Built-in Arabic/Persian punctuation support:** `is_end()` already recognizes `؟` (`U+061F`) alongside `. ? ! …`, and `trim_trail()` already strips `،` (`U+060C`) and `؛` (`U+061B`) alongside `, ; : — – -`. |
| **`src/tinypar.rs`** | `L355-358` | `lang_id("ug")` safely falls back to `unwrap_or(0)` (generic `<unk>` language embedding) without panicking when `ug` is absent from `tinypar.tpar.gz`'s `lang_list`. |
| **`web/index.html`** | `L33`, `L279-284`, `L372` | Output container `#out` already sets `unicode-bidi: plaintext; text-align: start;` for automatic per-line RTL rendering of Arabic-script text. Adding Uyghur to the browser demo is a **3-line JS edit** (`MODELS` array entry `{ file: "ug.tzf", name: "Uyghur", langs: ["ug"], mb: 35.0 }` + optional `MODEL_OF` entry). |
