---
name: tinyasr-colab-training
description: Run, debug, and auto-resume TelegramMessenger/TinyASR Zapformer v10 training, INT4 QAT, TZF7 export, and libtinyasr FFI evaluation on Google Colab GPUs (T4/L4/A100) using the local zero-token watchdog.
---

# TinyASR Zapformer v10 Training on Google Colab

Battle-tested runbook and gotchas from training `tinyasr-uyghur` (`ug-Arab`, `TZF7`, `arch=1`) end-to-end on Colab.

## 1. Environment & Dependency Gotchas (Colab Python 3.13 + CUDA 13.0)
- **Never run bare `pip install k2 -f https://k2-fsa.github.io/k2/cuda.html`:** On Python 3.13 it silently installs ancient `k2 0.3.0` (`cp38`), causing `ModuleNotFoundError: No module named '_k2'`.
  - Always scrape `https://k2-fsa.github.io/k2/cuda.html` for the exact `cuda13.0.torch2.14.0-cp313-cp313` wheel (matching Colab's Python/CUDA/Torch major.minor) and install with `--no-deps`.
  - If PyTorch differs by a patch version (e.g., `2.14.1` vs `2.14.0`), relax `k2/__init__.py` line 7 to compare `major.minor` and verify `k2.rnnt_loss_smoothed` CUDA fwd+bwd passes.
- **Install full `icefall` runtime deps** (when installing `icefall` with `--no-deps`):
  `kaldialign tensorboard dill pypinyin typeguard lilcom cytoolz intervaltree tabulate graphviz`
- **Hard gate before training:** Run `zapformer_v10/train.py --help` with `PYTHONPATH=/content/icefall:/content/TinyASR/train/support:/content/TinyASR/train/support/tdt` to catch any missing dependency before starting a multi-hour job.

## 2. Mandatory Upstream Patches
1. **Donor scalar norm squeeze (`scripts/prepare_init_ckpt.py`):**
   - Original `kk-ky/model.safetensors` stores **141 scalar parameters** (`ballast_frames`, `ballast_rms`, `eps`, `g`, `offset`, `scale`) as shape `(1,)`, while PyTorch `zapformer_v10` expects `()`.
   - Raw `--v5-init` silently drops all 141 norms and **collapses the encoder to constant blank output (`100% CER`)**!
   - Always squeeze `(1,) -> ()` for those 6 suffixes and verify `train.py` logs **`574/574 tensors loaded, 0 new: []`**.
2. **`TinyASR/train/zapformer_v10/train.py`:**
   - **Single-source `mix.json`:** Newer `lhotse` asserts `len(sources) > 1` in `CutSet.mux()`. Patch to:
     `train_cuts = srcs[0] if len(srcs) == 1 else _CS.mux(*srcs, weights=list(mix.values()), seed=params.seed)`
   - **Checkpoint saving on `v5_mix`:** Newer `lhotse` raises `RuntimeError` when calling `DynamicBucketingSampler.state_dict()` on lazy `.repeat()` manifests. Pass `sampler=None if params.v5_mix else ...` to `save_checkpoint` and `save_checkpoint_with_global_batch_idx`.
3. **`TinyASR/train/checkpoint.py`:** PyTorch 2.6+/2.14 defaults to `weights_only=True`, failing on `pathlib._local.PosixPath`. Replace with `weights_only=False`.
4. **`export_ug_tzf.py`:** Export from **`epoch-1.pt`** (not `checkpoint-<end_step>.pt`, which is skipped whenever `end_step % save_every != 0`).
5. **`dkaraush/tinyasr/Cargo.toml`:** Add `"cdylib"` to `crate-type = ["rlib", "staticlib", "cdylib"]` so `cargo build --release --features c-api` emits `target/release/libtinyasr.so` for Python `ctypes` FFI (`scripts/tinyasr_ffi.py`).

## 3. GPU & CPU-RAM Tuning (Preventing OOM Kills)
- **Precision detection:** Never trust `torch.cuda.is_bf16_supported()` alone on Turing (`T4`, `sm_75`). Gate `bf16` on `torch.cuda.get_device_capability(0)[0] >= 8`; use native `fp16` Tensor Cores on T4.
- **Recommended settings:**
  | Setting | L4 / A100 (≥22 GB VRAM) | T4 (16 GB VRAM / 12 GiB RAM / 2 vCPU) |
  | :--- | :---: | :---: |
  | `use-bf16` / `use-fp16` | `1` / `0` | `0` / `1` |
  | `zap-compile-enc` | `0` *(TorchDynamo crashes on Colab PyTorch 2.14.1 dynamic shapes)* | `0` |
  | `max-duration` | `320` *(L4 22 GiB safe cap without compile + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; `550` OOMs post-valid)* | `180` |
  | `V5_MAX_CUTS` | `"320"` | `"48"` |
  | `tdt-budget` | `3.0e8` | `1.5e8` |
  | `num-workers` | `4` | `2` (prevents 12 GiB CPU RAM OOM creep) |
  | `v9-manual-gc` | `50` | `20` (prevents multi-hour GC leak) |
- **Never run CPU export/decode (`export_ug_tzf.py` + `libtinyasr.so`) concurrently with training on a 12 GiB T4 VM.**
- **Wrap `colab_train_runner.py` in a 5× in-VM retry loop** so transient OOMs auto-resume from the latest `checkpoint-<N>.pt` inside the same VM without losing mount state.

## 4. Drive Mount & Zero-Token Watchdog
- **Never `mkdir /content/drive/...` before `colab drivemount` succeeds.** A local directory at `/content/drive` blocks FUSE mounting. Wait for `data_prep_done.ok` before creating subdirs.
- **Colab's idle reaper watches the *Jupyter kernel*, not detached `nohup` processes.** Keep the VM alive for **0 AI tokens** using `scripts/watch_tinyasr.sh`:
  ```bash
  nohup caffeinate -di ./scripts/watch_tinyasr.sh tinyasr-gpu >/dev/null 2>&1 &
  tail -f ./tinyasr_watch.log
  ```
  It pings the kernel every **8 minutes**, logs GPU + latest batch loss, double-checks for 90s before stopping on exit/`ALL_DONE.ok`, and sends a macOS notification when finished.
- **Verify real decoded text early:** Always export an early checkpoint (e.g. step 500) to `.tzf.gz` and decode 5 dev utterances through `libtinyasr.so` before waiting hours—confirming non-empty `UEY` text, punctuation (`،`, `.`, `-`), and healthy RTF (`0.13–0.36×` on CPU).

## 5. Never Lose Ephemeral `/content/` Prep Work Across VM Restarts
- **Always persist prepared datasets & manifests back to Drive (`MyDrive/tinyasr-uyghur/data/v<N>/`) as tar shards + `.jsonl.gz` manifests before starting GPU training** (just like `v1.0` persisted `audio_16k_000..003.tar` + `data_prep_done.ok`).
  - Never leave multi-minute CPU extractions (like streaming 12k clips from a 10.46 GB `.tar.gz`, FolkSpeech splits, or dual-teacher pseudo-labels) ONLY on Colab's ephemeral `/content/` SSD.
  - On a fresh VM, unpack a cached Drive tar shard directly to `/content/` in ~1–2 minutes instead of re-streaming/re-synthesizing for 20–60 minutes.
- **Avoid burning GPU compute units on long CPU-only data prep:** Whenever data prep takes >15 min and doesn't need a GPU, run it on a cheap CPU/high-RAM runtime first, save tar shards + `prep_done.ok` to Drive, then spin up L4/T4 strictly for GPU training/QAT.
- **Watchdog progress display:** When `build_*_data.py` is running before `train.py` starts, prefer checking `/content/*_pipeline.log` if its mtime is newer than `exp/*/log/log-*`, so the watchdog doesn't show stale log lines from an earlier session.
