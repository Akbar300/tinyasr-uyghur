---
name: tinyasr-wasm-and-anatil-deploy
description: Build single-threaded and multi-threaded SIMD128 WebAssembly binaries from dkaraush/tinyasr with the v2.1 Uyghur FFI patch on Colab, upload assets to Cloudflare R2 (media.anatil.app/asr/), and safely add new models to anatil-studio/asr-test.html.
---

# TinyASR WASM Build & Ana Til Web Deploy Runbook

End-to-end procedure for shipping a new `ug-vX.Y.tzf.gz` model and multi-threaded WebAssembly binaries to `https://anatil.app/asr-test.html` without overwriting the site or keeping large weights in git.

## 1. Colab Kernel Safety (No Collisions or Hangs)
- **Colab's Jupyter kernel executes one cell at a time.** Never run a separate background poller alongside `colab exec` commands; if you need to wait on a running job, check `/content/v2_0_pipeline.log` with a **hard local Python wall-clock timeout**:
  ```python
  import subprocess
  r = subprocess.run(
      ["/Users/akbar/.local/bin/colab", "exec", "-s", "tinyasr-gpu", "--timeout", "25"],
      input=code, text=True, capture_output=True, timeout=35,
  )
  ```
- **Never run heavy Rust/WASM builds while CPU eval (`eval_asr.py`) or GPU training is finishing** unless you have spare vCPUs and RAM. Wait for `ALL_DONE_*.ok` (or `eval_asr.py` exit) first.

## 2. Build All 4 WASM Binaries on Colab (`dkaraush/tinyasr` + `v21_ffi.patch`)
1. Apply the Uyghur v2.1 FFI patch (`tinyasr_set_vad_thresholds`, `tinyasr_session_set_phrases`, `tinyasr_file_set_phrases`) cleanly:
   ```bash
   cd /content/dkaraush-tinyasr
   git apply --check /content/tinyasr-uyghur/web/dkaraush_tinyasr_v21_ffi.patch && \
     git apply /content/tinyasr-uyghur/web/dkaraush_tinyasr_v21_ffi.patch
   ```
   *(If already applied, `--check` will fail — check with `git grep tinyasr_session_set_phrases` first so it's idempotent.)*
2. Install Rust stable + **nightly** (`rust-src` is required for `-Z build-std=std,panic_abort` multi-threaded WASM builds):
   ```bash
   if ! command -v cargo >/dev/null 2>&1; then
     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
   fi
   source "$HOME/.cargo/env"
   rustup target add wasm32-unknown-unknown
   rustup toolchain install nightly --profile minimal --component rust-src
   rustup target add wasm32-unknown-unknown --toolchain nightly
   ```
3. Run upstream `web/build.sh`:
   ```bash
   cd /content/dkaraush-tinyasr
   bash web/build.sh
   ls -lh web/tinyasr*.wasm
   ```
   This emits all 4 binaries:
   - `web/tinyasr.wasm` (single-threaded SIMD128)
   - `web/tinyasr-relaxed.wasm` (single-threaded Relaxed-SIMD)
   - `web/tinyasr-mt.wasm` (multi-threaded SIMD128, requires `COOP/COEP`)
   - `web/tinyasr-mt-relaxed.wasm` (multi-threaded Relaxed-SIMD, requires `COOP/COEP`)
4. Persist them to Drive:
   ```bash
   mkdir -p /content/drive/MyDrive/tinyasr-uyghur/export/wasm
   cp -f /content/dkaraush-tinyasr/web/tinyasr*.wasm /content/drive/MyDrive/tinyasr-uyghur/export/wasm/
   ```

## 3. Upload Assets to Cloudflare R2 (`r2:anatil-assets/asr/`)
- **Never commit `.tzf.gz` or `.wasm` binaries to `tinyasr-uyghur` or `anatil-studio`.**
- Download the 4 `.wasm` files + new `ug-vX.Y.tzf.gz` from Drive/Colab to `/tmp/asr_upload/` (temporary only, delete immediately after upload), then push via `rclone`:
  ```bash
  mkdir -p /tmp/asr_upload
  # download ug_v2.0.tzf.gz -> /tmp/asr_upload/ug-v2.0.tzf.gz and tinyasr*.wasm -> /tmp/asr_upload/
  rclone copy /tmp/asr_upload/ r2:anatil-assets/asr/ --progress
  rm -rf /tmp/asr_upload
  rclone ls r2:anatil-assets/asr/
  ```
- Verify live CORS + HTTP 200 on `https://media.anatil.app/asr/ug-v2.0.tzf.gz` and `tinyasr-mt-relaxed.wasm`:
  ```bash
  curl -sI -H "Origin: https://anatil.app" https://media.anatil.app/asr/ug-v2.0.tzf.gz | head -n 10
  ```

## 4. Safely Update `anatil-studio/asr-test.html`
- **Always `git pull` first** in `/Users/akbar/Desktop/anatil-studio`!
- **NEVER overwrite `asr-test.html` or touch `index.html`, `games.html`, `build/`, `content/`, or `src/`.**
- **Only add the new model entry to `MODELS`** (keeping `v1.1` / `v1.0` entries intact so users can A/B compare).
- **Keep `lang="ug"` pinned** (never default to `"auto"` — `tinylid.bin.gz` has no `"ug"` class).
- **Verify before committing & pushing:**
  ```bash
  cd /Users/akbar/Desktop/anatil-studio
  python3 -c 'import json; json.load(open("vercel.json"))'
  python3 build/check.py   # must end with "all checks passed"
  git add asr-test.html && git commit -m "Add TinyASR Uyghur v2.0 to unlisted asr-test.html" && git push origin main
  ```
- Confirm `https://anatil.app/asr-test.html` serves `HTTP/2 200` and includes `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`.
