# `tinyasr-uyghur` Native CLI & Browser WebAssembly SIMD128 Guide

Zero Rust library changes are required in [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) to run the exported `ug.tzf.gz` (`TZF7`, Zapformer v10 c6) model. Native Arabic/Uyghur punctuation (`،`, `؟`, `؛`) and RTL display (`unicode-bidi: plaintext`) work out of the box.

---

## 1. Build the Native Rust CLI (`dkaraush/tinyasr`)

```bash
git clone https://github.com/dkaraush/tinyasr.git
cd tinyasr
cargo build --release
```

Copy your exported `ug.tzf.gz` into `models/ug.tzf.gz` (alongside `models/silero_vad.onnx.gz` if using VAD) and transcribe a 16 kHz mono WAV file:

```bash
./target/release/tinyasr --model models/ug.tzf.gz --lang ug sample_16k.wav
```

---

## 2. Build the Browser WebAssembly SIMD128 Demo

Install the `wasm32-unknown-unknown` target (and nightly + `rust-src` if you also want the multi-threaded `tinyasr-mt.wasm` build):

```bash
rustup target add wasm32-unknown-unknown
# Optional (for multi-threaded WASM with SharedArrayBuffer):
rustup toolchain install nightly --component rust-src
rustup target add wasm32-unknown-unknown --toolchain nightly
```

Run the upstream WASM build script from the `dkaraush/tinyasr` checkout:

```bash
bash web/build.sh
```

---

## 3. Add Uyghur (`ug.tzf.gz`) to `web/index.html`

1. Copy your exported `ug.tzf.gz` into `dkaraush/tinyasr/models/ug.tzf.gz`.
2. Apply the unified patch from this repository:

```bash
git -C /path/to/dkaraush/tinyasr apply /path/to/tinyasr-uyghur/web/dkaraush_tinyasr_ug.patch
```

3. *(Optional)* Copy `web/uyghur_uly_converter.js` next to `web/index.html` to offer a live **UEY (Arabic) ↔ Strict ULY 2008 (Latin)** toggle:

```html
<script type="module">
  import { ueyToUly } from "./uyghur_uly_converter.js";
  // Example: convert recognized UEY text deterministically to Strict ULY 2008
  console.log(ueyToUly("ئەسسالامۇئەلەيكۇم، ياخشىمۇسىز؟"));
  // -> "essalamu'eleykum, yaxshimusiz?"
</script>
```

---

## 4. Serve Locally

Serve from the repository root of `dkaraush/tinyasr` (so `../models/ug.tzf.gz` resolves relative to `web/index.html`):

```bash
python3 -m http.server 8080
# Open http://localhost:8080/web/index.html
```

> **Tip for Multi-Threaded WASM (`tinyasr-mt.wasm`):** Browsers require Cross-Origin Isolation headers (`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`) to enable `SharedArrayBuffer`. Single-threaded SIMD128 (`tinyasr.wasm`) works over plain `http://localhost:8080` with no extra headers.
