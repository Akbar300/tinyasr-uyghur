#!/usr/bin/env bash
# Fresh Colab machine -> ready for scripts/label_podcasts.py (needs Drive mounted; no training tools).
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
pip -q install silero-vad transformers accelerate soundfile
command -v ffmpeg >/dev/null || { apt-get -qq update; apt-get -qq install -y ffmpeg; }
command -v cargo >/dev/null || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
L=/content/dkaraush-tinyasr
[ -d "$L" ] || git clone --depth 1 https://github.com/dkaraush/tinyasr.git "$L"
sed -i 's/crate-type = \["rlib", "staticlib"\]/crate-type = ["rlib", "staticlib", "cdylib"]/' "$L/Cargo.toml"
(cd "$L" && cargo build --release --features c-api)
ls -l "$L/target/release/libtinyasr.so" "$L/models/silero_vad.onnx.gz"
echo "LABEL SETUP DONE"
