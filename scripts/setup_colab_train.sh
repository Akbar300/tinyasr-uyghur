#!/usr/bin/env bash
# Fresh Colab GPU machine with Drive mounted -> ready to train. Run setup_colab_label.sh first (libtinyasr, ffmpeg).
set -euo pipefail
D=/content/drive/MyDrive/tinyasr-uyghur
cd /content
echo "[1/4] python packages"
pip -q install lhotse safetensors sentencepiece huggingface_hub soundfile \
  kaldialign tensorboard dill pypinyin typeguard lilcom cytoolz intervaltree tabulate graphviz
python3 - <<'P'
import importlib.metadata as md, pathlib, re, subprocess, sys, urllib.parse, urllib.request, torch
tv = ".".join(torch.__version__.split("+")[0].split(".")[:2]); py = f"cp{sys.version_info[0]}{sys.version_info[1]}"
page = urllib.request.urlopen("https://k2-fsa.github.io/k2/cuda.html", timeout=60).read().decode()
urls = [u for u in re.findall(r'href="([^"]+\.whl)"', page)
        if f"cuda{torch.version.cuda}.torch{tv}" in urllib.parse.unquote(u) and f"-{py}-{py}-" in u and "x86_64" in u]
assert urls, f"no k2 wheel for torch {torch.__version__} cuda {torch.version.cuda} {py}"
url = sorted(urls, key=lambda u: re.search(r"dev(\d+)", u)[1])[-1]
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps", urllib.parse.urljoin("https://k2-fsa.github.io/k2/", url)], check=True)
print("k2", md.version("k2"), "torch", torch.__version__)
P
[ -d icefall ] || git clone -q --depth 1 https://github.com/k2-fsa/icefall.git
python3 - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("TelegramMessenger/TinyASR", local_dir="/content/TinyASR", allow_patterns=["train/**"])
P
echo "[2/4] upstream patches (see the tinyasr-colab-training skill)"
python3 - <<'P'
from pathlib import Path
def patch(path, pairs):
    s = Path(path).read_text()
    for old, new, n in pairs:
        if new in s: continue
        assert s.count(old) == n, (path, old, s.count(old))
        s = s.replace(old, new)
    Path(path).write_text(s)
T = "/content/TinyASR/train/"
patch(T + "zapformer_v10/train.py", [
    ("sampler=train_dl.sampler", "sampler=None if params.v5_mix else train_dl.sampler", 3),
    ("train_cuts = _CS.mux(*srcs, weights", "train_cuts = srcs[0] if len(srcs) == 1 else _CS.mux(*srcs, weights", 1),
    ('torch.load(params.v5_init, map_location="cpu", weights_only=True)', 'torch.load(params.v5_init, map_location="cpu", weights_only=False)', 1)])
patch(T + "checkpoint.py", [("weights_only=True", "weights_only=False", 1)])
P
python3 - <<'P'
import subprocess, sys
r = subprocess.run([sys.executable, "-c", "import k2"], capture_output=True, text=True)
if r.returncode:
    print("k2 import failed:\n" + r.stderr[-1500:]); sys.exit(1)
P
(cd TinyASR/train && PYTHONPATH=/content/icefall:/content/TinyASR/train/support:/content/TinyASR/train/support/tdt \
  python3 zapformer_v10/train.py --help >/dev/null)
echo "[3/4] restore audio and manifests from Drive"
mkdir -p audio_16k manifests
cp -n "$D"/data/manifests/* manifests/ || true
[ -d tok_ug ] || cp -r "$D/data/tok_ug" tok_ug
for t in "$D"/data/audio_16k_shards/audio_16k_*.tar; do
  f=.restored_$(basename "$t"); [ -e "$f" ] || { tar -xf "$t" -C audio_16k; touch "$f"; echo "  $(basename "$t")"; }
done
[ -e .restored_v21 ] || { python3 - <<'P'
import sys; sys.path.insert(0, "/content/tinyasr-uyghur/scripts")
from pathlib import Path
import build_v2_1_data as b
assert b.unpack_v2_1_cache(Path("/content/drive/MyDrive/tinyasr-uyghur/data/v2_1"), content_root=Path("/content"), manifest_dir=Path("/content/manifests"))
P
touch .restored_v21; }
for n in dict_16k cv28_v22_16k; do [ -e .restored_$n ] || { tar -xf "$D/data/v2_2/$n.tar" -C /content; touch .restored_$n; echo "  $n"; }; done
cp "$D"/data/v2_2/*.jsonl.gz "$D"/data/v2_2/mix_v2_2_s?.json manifests/
echo "[4/4] check"
python3 - <<'P'
import gzip, json, os, sys
M = "/content/manifests/"; bad = 0
files = [*json.load(open(M + "mix_v2_2_s2.json")), *(M + n + ".jsonl.gz" for n in ("cv28_dev", "cv28_test", "folk_test_400", "dict_test_500", "cv28_bedside_test_300"))]
for f in files:
    if not os.path.exists(f): print("  MISSING FILE", f); bad += 1; continue
    p = [json.loads(l)["recording"]["sources"][0]["source"] for l in gzip.open(f, "rt")]
    miss = sum(not os.path.exists(x) for x in p); bad += miss > 0
    print(f"  {os.path.basename(f)}: {len(p)} clips, {miss} wavs missing")
for n in ("cv28_test_300", "cv28_unseen_400", "thuyg20_test_300", "thuyg20_noise_300"):
    if not os.path.exists(f"/content/{n}.jsonl"): print("  MISSING TEST LIST", n); bad += 1
sys.exit(bad and 3)
P
echo "TRAIN SETUP DONE"
