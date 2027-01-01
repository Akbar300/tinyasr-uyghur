#!/usr/bin/env python3
"""Train the end-of-turn head and attach it to an exported model, whose speech weights stay byte for byte the same.

Without a head live dictation ends a sentence after 1.6 s of silence; with one, after 0.48 s if the head says the speaker
has finished, else after 3 s. Features come from the decoder itself (``patch`` adds a C call), so training sees what the
app sees. Finished: a CV28 sentence with its end mark. Not finished: the same clips cut after an inner word, and real inner
pauses. Both kinds are cut and padded the same way, or the head would learn the cut and not the sentence.

  python3 scripts/eou_head.py patch --src /content/dkaraush-tinyasr      # then cargo build --release --features c-api
  python3 scripts/eou_head.py run                                        # features, training, attach, live test
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import os
import random
import re
import statistics
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SR, K, ENDS = 16000, 50, ".!؟?"
BASE, NAME, EXTRA = "v2.2c", "v2.2e", 0.08
MAX_FALSE_END = 0.03  # share of inner pauses that may be taken for an end

RUST_MODEL = """
    /// What the end-of-turn head sees for `audio`: HEAD_K encoder rows (right-aligned), how many are real, decoder output.
    pub fn head_features(&self, audio: &[f32], lang: usize) -> Option<(Vec<f32>, usize, Vec<f32>)> {
        let (enc, te) = self.encode_audio(audio, lang)?;
        let d = self.zap.as_ref().map_or_else(|| self.stacks.iter().map(|s| s.dim).max().unwrap_or(0), |z| z.enc_dim);
        if te == 0 || d == 0 || enc.len() < te * d {
            return None;
        }
        let mut dec = Decoding::new(self, lang);
        let toks = self.greedy(&enc, te, lang, &mut dec, 0);
        let n = te.min(HEAD_K);
        let mut last = vec![0.0; HEAD_K * d];
        last[(HEAD_K - n) * d..].copy_from_slice(&enc[(te - n) * d..te * d]);
        let mut ctx = vec![0u32; self.context];
        ctx.extend(toks.iter().map(|t| t.id).filter(|&i| i != 12));
        Some((last, n, self.decoder_y(&ctx)))
    }

    pub fn has_head(&self) -> bool {"""
RUST_FFI = """/// Training only: the head's inputs for a turn. Returns the real encoder rows (0: too short or a buffer too small); dims
/// gets the encoder and decoder widths; p gets the head's answer, -1 without one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_head_features(m: *const Models, pcm: *const f32, n: usize, enc: *mut f32, enc_cap: usize,
    dec: *mut f32, dec_cap: usize, dims: *mut u32, p: *mut f32) -> u32 {
    // SAFETY: the caller passes a loaded model and buffers of the given sizes.
    let (m, x) = unsafe { (&*m, core::slice::from_raw_parts(pcm, n)) };
    let Some((e, valid, y)) = m.asr.head_features(x, 0) else { return 0 };
    if e.len() > enc_cap || y.len() > dec_cap {
        return 0;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(e.as_ptr(), enc, e.len());
        core::ptr::copy_nonoverlapping(y.as_ptr(), dec, y.len());
        *dims = (e.len() / crate::model::HEAD_K) as u32;
        *dims.add(1) = y.len() as u32;
        *p = if m.asr.has_head() { m.asr.full_head(x, 0).1.unwrap_or(-1.0) } else { -1.0 };
    }
    valid as u32
}

"""


CAP_WAIT_OLD = "} else if q == if head { 75 } else { 40 } {"
CAP_WAIT_NEW = "} else if q == 40 {  // cap EOU fallback wait at 1.6 s (never slower than no-head)"


def patch_cap_wait(src: Path) -> None:
    """Cap live session EOU 'not done' fallback silence wait at 1.6 s (40 frames) instead of 3.0 s (75 frames)."""
    f = src / "src" / "session.rs"
    s = f.read_text()
    if CAP_WAIT_NEW in s:
        print("cap_wait already patched", f)
        return
    assert s.count(CAP_WAIT_OLD) == 1, ("session.rs", s.count(CAP_WAIT_OLD))
    f.write_text(s.replace(CAP_WAIT_OLD, CAP_WAIT_NEW))
    print("patched cap_wait in", f)


def patch(src: Path) -> None:
    for name, old, new in (("model.rs", "\n    pub fn has_head(&self) -> bool {", RUST_MODEL),
                           ("ffi.rs", '#[unsafe(no_mangle)]\npub extern "C" fn tinyasr_version', None)):
        f = src / "src" / name
        s = f.read_text()
        if "head_features" in s:
            continue
        if new is None:  # before the doc comment of tinyasr_version
            at = s.index(old)
            at = s.rfind("\n\n", 0, at) + 2
            s = s[:at] + RUST_FFI + s[at:]
        else:
            assert s.count(old) == 1, (name, s.count(old))
            s = s.replace(old, new)
        f.write_text(s)
    print("patched", src)


# ---- model file -------------------------------------------------------------------------------------------------------

def split_tzf(b: bytes) -> tuple[int, int, int, list[str]]:
    """(offset of the tensor count, count, offset just after the last tensor, tensor names) of a TZF7 file."""
    assert b[:4] == b"TZF7", b[:4]
    o = 4

    def u32() -> int:
        nonlocal o
        o += 4
        return struct.unpack_from("<I", b, o - 4)[0]

    def name() -> str:
        nonlocal o
        n = struct.unpack_from("<H", b, o)[0]
        o += 2 + n
        return b[o - n:o].decode()

    for _ in range(u32()):
        name()
        o += 4
    for _ in range(u32()):
        name(), name()
    at, count, names = o, u32(), []
    for _ in range(count):
        names.append(name())
        kind, nd = b[o], b[o + 1]
        o += 2
        dims = [u32() for _ in range(nd)]
        if kind == 0:
            o = (o + 3) // 4 * 4 + 4 * math.prod(dims)
        else:
            bits, group, stype = struct.unpack_from("<BIB", b, o)
            o = (o + 6 + 3) // 4 * 4
            row = math.prod(dims[1:])
            pad = (row + group - 1) // group * group
            n = dims[0] * pad
            o = (o + (n if bits == 8 else (n + 1) // 2) + 3) // 4 * 4
            o += dims[0] * (pad // group) * (2 if stype == 1 else 4)
    return at, count, o, names


def attach(tzf: bytes, head: dict[str, np.ndarray]) -> bytes:
    at, count, end, names = split_tzf(tzf)
    assert not any(n.startswith("eou_head.") for n in names), "the model already has a head"
    buf = bytearray(tzf[:end])
    struct.pack_into("<I", buf, at, count + len(head))
    for k, v in head.items():
        n = f"eou_head.{k}".encode()
        buf += struct.pack("<H", len(n)) + n + struct.pack("<BB", 0, v.ndim) + struct.pack(f"<{v.ndim}I", *v.shape)
        buf += b"\0" * (-len(buf) % 4) + np.ascontiguousarray(v, "<f4").tobytes()
    return bytes(buf) + tzf[end:]


# ---- examples ---------------------------------------------------------------------------------------------------------

def background(x: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
    """n samples of the clip's own quietest 0.2 s, mirrored and repeated; zeros one time in four."""
    w = SR // 5
    if rng.random() < 0.25 or len(x) < 2 * w:
        return np.zeros(n, np.float32)
    i = min(range(0, len(x) - w, w // 4), key=lambda j: float(np.square(x[j:j + w]).sum()))
    q = x[i:i + w]
    return np.tile(np.concatenate([q, q[::-1]]), n // (2 * w) + 1)[:n].astype(np.float32)


def cut_at(x: np.ndarray, end_s: float, rng: random.Random) -> np.ndarray:
    """The clip up to ``end_s`` with a 30 ms fade, then 0.24 to 0.5 s of background; the last 10 s."""
    y = x[:min(len(x), int((end_s + EXTRA) * SR))].copy()
    f = min(len(y), int(0.03 * SR))
    y[len(y) - f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return np.concatenate([y, background(x, int(rng.uniform(0.24, 0.5) * SR), rng)])[-10 * SR:]


def examples(x: np.ndarray, words: list[dict], finished: bool, rng: random.Random) -> list[tuple[int, str, np.ndarray]]:
    """(label, kind, audio) for one clip; kinds: end, cut (after an inner word), pause (a real inner pause)."""
    out = []
    if finished:
        out.append((1, "end", cut_at(x, words[-1]["end"], rng)))
    inner = [i for i in range(1, len(words) - 1) if words[i]["text"].strip()[-1:] not in ENDS]
    if inner:
        out.append((0, "cut", cut_at(x, words[rng.choice(inner)]["end"], rng)))
    gaps = [i for i in inner if words[i + 1]["start"] - words[i]["end"] >= 0.35]
    if gaps:
        i = rng.choice(gaps)
        stop = words[i]["end"] + rng.uniform(0.3, min(0.55, words[i + 1]["start"] - words[i]["end"] - 0.02))
        out.append((0, "pause", x[:int(stop * SR)][-10 * SR:].copy()))
    return out


def features(f, x: np.ndarray):
    fn = f._lib.tinyasr_head_features
    fp = ctypes.POINTER(ctypes.c_float)
    fn.restype = ctypes.c_uint32
    fn.argtypes = [ctypes.c_void_p, fp, ctypes.c_size_t, fp, ctypes.c_size_t, fp, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32), fp]
    x = np.ascontiguousarray(x, np.float32)
    enc, dec, dims, p = np.zeros(K * 1024, np.float32), np.zeros(2048, np.float32), (ctypes.c_uint32 * 2)(), ctypes.c_float()
    ptr = lambda a: a.ctypes.data_as(fp)  # noqa: E731
    n = fn(f._models, ptr(x), len(x), ptr(enc), len(enc), ptr(dec), len(dec), dims, ctypes.byref(p))
    return (enc[:K * dims[0]].reshape(K, dims[0]).copy(), n, dec[:dims[1]].copy(), p.value) if n else None


def work(job):
    import soundfile as sf
    from tinyasr_ffi import TinyAsrFFI

    lib, tzf, vad, rows, seed = job
    rng, out = random.Random(seed), []
    with TinyAsrFFI(lib, tzf, vad, threads=1) as f:
        for r in rows:
            x = sf.read(r["wav"], dtype="float32")[0]
            words = [w for w in f.transcribe_full_context(x, beam=1)["words"] if w["text"].strip()]
            if len(words) < 2:
                continue
            for y, kind, a in examples(x, words, r["ref"].strip()[-1:] in ENDS, rng):
                h = features(f, a)
                if h:
                    out.append((y, kind, r["spk"], h[0].astype(np.float16), h[1], h[2].astype(np.float16)))
    return out


def build(rows: list[dict], lib: str, tzf: Path, vad: str, workers: int) -> dict:
    jobs = [(lib, str(tzf), vad, rows[i::workers * 4], i) for i in range(workers * 4)]
    got = []
    with ProcessPoolExecutor(workers) as ex:
        for i, part in enumerate(ex.map(work, jobs), 1):
            got += part
            print(f"  part {i}/{len(jobs)}, {len(got)} examples", flush=True)
    y, kind, spk, enc, n, dec = zip(*got, strict=True)
    return {"y": np.array(y), "kind": np.array(kind), "spk": np.array(spk), "enc": np.stack(enc), "n": np.array(n), "dec": np.stack(dec)}


# ---- head -------------------------------------------------------------------------------------------------------------

def make_head(enc_dim: int, dec_dim: int, hidden: int = 96):
    """The network model.rs runs: names and shapes must match Head::load."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU())
            self.pos = nn.Parameter(torch.zeros(K, hidden))
            self.att = nn.Linear(hidden, 1)
            self.d = nn.Sequential(nn.Linear(dec_dim, hidden), nn.GELU())
            self.out = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
            self.drop = nn.Dropout(0.2)

        def forward(self, enc, n, dec):
            h = self.e(self.drop(enc)) + self.pos
            bad = torch.arange(K, device=enc.device)[None] < (K - n)[:, None]
            w = self.att(h)[..., 0].masked_fill(bad, -1e9).softmax(-1)
            x = torch.cat([(w[..., None] * h).sum(1), h[:, -1], self.d(self.drop(dec))], -1)
            return self.out(self.drop(x))[:, 0]

    return Head()


def threshold(scores: np.ndarray, max_false: float) -> float:
    """Lowest logit that at most ``max_false`` of these not-finished scores exceed, never under 0."""
    return max(0.0, float(np.quantile(scores, 1 - max_false)))


def report(s: np.ndarray, d: dict, t: float = 0.0) -> dict:
    return {k: [int((d["kind"] == k).sum()), round(float((s[d["kind"] == k] > t).mean()), 4)] for k in sorted(set(d["kind"]))}


def train(tr: dict, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
    import torch

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    spk = sorted(set(tr["spk"]))
    random.Random(seed).shuffle(spk)
    val = np.isin(tr["spk"], spk[:max(1, len(spk) // 10)])
    T = {k: torch.from_numpy(tr[k].astype(np.float32 if k != "n" else np.int64)).to(dev) for k in ("enc", "dec", "y", "n")}
    it, iv = (torch.from_numpy(np.flatnonzero(m)).to(dev) for m in (~val, val))
    net = make_head(tr["enc"].shape[2], tr["dec"].shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    pos = T["y"][it].mean()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 15)

    def scores(ix):
        net.eval()
        with torch.inference_mode():
            return torch.cat([net(T["enc"][b], T["n"][b], T["dec"][b]) for b in ix.split(2048)])

    best = (1e9, None)
    for ep in range(15):
        net.train()
        for b in it[torch.randperm(len(it), device=dev)].split(256):
            opt.zero_grad()
            loss_fn(net(T["enc"][b], T["n"][b], T["dec"][b]), T["y"][b]).backward()
            opt.step()
        sched.step()
        v = float(loss_fn(scores(iv), T["y"][iv]))
        if v < best[0]:
            best = (v, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()})
        print(f"  epoch {ep + 1}: held-out loss {v:.4f}", flush=True)
    net.load_state_dict(best[1])
    s, dv = scores(iv).cpu().numpy(), {"kind": tr["kind"][val]}
    t = threshold(s[tr["y"][val] == 0], MAX_FALSE_END)
    head = {k: x.numpy() for k, x in best[1].items()}
    head["out.2.bias"] = head["out.2.bias"] - t  # the decoder asks for p > 0.5
    return head, {"shift": round(t, 3), "held_out_speakers": report(s, dv, t)}


# ---- live test --------------------------------------------------------------------------------------------------------

def live(job):
    """Stream clips with 4 s of background after them: seconds from the end of speech to the last commit, extra splits."""
    import soundfile as sf
    from tinyasr_ffi import TinyAsrFFI, _parse_json_ptr

    lib, tzf, vad, rows = job
    out, step = {}, 640
    with TinyAsrFFI(lib, tzf, vad, threads=1) as f:
        for r in rows:
            x, rng = sf.read(r["wav"], dtype="float32")[0], random.Random(r["id"])
            x = np.concatenate([x[:int((r["end"] + EXTRA) * SR)], background(x, 4 * SR, rng)]).astype(np.float32)
            err = ctypes.create_string_buffer(256)
            s = f._lib.tinyasr_session_new(f._models, b"ug", None, 4, 0, err, 256)
            ends, text = [], []
            for i in range(0, len(x), step):
                a = np.ascontiguousarray(x[i:i + step])
                for e in _parse_json_ptr(f._lib.tinyasr_session_push(s, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(a))) or []:
                    if e.get("type") == "commit" and e.get("words"):
                        ends.append((i + step) / SR)
                        text += [w["text"] for w in e["words"]]
            f._lib.tinyasr_session_finish(s)
            f._lib.tinyasr_session_free(s)
            marks = sum(t.strip()[-1:] in ENDS for t in text)
            out[r["id"]] = [round(ends[-1] - r["end"], 2) if ends else None, marks]
    return out


def word_ends(job):
    from tinyasr_ffi import TinyAsrFFI

    lib, tzf, vad, rows = job
    with TinyAsrFFI(lib, tzf, vad, threads=1) as f:
        got = [(r, [w for w in f.transcribe_full_context(r["wav"], beam=1)["words"] if w["text"].strip()]) for r in rows]
    return [{**r, "end": w[-1]["end"]} for r, w in got if w]


def spread(fn, rows, workers, *args):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, [(*args, rows[i::workers * 2]) for i in range(workers * 2)]))


def live_summary(g: dict) -> dict:
    waits = sorted(x[0] for x in g.values() if x[0] is not None)
    p90 = waits[min(len(waits) - 1, int(0.9 * len(waits)))] if waits else None
    return {
        "clips": len(g),
        "median_wait": statistics.median(waits) if waits else None,
        "p90_wait": p90,
        "under_0.8s": round(sum(x[0] is not None and x[0] < 0.8 for x in g.values()) / len(g), 3),
        "over_2.0s": round(sum(x[0] is None or x[0] > 2.0 for x in g.values()) / len(g), 3),
        "over_2.5s": round(sum(x[0] is None or x[0] > 2.5 for x in g.values()) / len(g), 3),
        "sentences_per_clip": round(sum(x[1] for x in g.values()) / len(g), 3),
    }


def eval_live(base: Path, new: Path, workers: int) -> dict:
    from compare_models import LIB, MAN, VAD, conversation_clips, read_manifest

    test = [r for r in read_manifest(MAN / "cv28_test.jsonl.gz") if r["ref"].strip()[-1:] in ENDS]
    random.Random(1).shuffle(test)
    test = test[:300]
    conv = [r for r in conversation_clips() if r["spk"].startswith(("conv2", "conv4"))]
    rep = {}
    for k, v in (("cv28_test", test), ("conversation_2_4", conv)):
        v = [r for part in spread(word_ends, v, workers, LIB, str(base), VAD) for r in part]
        got = {m: {i: x for part in spread(live, v, workers, LIB, str(p), VAD) for i, x in part.items()} for m, p in ((BASE, base), (NAME, new))}
        rep[f"live_{k}"] = {m: live_summary(g) for m, g in got.items()}
        print("  ", k, rep[f"live_{k}"], flush=True)
    return rep


def run_live_only(workers: int, out_path: Path | None) -> int:
    from compare_models import DRIVE

    base = DRIVE / f"export/{BASE}/ug_{BASE}.tzf.gz"
    new = DRIVE / f"export/{NAME}/ug_{NAME}.tzf.gz"
    assert base.exists(), f"missing {base}"
    assert new.exists(), f"missing {new}"
    print("[eou live] comparing", base.name, "vs", new.name, f"({workers} workers)", flush=True)
    rep = eval_live(base, new, workers)
    dest = out_path or (DRIVE / "export/compare/eou_head_cap16.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rep, indent=2))
    print("RESULT", json.dumps(rep), flush=True)
    print("EOU LIVE COMPLETE", flush=True)
    return 0


def run(clips: int, workers: int) -> int:
    from compare_models import DRIVE, LIB, MAN, VAD, compare, conversation_clips, read_manifest, regressions

    out, base = DRIVE / "exp/eou_head", DRIVE / f"export/{BASE}/ug_{BASE}.tzf.gz"
    out.mkdir(parents=True, exist_ok=True)
    mans = [Path(p) for p in json.loads((MAN / "mix_v2_2_s2.json").read_text()) if Path(p).name.startswith("cv28")]
    rows = [r for m in mans for r in read_manifest(m) if r["spk"]]
    print("[eou 1/4] CV28 manifests:", [m.name for m in mans], len(rows), "clips", flush=True)
    random.Random(0).shuffle(rows)
    rows = [r for r in rows if r["ref"].strip()[-1:] in ENDS and not re.search(f"[{ENDS}]", r["ref"].strip()[:-1])][:clips]
    test = [r for r in read_manifest(MAN / "cv28_test.jsonl.gz") if r["ref"].strip()[-1:] in ENDS]
    random.Random(1).shuffle(test)
    test = test[:300]
    both = {r["spk"] for r in test} & {r["spk"] for r in rows}
    rows = [r for r in rows if r["spk"] not in both]
    conv = [r for r in conversation_clips() if r["spk"].startswith(("conv2", "conv4"))]
    sets = {"train": rows, "cv28_test": test}
    data = {}
    for k, v in sets.items():
        f = out / f"feat_{k}.npz"
        if not f.exists():
            print(f"[eou 1/4] features of {len(v)} {k} clips", flush=True)
            np.savez(f, **build(v, LIB, base, VAD, workers))
        data[k] = dict(np.load(f))
    print("[eou 2/4] train", flush=True)
    head, rep = train(data["train"])
    rep["examples"] = len(data["train"]["y"])
    import torch

    d = data["cv28_test"]
    net = make_head(d["enc"].shape[2], d["dec"].shape[1]).eval()
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in head.items()})
    with torch.inference_mode():
        s = net(torch.from_numpy(d["enc"].astype(np.float32)), torch.from_numpy(d["n"].astype(np.int64)), torch.from_numpy(d["dec"].astype(np.float32))).numpy()
    rep["cv28_test"] = report(s, d)
    print("  ", rep, flush=True)

    print("[eou 3/4] attach", flush=True)
    new = DRIVE / f"export/{NAME}/ug_{NAME}.tzf.gz"
    new.parent.mkdir(parents=True, exist_ok=True)
    new.write_bytes(gzip.compress(attach(gzip.decompress(base.read_bytes()), head), 9, mtime=0))

    print("[eou 4/4] live test, then the eight test sets", flush=True)
    rep.update(eval_live(base, new, workers))
    res = compare([BASE, NAME], DRIVE / "export/compare/compare.json", workers)
    rep["regressions"] = regressions(res[NAME], res[BASE])
    (DRIVE / "export/compare/eou_head.json").write_text(json.dumps(rep, indent=2))
    print("RESULT", json.dumps(rep), flush=True)
    print("EOU HEAD COMPLETE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("patch", "cap", "live", "run"))
    ap.add_argument("--src", type=Path, default=Path("/content/dkaraush-tinyasr"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--clips", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.what == "patch":
        patch(a.src)
        return 0
    if a.what == "cap":
        patch_cap_wait(a.src)
        return 0
    if a.what == "live":
        return run_live_only(a.workers, a.out)
    return run(a.clips, a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
