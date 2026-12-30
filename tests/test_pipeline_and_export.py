"""Offline unit & integration tests for the tinyasr-uyghur training, init, and export pipeline."""
from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import soundfile as sf
from safetensors.numpy import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
UPSTREAM_TRAIN_DIR = REPO_ROOT / "upstream" / "TinyASR" / "train"
UPSTREAM_SUPPORT_DIR = UPSTREAM_TRAIN_DIR / "support"

for _p in (str(SCRIPTS_DIR), str(UPSTREAM_TRAIN_DIR), str(UPSTREAM_SUPPORT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import export_ug_tzf
import model_io
import prepare_init_ckpt
import prepare_manifests
import train_ug_tokenizer


def _make_synthetic_ug_corpus(n_sentences: int = 250) -> list[str]:
    """Generate a rich, valid UEY (ug-Arab) corpus with Uyghur punctuation, quotes, and digits."""
    # Covers all 32 Uyghur Arabic letters + punctuation + digits + Latin loanwords
    subjects = [
        "ئۈرۈمچى", "قەشقەر", "غۇلجا", "تۇرپان", "خوتەن", "ئاقسۇ", "قۇمۇل", "كورلا",
        "ئوقۇغۇچىلار", "مۇئەللىملەر", "تەتقىقاتچىلار", "دوختۇرلار", "ئىنژېنېرلار",
        "يازغۇچىلار", "دېھقانلار", "سەنئەتكارلار", "تەرجىمانلار", "پروگراممېرلار",
        "شەھەرلىكلەر", "يېزىلىقلار", "ئالىملار", "تەنھەرىكەتچىلەر", "مۇزىكانتلار",
        "سودىگەرلەر", "قۇرۇلۇشچىلار",
    ]
    objects = [
        "كىتاب", "تارىخ", "مەدەنىيەت", "ئىلىم-پەن", "تېخنىكا", "مۇزىكا", "شېئىرىيەت",
        "مائارىپ", "ئىقتىساد", "تەبىئەت", "باغچا", "دەريا", "تاغ", "بۇلاق", "ئاسمان",
        "يۇلتۇز", "قۇياش", "پەسىل", "باھار", "ياز", "كۈز", "قىش", "ئەتىگەن", "كەچقۇرۇن",
        "خەۋەر", "ماقالە", "لۇغەت", "ئەپ", "توربەت", "ژۇرنال", "گېزىت", "فىلىم",
        "تەجرىبە", "لايىھە", "نەتىجە", "مۇۋەپپەقىيەت", "ئارزۇ", "ئۈمىد", "ھەمكارلىق",
        "پىكىر", "تەكلىپ", "سوئال", "جاۋاب", "چۈشەنچە", "بىلىم", "تەربىيە", "ھۆرمەت",
    ]
    verbs = [
        "ئوقۇدى", "يازدى", "تەتقىق قىلدى", "سۆزلىدى", "ئاڭلىدى", "ئۆگەندى", "تەييارلىدى",
        "كۆردى", "تەھلىل قىلدى", "مۇزاكىرە قىلدى", "قۇرۇپ چىقتى", "تەرەققىي قىلدۇردى",
        "ساقلىدى", "ئەۋەتتى", "تارقاتتى", "باھالىدى", "تەكشۈردى", "ئىشلەتتى", "ياخشىلىدى",
        "ھەمبەھىرلىدى", "تونۇشتۇردى", "چۈشەندۈردى", "ئىسپاتلىدى", "خۇلاسىلىدى",
    ]
    adjs = [
        "يېڭى", "كونا", "گۈزەل", "ئېسىل", "مۇھىم", "قىزىقارلىق", "پايدىلىق", "چوڭقۇر",
        "تېز", "ئېنىق", "ئىشەنچلىك", "ئەرزان", "قۇلايلىق", "زامانىۋى", "ئەنئەنىۋى",
        "ئۇزۇن", "قىسقا", "يۇقىرى", "تۆۋەن", "ئاكتىپ", "سەمىمىي", "تەپسىلىي",
    ]
    extras = [
        "ۋەتەن", "ژۇرنالىست", "غەلبە", "پەلسەپە", "چىراغ", "جەمئىيەت", "خەلقئارا",
        "ئۆزگىرىش", "ئۈنۈم", "قەدىمكى", "مەشھۇر", "سۈنئىي", "ئەقىل", "ئاۋاز", "تونۇش",
    ]
    rng = np.random.default_rng(12345)
    sentences: list[str] = []
    for i in range(n_sentences):
        s = subjects[i % len(subjects)]
        o1 = objects[(i * 3 + 1) % len(objects)]
        o2 = objects[(i * 7 + 5) % len(objects)]
        a1 = adjs[(i * 5 + 2) % len(adjs)]
        a2 = adjs[(i * 11 + 3) % len(adjs)]
        v = verbs[(i * 13 + 4) % len(verbs)]
        ex = extras[i % len(extras)]
        year = 2000 + (i % 27)
        num = int(rng.integers(1, 999))
        pattern = i % 6
        if pattern == 0:
            sent = f"بۈگۈن {s} {a1} {o1} ھەققىدە {a2} {o2} {v}."
        elif pattern == 1:
            sent = f"«{ex}» دېگەن {a1} {o1}، {year}-يىلى {num} قېتىم {v}؛ نەتىجىسى ناھايىتى ياخشى!"
        elif pattern == 2:
            sent = f"{s} نېمە ئۈچۈن {a1} {o1} بىلەن {o2}نى {v}؟"
        elif pattern == 3:
            sent = f"ئۇلار {s}دىكى {a2} {o1}نى، شۇنداقلا {ex} توغرىسىدىكى {o2}نى {v}."
        elif pattern == 4:
            sent = f"{num}-نومۇرلۇق {a1} {o1}، {s} تەرىپىدىن «{o2}» ئۈچۈن {v}!"
        else:
            sent = f"ئەگەر {s} {a1} {ex} ۋە {a2} {o1}نى {v}، ئۇنداقتا {o2} تېخىمۇ ياخشى بولامدۇ؟"
        sentences.append(sent)
    return sentences


def _build_synthetic_kk_ky_checkpoint(donor_vocab: int = 3104) -> dict[str, np.ndarray]:
    """Create a synthetic Zapformer v10 checkpoint matching kk-ky/config.json dimensions."""
    rng = np.random.default_rng(7)
    d0 = 256
    enc_dim = 512
    dec_dim = 512
    joiner_dim = 512

    sd: dict[str, np.ndarray] = {}

    # Encoder embed & language embeddings
    sd["encoder_embed.out.weight"] = rng.normal(0.0, 0.04, size=(d0, d0)).astype(np.float32)
    sd["encoder_embed.out.bias"] = rng.normal(0.0, 0.01, size=(d0,)).astype(np.float32)
    lang_embed = np.zeros((16, d0), dtype=np.float32)
    lang_embed[0] = rng.normal(0.5, 0.1, size=(d0,)).astype(np.float32)   # kk
    lang_embed[1] = rng.normal(-0.5, 0.1, size=(d0,)).astype(np.float32)  # ky
    lang_embed[2:] = rng.normal(0.2, 0.1, size=(14, d0)).astype(np.float32)
    sd["lang_embed.weight"] = lang_embed

    lang_dec = np.zeros((16, dec_dim), dtype=np.float32)
    lang_dec[0] = rng.normal(0.3, 0.1, size=(dec_dim,)).astype(np.float32)
    lang_dec[1] = rng.normal(0.7, 0.1, size=(dec_dim,)).astype(np.float32)
    lang_dec[2:] = rng.normal(-0.2, 0.1, size=(14, dec_dim)).astype(np.float32)
    sd["lang_dec.weight"] = lang_dec

    # 4 Zapformer stacks matching kk-ky/config.json
    stack_specs = [
        (256, 3, 1, 4, 48, 64, 4, 31),
        (384, 4, 2, 4, 48, 64, 4, 31),
        (512, 12, 4, 4, 48, 64, 4, 0),
        (384, 4, 2, 4, 48, 64, 4, 31),
    ]
    for s, (dim, nl, ds, heads, qd, vd, pd, kernel) in enumerate(stack_specs):
        base = f"encoder.encoders.{s}"
        sd[f"{base}.proj.weight"] = rng.normal(0.0, 0.05, size=(dim, ds * d0)).astype(np.float32)
        sd[f"{base}.residual_scales"] = np.ones((nl + 1,), dtype=np.float32)
        l0 = f"{base}.layers.0"
        sd[f"{l0}.self_attn.rel_pos.weight"] = rng.normal(0.0, 0.02, size=(heads, pd)).astype(np.float32)
        sd[f"{l0}.self_attn.qkp_in_proj.weight"] = rng.normal(
            0.0, 0.04, size=(2 * heads * qd + heads * pd, dim)
        ).astype(np.float32)
        sd[f"{l0}.self_attn.vg_in_proj.weight"] = rng.normal(
            0.0, 0.04, size=(3 * heads * vd, dim)
        ).astype(np.float32)
        sd[f"{l0}.feed_forward1.in_proj.weight"] = rng.normal(
            0.0, 0.04, size=(dim * 4, dim)
        ).astype(np.float32)
        if kernel > 0:
            sd[f"{l0}.conv_module.depthwise_conv.weight"] = rng.normal(
                0.0, 0.03, size=(dim, 1, kernel)
            ).astype(np.float32)

    # Decoder (context=6 -> conv k=3, conv2_dw k=4 -> 3 + 4 - 1 = 6)
    dec_emb = rng.normal(0.0, 0.05, size=(donor_vocab, dec_dim)).astype(np.float32)
    sd["decoder.embedding.weight"] = dec_emb
    sd["decoder.conv.weight"] = rng.normal(0.0, 0.03, size=(dec_dim, 1, 3)).astype(np.float32)
    sd["decoder.conv2_dw.weight"] = rng.normal(0.0, 0.03, size=(dec_dim, 1, 4)).astype(np.float32)

    # Joiner (TDT)
    sd["joiner.encoder_proj.weight"] = rng.normal(0.0, 0.04, size=(joiner_dim, enc_dim)).astype(np.float32)
    sd["joiner.decoder_proj.weight"] = rng.normal(0.0, 0.04, size=(joiner_dim, dec_dim)).astype(np.float32)
    sd["joiner.output_linear.weight"] = rng.normal(0.0, 0.04, size=(donor_vocab, joiner_dim)).astype(np.float32)
    out_bias = np.full((donor_vocab,), -2.5, dtype=np.float32)
    out_bias[0] = 3.25  # <blk> bias prior
    out_bias[1:32] = np.linspace(-1.0, 0.5, 31, dtype=np.float32)
    sd["joiner.output_linear.bias"] = out_bias
    sd["joiner.duration_linear.weight"] = rng.normal(0.0, 0.05, size=(5, joiner_dim)).astype(np.float32)
    sd["joiner.duration_linear.bias"] = rng.normal(0.0, 0.05, size=(5,)).astype(np.float32)

    # Training-only simple projections (dropped by TZF export)
    sd["simple_am_proj.weight"] = rng.normal(0.0, 0.04, size=(donor_vocab, enc_dim)).astype(np.float32)
    sd["simple_am_proj.bias"] = np.full((donor_vocab,), -1.2, dtype=np.float32)
    sd["simple_lm_proj.weight"] = rng.normal(0.0, 0.04, size=(donor_vocab, dec_dim)).astype(np.float32)
    sd["simple_lm_proj.bias"] = np.full((donor_vocab,), -0.8, dtype=np.float32)

    return sd


def test_config_zapformer_ug_c6():
    cfg_path = REPO_ROOT / "configs" / "zapformer_ug_c6.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["recipe"] == "zapformer_v10"
    assert cfg["tokenizer_size"] == 1024
    args = cfg["args"]
    assert args["use-bf16"] == 1
    assert args["tdt-prune-range"] == 10
    assert args["context-size"] == 6
    assert args["dec-conv2-k"] == 4
    assert args["lstm-hidden"] == 0
    assert args["zap-compile-enc"] == 1
    assert args["keep-last-k"] == 12
    assert args["tdt-joiner-lr-scale"] == 2.0
    assert args["lang-lr-scale"] == 2.0


def test_train_ug_tokenizer_and_export_roundtrip(tmp_path: Path):
    # 1. Train ug tokenizer on 250-sentence synthetic ug-Arab corpus
    corpus = _make_synthetic_ug_corpus(250)
    text_file = tmp_path / "train_ug.txt"
    text_file.write_text("\n".join(corpus) + "\n", encoding="utf-8")

    tok_dir = tmp_path / "tokenizer"
    report = train_ug_tokenizer.train_ug_tokenizer(
        tok_dir=tok_dir,
        text_path=text_file,
        size=1024,
        lang="ug",
    )

    assert report["sp_unk_count"] == 0
    assert report["v5_unk_count"] == 0
    assert report["vocab_size"] == 1056
    assert (tok_dir / "ug" / "tokenizer.model").exists()
    assert (tok_dir / "own.json").exists()
    assert (tok_dir / "tokens.json").exists()
    assert (tok_dir / "tokenizer_report.json").exists()

    own = json.loads((tok_dir / "own.json").read_text(encoding="utf-8"))
    assert "ug" in own
    for ch in ("ئ", "ە", "ھ", "ۆ", "ۈ", "ې", "،", "؛", "؟"):
        assert ch in own["ug"]

    # Standalone Uyghur punctuation pieces in SentencePiece
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "ug" / "tokenizer.model"))
    for punct in ("،", "؟", "؛"):
        pid = sp.piece_to_id(punct)
        assert pid != sp.unk_id()
        assert sp.id_to_piece(pid) == punct

    tokens = json.loads((tok_dir / "tokens.json").read_text(encoding="utf-8"))
    assert len(tokens) == 1056

    # 2. Surgical warm-start checkpoint builder (kk-ky 3104 -> ug 1056)
    donor_sd = _build_synthetic_kk_ky_checkpoint(donor_vocab=3104)
    donor_path = tmp_path / "kk_ky.safetensors"
    save_file(donor_sd, str(donor_path))

    init_path = tmp_path / "ug_init.safetensors"
    prov = prepare_init_ckpt.prepare_init_ckpt(
        donor_path=donor_path,
        output_path=init_path,
        donor_vocab=3104,
        tok_size=1024,
        shared_size=32,
        donor_lang_rows=[0, 1],
        seed=42,
    )
    assert Path(f"{init_path}.provenance.json").exists()
    assert prov["target_vocab"] == 1056

    init_sd = load_file(str(init_path))

    # Shared rows 0..31 bit-identical across all reshaped vocab tensors
    for k in (
        "decoder.embedding.weight",
        "joiner.output_linear.weight",
        "joiner.output_linear.bias",
        "simple_am_proj.weight",
        "simple_am_proj.bias",
        "simple_lm_proj.weight",
        "simple_lm_proj.bias",
    ):
        assert init_sd[k].shape[0] == 1056
        assert np.array_equal(init_sd[k][:32], donor_sd[k][:32]), f"Shared rows mismatch in {k}"

    # Bias prior preserved on rows 32..1056
    expected_bias_mean = float(np.mean(donor_sd["joiner.output_linear.bias"][32:]))
    assert np.allclose(init_sd["joiner.output_linear.bias"][32:], expected_bias_mean, atol=1e-6)
    assert init_sd["joiner.output_linear.bias"][0] == donor_sd["joiner.output_linear.bias"][0]

    # joiner.duration_linear preserved intact
    assert np.array_equal(init_sd["joiner.duration_linear.weight"], donor_sd["joiner.duration_linear.weight"])
    assert np.array_equal(init_sd["joiner.duration_linear.bias"], donor_sd["joiner.duration_linear.bias"])

    # Language vectors: row 0 = 0.5 * (kk + ky), rows 1..15 == 0
    for lk in ("lang_embed.weight", "lang_dec.weight"):
        expected_row0 = 0.5 * (donor_sd[lk][0] + donor_sd[lk][1])
        assert np.allclose(init_sd[lk][0], expected_row0, atol=1e-6)
        assert np.all(init_sd[lk][1:] == 0.0)

    # 3. Export surgical 1056-vocab Zapformer to TZF7 (.tzf.gz) with INT4 encoder / INT8 dec+joiner
    out_gz = tmp_path / "export" / "ug.tzf.gz"
    exp_report = export_ug_tzf.export_ug_tzf(
        ckpt_path=init_path,
        tok_dir=tok_dir,
        out_path=out_gz,
        langs=["ug"],
        tok_size=1024,
        use_int8=False,
        use_int4=True,
    )
    assert out_gz.exists()
    assert exp_report["format"] == "TZF7"
    assert exp_report["num_tokens"] == 1056

    # Round-trip parse with upstream model_io.read_tzf()
    meta, state = model_io.read_tzf(out_gz)
    assert meta["format"] == "TZF7"
    assert meta["runtime_config"]["arch"] == 1
    assert meta["runtime_config"]["n_stacks"] == 4
    assert meta["runtime_config"]["context"] == 6
    assert meta["runtime_config"]["dec_conv2_k"] == 4
    assert meta["text_config"]["lang.0"] == "ug"
    assert "lang.0.own" in meta["text_config"]
    assert len(meta["tokens"]) == 1056

    # Verify INT4 group-64 encoder weights and INT8 decoder/joiner weights
    storage = meta["tensor_storage"]
    assert storage["encoder.encoders.0.layers.0.self_attn.qkp_in_proj.weight"] == {
        "kind": "quantized",
        "bits": 4,
        "group": 64,
        "scale_type": "float16",
    }
    assert storage["decoder.embedding.weight"]["kind"] == "quantized"
    assert storage["decoder.embedding.weight"]["bits"] == 8
    assert storage["joiner.output_linear.weight"]["kind"] == "quantized"
    assert storage["joiner.output_linear.weight"]["bits"] == 8

    # Training-only heads dropped, all remaining tensors finite
    assert "simple_am_proj.weight" not in state
    assert "simple_lm_proj.weight" not in state
    for k, arr in state.items():
        assert np.isfinite(arr).all(), f"Non-finite values in {k}"


def _write_dummy_wav(path: Path, duration_s: float = 1.0, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_s * sr))
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    wave = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(path), wave, sr, subtype="PCM_16")


def test_prepare_manifests_cv28_speaker_disjoint(tmp_path: Path):
    cv_dir = tmp_path / "cv28_ug"
    clips_dir = cv_dir / "clips"
    clips_dir.mkdir(parents=True)

    # Create synthetic WAVs (use --skip-transcode so test doesn't depend on ffmpeg)
    def make_clip(name: str, dur: float = 1.5) -> str:
        _write_dummy_wav(clips_dir / name, duration_s=dur)
        return name

    test_rows = [
        {"client_id": "spk_test_1", "path": make_clip("t1.wav"), "sentence": "بۈگۈن ھاۋا ناھايىتى ياخشى."},
        {"client_id": "spk_test_2", "path": make_clip("t2.wav"), "sentence": "ئۈرۈمچى گۈزەل شەھەر."},
    ]
    dev_rows = [
        # Intentional overlap with test speaker -> must be dropped!
        {"client_id": "spk_test_1", "path": make_clip("d_leak.wav"), "sentence": "بۇ سىناق جۈملىسى."},
        {"client_id": "spk_dev_1", "path": make_clip("d1.wav"), "sentence": "ئوقۇغۇچىلار كىتاب ئوقۇدى."},
    ]
    val_rows = [
        # Intentional leakage from test & dev speakers -> must be excluded from train!
        {"client_id": "spk_test_1", "path": make_clip("v_leak_t.wav"), "sentence": "تارىخىي ئەسەرلەر ناھايىتى مۇھىم."},
        {"client_id": "spk_dev_1", "path": make_clip("v_leak_d.wav"), "sentence": "بىلىم ئېلىش ياخشى ئىش."},
        # Cyrillic row -> filtered
        {"client_id": "spk_tr_bad1", "path": make_clip("v_cyrl.wav"), "sentence": "Салам дунья"},
        # CJK row -> filtered
        {"client_id": "spk_tr_bad2", "path": make_clip("v_cjk.wav"), "sentence": "你好世界"},
        # Short duration (< 0.5s) -> filtered
        {"client_id": "spk_tr_bad3", "path": make_clip("v_short.wav", dur=0.2), "sentence": "قىسقا ئاۋاز."},
        # Mega-speaker with 5 clips (cap = 2 -> 3 dropped)
        {"client_id": "spk_mega", "path": make_clip("m1.wav"), "sentence": "بىرىنچى جۈملە، ناھايىتى ياخشى."},
        {"client_id": "spk_mega", "path": make_clip("m2.wav"), "sentence": "ئىككىنچى جۈملە؟"},
        {"client_id": "spk_mega", "path": make_clip("m3.wav"), "sentence": "ئۈچىنچى جۈملە؛ ياخشى."},
        {"client_id": "spk_mega", "path": make_clip("m4.wav"), "sentence": "تۆتىنچى جۈملە!"},
        {"client_id": "spk_mega", "path": make_clip("m5.wav"), "sentence": "بەشىنچى جۈملە."},
        # Normal disjoint train speaker
        {"client_id": "spk_tr_ok", "path": make_clip("ok1.wav"), "sentence": "قەشقەر قەدىمىي شەھەر."},
    ]

    for fname, rows in (("test.tsv", test_rows), ("dev.tsv", dev_rows), ("validated.tsv", val_rows)):
        with (cv_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["client_id", "path", "sentence"], delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    out_dir = tmp_path / "manifests"
    wav_dir = tmp_path / "wavs"
    stats = prepare_manifests.prepare_cv28(
        cv_ug_dir=cv_dir,
        wav_dir=wav_dir,
        out_dir=out_dir,
        target_dev_hours=0.0,
        target_test_hours=0.0,
        max_clips_per_speaker=2,
        min_duration=0.5,
        max_duration=30.0,
        workers=1,
        skip_transcode=True,
    )

    tr = [json.loads(l) for l in (out_dir / "cv28_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dv = [json.loads(l) for l in (out_dir / "cv28_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ts = [json.loads(l) for l in (out_dir / "cv28_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Zero speaker overlap across all 3 splits
    s_tr = {r["speaker"] for r in tr}
    s_dv = {r["speaker"] for r in dv}
    s_ts = {r["speaker"] for r in ts}
    assert s_tr.isdisjoint(s_dv)
    assert s_tr.isdisjoint(s_ts)
    assert s_dv.isdisjoint(s_ts)

    # Mega-speaker capped at 2 clips (deterministically m1, m2)
    mega_clips = [r for r in tr if r["speaker"] == "spk_mega"]
    assert len(mega_clips) == 2
    assert len(tr) == 3  # 2 from spk_mega + 1 from spk_tr_ok
    assert len(dv) == 1
    assert len(ts) == 2

    # Audit stats accurately record every drop reason
    assert stats["dropped"]["speaker_overlap_prevented"] == 3
    assert stats["dropped"]["cyrillic"] == 1
    assert stats["dropped"]["cjk"] == 1
    assert stats["dropped"]["duration"] == 1
    assert stats["dropped"]["speaker_cap"] == 3
    assert (out_dir / "manifest_stats.json").exists()

    # Build Lhotse-compatible CutSet .jsonl.gz & mix JSONs
    cuts_dir = tmp_path / "cuts"
    cuts_res = prepare_manifests.build_cuts_and_mixes(
        manifests=[out_dir / "cv28_train.jsonl", out_dir / "cv28_dev.jsonl"],
        out_dir=cuts_dir,
        lang="ug",
        write_mixes=True,
    )
    assert cuts_res["cuts"]["cv28_train"]["cuts"] == 3
    assert (cuts_dir / "cv28_train.jsonl.gz").exists()
    assert (cuts_dir / "mix_stage2.json").exists()
    with gzip.open(cuts_dir / "cv28_train.jsonl.gz", "rt", encoding="utf-8") as gz:
        cut_lines = [json.loads(line) for line in gz if line.strip()]
    assert len(cut_lines) == 3
    assert cut_lines[0]["supervisions"][0]["language"] == "ug"


def test_prepare_thuyg20_and_stage_mixes(tmp_path: Path):
    thuyg_dir = tmp_path / "data_thuyg20"
    noise_dir = tmp_path / "test_noise"
    uey_dir = tmp_path / "uey_csvs"
    uey_dir.mkdir(parents=True)

    _write_dummy_wav(thuyg_dir / "data" / "F1000_001.wav", duration_s=1.2)
    _write_dummy_wav(thuyg_dir / "data" / "F1001_002.wav", duration_s=1.4)
    _write_dummy_wav(thuyg_dir / "data" / "F1002_003.wav", duration_s=1.6)
    _write_dummy_wav(noise_dir / "0db" / "F1002_003.wav", duration_s=1.6)

    (uey_dir / "train_data _uey.csv").write_text(
        "file,text\ndata\\F1000_001.wav,بۈگۈن ھاۋا ياخشى.\n", encoding="utf-8"
    )
    (uey_dir / "valid_data _uey.csv").write_text(
        "file,text\ndata\\F1001_002.wav,ئۈرۈمچى گۈزەل شەھەر.\n", encoding="utf-8"
    )
    (uey_dir / "test_data_uey.csv").write_text(
        "file,text\ndata\\F1002_003.wav,قەشقەر قەدىمىي شەھەر.\n", encoding="utf-8"
    )

    out_dir = tmp_path / "thuyg_manifests"
    stats = prepare_manifests.prepare_thuyg20(
        thuyg_dir=thuyg_dir,
        uey_csv_dir=uey_dir,
        out_dir=out_dir,
        test_noise_dir=noise_dir,
        fetch_uey_csvs=False,
    )
    assert stats["splits"]["train"]["utterances"] == 1
    assert stats["splits"]["dev"]["utterances"] == 1
    assert stats["splits"]["test"]["utterances"] == 1
    assert stats["splits"]["test_noise"]["utterances"] == 1

    # Also test mix_smoke + mix_stage1 + mix_stage2 generation together
    cv_train = out_dir / "cv28_train.jsonl"
    cv_train.write_text((out_dir / "thuyg20_train.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    cuts_res = prepare_manifests.build_cuts_and_mixes(
        manifests=[out_dir / "thuyg20_train.jsonl", cv_train],
        out_dir=tmp_path / "cuts",
        lang="ug",
        write_mixes=True,
    )
    assert set(cuts_res["mixes"].keys()) == {"mix_smoke", "mix_stage1", "mix_stage2"}
    stage1 = json.loads(Path(cuts_res["mixes"]["mix_stage1"]).read_text(encoding="utf-8"))
    assert sorted(stage1.values()) == [0.04, 0.96]


def test_export_unwraps_qat_and_ddp_keys(tmp_path: Path):
    raw = {
        "module.encoder.encoders.0.proj.parametrizations.weight.original": np.ones((4, 4), dtype=np.float32),
        "module.encoder.encoders.0.proj.parametrizations.weight.0.scale": np.ones((4,), dtype=np.float32),
        "module.decoder.conv.weight": np.zeros((2, 1, 3), dtype=np.float32),
    }
    ckpt_path = tmp_path / "qat_ddp.safetensors"
    save_file(raw, str(ckpt_path))
    sd = export_ug_tzf.load_model_state(ckpt_path)
    assert set(sd.keys()) == {"encoder.encoders.0.proj.weight", "decoder.conv.weight"}
    assert sd["encoder.encoders.0.proj.weight"].detach().float().cpu().numpy().shape == (4, 4)

