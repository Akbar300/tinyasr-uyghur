"""Unit and integration tests for colab_train_runner.py, eval_asr.py, web patch, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "colab_train_runner.py"
EVAL_SCRIPT = REPO_ROOT / "scripts" / "eval_asr.py"
PATCH_FILE = REPO_ROOT / "web" / "dkaraush_tinyasr_ug.patch"
JS_CONVERTER = REPO_ROOT / "web" / "uyghur_uly_converter.js"
UPSTREAM_DKARAUSH = REPO_ROOT / "upstream" / "dkaraush-tinyasr"
UPSTREAM_RECIPE = REPO_ROOT / "upstream" / "TinyASR" / "train" / "recipes" / "zapformer_c6.json"


def _write_dummy_config(tmp_path: Path) -> Path:
    if UPSTREAM_RECIPE.is_file():
        return UPSTREAM_RECIPE
    cfg = tmp_path / "zapformer_ug_c6.json"
    cfg.write_text(
        json.dumps(
            {
                "recipe": "zapformer_v10",
                "tokenizer_size": 1024,
                "env": {"V5_MIXED_SPLIT": "1", "V5_MAX_CUTS": "320"},
                "args": {"use-bf16": 1, "zap-compile-enc": 1, "tdt-prune-range": 10},
            }
        ),
        encoding="utf-8",
    )
    return cfg


def _run_runner_dry(extra_args: list[str]) -> tuple[subprocess.CompletedProcess[str], dict | None]:
    proc = subprocess.run(
        [PYTHON, str(RUNNER_SCRIPT), *extra_args, "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = proc.stdout.strip()
    if stdout.startswith("{"):
        # Extract JSON block printed before "# PREP:" / "# TRAIN:" lines
        json_lines = []
        for line in stdout.splitlines():
            if line.startswith("# PREP:") or line.startswith("# TRAIN:"):
                break
            json_lines.append(line)
        return proc, json.loads("\n".join(json_lines))
    return proc, None


def _base_runner_args(tmp_path: Path, exp_dir: Path) -> list[str]:
    cfg = _write_dummy_config(tmp_path)
    tok_dir = tmp_path / "tok_ug"
    tok_dir.mkdir(exist_ok=True)
    mix_path = tmp_path / "mix.json"
    mix_path.write_text("{}", encoding="utf-8")
    dev_path = tmp_path / "dev.jsonl.gz"
    dev_path.write_bytes(b"")
    return [
        "--tinyasr-train-dir",
        str(REPO_ROOT / "upstream" / "TinyASR" / "train"),
        "--config",
        str(cfg),
        "--exp-dir",
        str(exp_dir),
        "--tok-dir",
        str(tok_dir),
        "--mix",
        str(mix_path),
        "--dev",
        str(dev_path),
        "--langs",
        "ug",
        "--max-duration",
        "1000",
        "--save-every",
        "500",
    ]


def test_runner_fresh_start(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_s1"
    init_ckpt = tmp_path / "init_ug_from_kk_ky.safetensors"
    init_ckpt.write_bytes(b"dummy")
    icefall_dir = tmp_path / "icefall"
    icefall_dir.mkdir()

    args = _base_runner_args(tmp_path, exp_dir) + [
        "--init-ckpt",
        str(init_ckpt),
        "--end-step",
        "18000",
        "--cooldown",
        "2500",
        "--lr-scale",
        "0.35",
        "--pad-end",
        "0.5,0.2,1.0,/content/noise_wavs",
        "--icefall-root",
        str(icefall_dir),
    ]
    _, plan = _run_runner_dry(args)
    assert plan is not None
    assert plan["mode"] == "fresh_start"
    assert plan["should_skip"] is False
    assert plan["resume_step"] == 0
    assert plan["checkpoint_prep_cmd"] is not None
    assert str(exp_dir.resolve() / "init.pt") in plan["checkpoint_prep_cmd"]

    cmd = plan["command"]
    assert "--start-batch" in cmd and cmd[cmd.index("--start-batch") + 1] == "0"
    assert "--v5-init" in cmd and cmd[cmd.index("--v5-init") + 1] == str(exp_dir.resolve() / "init.pt")
    assert "--v5-max-steps" in cmd and cmd[cmd.index("--v5-max-steps") + 1] == "18000"
    assert "--v5-pad-end" in cmd and cmd[cmd.index("--v5-pad-end") + 1] == "0.5,0.2,1.0,/content/noise_wavs"

    env = plan["env"]
    assert env["V5_LANGS"] == "ug"
    assert env["V5_OWN_PIECES"] == "ug"
    assert env["V5_TOK_SIZE"] == "1024"
    assert env["V5_RECIPE"] == "zapformer_v10"
    assert str(icefall_dir.resolve()) in env["PYTHONPATH"]
    assert "support/tdt" in env["PYTHONPATH"] or "support\\tdt" in env["PYTHONPATH"]


def test_runner_mid_run_auto_resume(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_resume"
    exp_dir.mkdir()
    (exp_dir / "checkpoint-2000.pt").write_bytes(b"ckpt2000")
    (exp_dir / "checkpoint-6500.pt").write_bytes(b"ckpt6500")
    # Zero-byte corrupt checkpoint must be ignored
    (exp_dir / "checkpoint-9000.pt").write_bytes(b"")

    init_ckpt = tmp_path / "init_ug_from_kk_ky.safetensors"
    init_ckpt.write_bytes(b"dummy")

    args = _base_runner_args(tmp_path, exp_dir) + [
        "--init-ckpt",
        str(init_ckpt),
        "--end-step",
        "18000",
        "--cooldown",
        "2500",
    ]
    _, plan = _run_runner_dry(args)
    assert plan is not None
    assert plan["mode"] == "resume"
    assert plan["resume_step"] == 6500
    assert plan["checkpoint_prep_cmd"] is None

    cmd = plan["command"]
    assert "--v5-init" not in cmd
    assert "--start-batch" in cmd and cmd[cmd.index("--start-batch") + 1] == "6500"
    assert "--v5-max-steps" in cmd and cmd[cmd.index("--v5-max-steps") + 1] == "18000"


def test_runner_completed_run_skips_cleanly(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_done"
    exp_dir.mkdir()
    (exp_dir / "checkpoint-18000.pt").write_bytes(b"done")

    args = _base_runner_args(tmp_path, exp_dir) + [
        "--end-step",
        "18000",
        "--cooldown",
        "2500",
    ]
    proc, plan = _run_runner_dry(args)
    assert proc.returncode == 0
    assert plan is None
    assert "Already reached target step 18000 >= 18000; skipping training." in proc.stdout


def test_runner_qat_start_and_resume(tmp_path: Path) -> None:
    qat_dir = tmp_path / "exp_qat"
    soup_ckpt = tmp_path / "soup_fp32.pt"
    soup_ckpt.write_bytes(b"soup")

    # 1. Fresh QAT start from soup_fp32.pt
    args = _base_runner_args(tmp_path, qat_dir) + [
        "--qat",
        "--init-ckpt",
        str(soup_ckpt),
        "--start-step",
        "22000",
        "--end-step",
        "23500",
        "--cooldown",
        "1500",
        "--lr-scale",
        "0.105",
    ]
    _, plan_start = _run_runner_dry(args)
    assert plan_start is not None
    assert plan_start["mode"] == "qat_start"
    assert plan_start["resume_step"] == 22000
    assert plan_start["checkpoint_prep_cmd"] is not None
    assert str(qat_dir.resolve() / "checkpoint-22000.pt") in plan_start["checkpoint_prep_cmd"]
    assert plan_start["env"]["V5_FREEZE_DEC_JOIN"] == "1"
    cmd = plan_start["command"]
    assert "--v5-init" not in cmd
    assert "--start-batch" in cmd and cmd[cmd.index("--start-batch") + 1] == "22000"
    assert "--qat-scheme" in cmd and cmd[cmd.index("--qat-scheme") + 1] == "all=4g64,join=8,dec=8,embed=8"

    # 2. Interrupted mid-QAT at checkpoint-22600.pt -> auto-resume
    qat_dir.mkdir(parents=True, exist_ok=True)
    (qat_dir / "checkpoint-22000.pt").write_bytes(b"soup")
    (qat_dir / "checkpoint-22600.pt").write_bytes(b"midqat")

    _, plan_resume = _run_runner_dry(args)
    assert plan_resume is not None
    assert plan_resume["mode"] == "qat_resume"
    assert plan_resume["resume_step"] == 22600
    assert plan_resume["checkpoint_prep_cmd"] is None
    assert plan_resume["env"]["V5_FREEZE_DEC_JOIN"] == "1"
    cmd_r = plan_resume["command"]
    assert "--start-batch" in cmd_r and cmd_r[cmd_r.index("--start-batch") + 1] == "22600"
    assert "--v5-init" not in cmd_r


def test_eval_asr_end_to_end(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.jsonl"
    hyp_path = tmp_path / "hyp.jsonl"
    out_json = tmp_path / "eval.json"
    out_md = tmp_path / "eval.md"

    refs = [
        {"id": "utt_1", "audio": "/tmp/a.wav", "text": "ئەسسالامۇئەلەيكۇم، ياخشىمۇسىز؟"},
        {"id": "utt_2", "audio": "/tmp/b.wav", "text": "ئىنگلىز تىلى، ئىسھاق ۋە سەئىد."},
        {"id": "utt_3", "audio": "/tmp/c.wav", "text": "بۈگۈن ھاۋا ناھايىتى ياخشى."},
    ]
    hyps = [
        {"id": "utt_1", "text": "ئەسسالامۇئەلەيكۇم، ياخشىمۇسىز؟"},  # exact match
        {"id": "utt_2", "text": "ئىنگلىز تىلى ئىسھاق ۋە سەئىد."},  # missing comma only
        {"id": "utt_3", "text": "بۈگۈن ھاۋا ياخشى."},  # deleted one word, period ok
    ]
    ref_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in refs) + "\n", encoding="utf-8")
    hyp_path.write_text("\n".join(json.dumps(h, ensure_ascii=False) for h in hyps) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            PYTHON,
            str(EVAL_SCRIPT),
            "--ref-jsonl",
            str(ref_path),
            "--hyp-jsonl",
            str(hyp_path),
            "--dataset-name",
            "cv28_test",
            "--mode",
            "streaming_320ms",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cv28_test" in proc.stdout

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["dataset"] == "cv28_test"
    assert report["mode"] == "streaming_320ms"
    assert report["num_utterances"] == 3
    assert report["missing_hypotheses"] == 0

    # Stripped WER: 1 deleted word out of 11 total words across 3 utterances
    assert 0.0 < report["normalized_no_punct"]["wer"] < 0.2
    # Punctuated CER should be strictly higher than stripped CER because utt_2 missed a comma
    assert report["punctuated"]["cer"] > report["normalized_no_punct"]["cer"]

    # Punctuation F1: refs have 2 commas, 1 question mark, 2 periods (5 total);
    # hyps have 1 comma, 1 question mark, 2 periods (4 TP, 0 FP, 1 FN -> P=1.0, R=0.8)
    pf1 = report["punctuation_f1"]
    assert pf1["precision"] == pytest.approx(1.0)
    assert pf1["recall"] == pytest.approx(0.8)
    assert pf1["per_mark"]["؟"]["f1"] == pytest.approx(1.0)
    assert pf1["per_mark"]["."]["f1"] == pytest.approx(1.0)

    # Check Strict ULY 2008 conversion in samples
    samples = {s["id"]: s for s in report["samples"]}
    assert samples["utt_1"]["hyp_uly_2008"] == "essalamu'eleykum, yaxshimusiz?"
    assert samples["utt_2"]["hyp_uly_2008"] == "in'gliz tili is'haq we se'id."
    assert samples["utt_3"]["hyp_uly_2008"] == "bügün hawa yaxshi."

    md_text = out_md.read_text(encoding="utf-8")
    assert "Strict ULY 2008" in md_text
    assert "in'gliz tili is'haq we se'id." in md_text


def test_eval_asr_cli_cmd_caching(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.jsonl"
    hyp_cache = tmp_path / "cached_hyps.jsonl"
    ref_path.write_text(
        json.dumps({"id": "u1", "audio": "/tmp/fake.wav", "text": "ياخشىمۇسىز؟"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    cli_cmd = f'{PYTHON} -c "print(\'ياخشىمۇسىز؟\')"'
    subprocess.run(
        [
            PYTHON,
            str(EVAL_SCRIPT),
            "--ref-jsonl",
            str(ref_path),
            "--hyp-jsonl",
            str(hyp_cache),
            "--tinyasr-cli-cmd",
            cli_cmd,
            "--dataset-name",
            "thuyg20_test_clean",
            "--mode",
            "full_context_beam4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert hyp_cache.is_file()
    cached = [json.loads(line) for line in hyp_cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert cached == [{"id": "u1", "text": "ياخشىمۇسىز؟"}]


def test_web_patch_applies_cleanly() -> None:
    assert PATCH_FILE.is_file()
    assert UPSTREAM_DKARAUSH.is_dir()
    proc = subprocess.run(
        ["git", "-C", str(UPSTREAM_DKARAUSH), "apply", "--check", str(PATCH_FILE)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"git apply --check failed: {proc.stderr}"


def test_web_js_converter() -> None:
    assert JS_CONVERTER.is_file()
    node_bin = shutil.which("node")
    if node_bin is None:
        text = JS_CONVERTER.read_text(encoding="utf-8")
        assert "export function ueyToUly" in text
        return

    script = (
        f"import {{ ueyToUly }} from {json.dumps(JS_CONVERTER.as_uri())};"
        "const cases = ["
        "  ['ئەسسالامۇئەلەيكۇم، ياخشىمۇسىز؟', \"essalamu'eleykum, yaxshimusiz?\"],"
        "  ['ئىنگلىز، گھا، ئىسھاق، غاز، شەھەر، ژۇرنال، مەسئۇل؛', \"in'gliz, g'ha, is'haq, ghaz, sheher, zhurnal, mes'ul;\"],"
        "  ['بۈگۈن ئۆيدە ۋە ئېلېكتر', 'bügün öyde we ëlëktr']"
        "];"
        "for (const [inp, exp] of cases) {"
        "  const got = ueyToUly(inp);"
        "  if (got !== exp) { console.error({ inp, exp, got }); process.exit(1); }"
        "}"
        "console.log('JS_CONVERTER_OK');"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "JS_CONVERTER_OK" in proc.stdout


@pytest.mark.parametrize(
    "nb_name,expected_snippets",
    [
        (
            "01_data_and_tokenizer.ipynb",
            [
                "1796968067738-cv-corpus-28.0-2026-12-04-ug.tar.gz",
                "prepare_manifests.py",
                "train_ug_tokenizer.py",
                "audio_16k_shards",
            ],
        ),
        (
            "02_smoke_test_thuyg20.ipynb",
            [
                "snapshot_download",
                "prepare_init_ckpt.py",
                "colab_train_runner.py",
                "export_ug_tzf.py",
                "eval_asr.py",
            ],
        ),
        (
            "03_train_qat_export_eval.ipynb",
            [
                "mix_stage1.json",
                "mix_stage2.json",
                "soup_fp32.pt",
                "--qat",
                "export_ug_tzf.py",
                "eval_report.md",
            ],
        ),
    ],
)
def test_notebooks_valid_nbformat4(nb_name: str, expected_snippets: list[str]) -> None:
    nb_path = REPO_ROOT / "notebooks" / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5
    md_cells = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert md_cells and code_cells
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        assert src.strip(), f"Empty cell found in {nb_name}"
    full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for snippet in expected_snippets:
        assert snippet in full_text, f"Expected '{snippet}' in {nb_name}"
