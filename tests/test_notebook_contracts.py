"""Contract tests verifying notebook CLI invocations and TinyAsrFFI C-API event assembly."""

from __future__ import annotations

import ast
import ctypes
import gzip
import importlib
import json
from pathlib import Path
import re
import shlex
import sys
from typing import Any

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_train_runner
import eval_asr
import export_ug_tzf
import prepare_init_ckpt
import prepare_manifests
import tinyasr_ffi
import train_ug_tokenizer

SCRIPT_PARSERS = {
    "prepare_manifests.py": prepare_manifests.build_parser,
    "train_ug_tokenizer.py": train_ug_tokenizer.build_parser,
    "prepare_init_ckpt.py": prepare_init_ckpt.build_parser,
    "colab_train_runner.py": colab_train_runner.build_parser,
    "export_ug_tzf.py": export_ug_tzf.build_parser,
    "eval_asr.py": eval_asr.build_parser,
}


def _extract_notebook_script_invocations(nb_path: Path) -> list[tuple[str, list[str]]]:
    """Extract every (script_name, argv_list) invocation from a Jupyter notebook."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    invocations: list[tuple[str, list[str]]] = []

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))

        # 1. Shell magic lines: !python3 scripts/<name>.py ...
        for raw_line in source.splitlines():
            line = raw_line.strip()
            if not line.startswith("!"):
                continue
            m = re.match(r"^!\s*python3?\s+scripts/([a-zA-Z0-9_]+\.py)\s+(.*)$", line)
            if not m:
                continue
            script_name, arg_str = m.group(1), m.group(2)
            # Replace notebook {var} interpolations with valid dummy values
            def _sub_var(match: re.Match[str]) -> str:
                var = match.group(1).strip()
                if "pad_flag" in var:
                    return "--pad-end 0.5,0.2,1.0,/content/noise_wavs"
                return f"/tmp/{var}"

            expanded = re.sub(r"\{([^}]+)\}", _sub_var, arg_str)
            argv = shlex.split(expanded)
            invocations.append((script_name, argv))

        # 2. Python AST subprocess.run(['python3', 'scripts/<name>.py', ...])
        # Replace IPython magics (! and %) with indented 'pass' to preserve block indentation
        py_lines = []
        for ln in source.splitlines():
            stripped = ln.lstrip()
            if stripped.startswith(("!", "%")):
                indent = ln[: len(ln) - len(stripped)]
                py_lines.append(f"{indent}pass")
            else:
                py_lines.append(ln)
        tree = ast.parse("\n".join(py_lines))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not (isinstance(node.func, ast.Attribute) and node.func.attr == "run"):
                continue
            if not node.args or not isinstance(node.args[0], ast.List):
                continue
            elts = node.args[0].elts
            if len(elts) < 2:
                continue
            if not (isinstance(elts[1], ast.Constant) and isinstance(elts[1].value, str)):
                continue
            m = re.match(r"^scripts/([a-zA-Z0-9_]+\.py)$", elts[1].value)
            if not m:
                continue
            script_name = m.group(1)
            argv: list[str] = []
            for elt in elts[2:]:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    argv.append(elt.value)
                else:
                    argv.append("/tmp/dummy_arg")
            invocations.append((script_name, argv))

    return invocations


@pytest.mark.parametrize(
    "nb_name",
    [
        "01_data_and_tokenizer.ipynb",
        "02_smoke_test_thuyg20.ipynb",
        "03_train_qat_export_eval.ipynb",
    ],
)
def test_notebook_cli_contracts_zero_mismatch(nb_name: str) -> None:
    nb_path = NOTEBOOKS_DIR / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    invocations = _extract_notebook_script_invocations(nb_path)
    assert invocations, f"Expected at least one scripts/*.py invocation in {nb_name}"

    for script_name, argv in invocations:
        assert script_name in SCRIPT_PARSERS, f"Unknown script in {nb_name}: {script_name}"
        parser = SCRIPT_PARSERS[script_name]()
        # Must parse with zero SystemExit / unrecognized arguments
        ns = parser.parse_args(argv)
        assert ns is not None


def test_prepare_init_ckpt_donor_presets() -> None:
    parser = prepare_init_ckpt.build_parser()
    ns = parser.parse_args([
        "--donor", "/tmp/donor.safetensors",
        "--donor-type", "kk-ky",
        "--target-vocab", "1056",
        "--output", "/tmp/out.safetensors",
    ])
    assert ns.donor_type == "kk-ky"
    assert ns.target_vocab == 1056
    assert prepare_init_ckpt.DONOR_PRESETS["kk-ky"] == {"donor_vocab": 3104, "donor_lang_rows": "0,1"}
    assert prepare_init_ckpt.DONOR_PRESETS["uz"] == {"donor_vocab": 4128, "donor_lang_rows": "1"}
    assert prepare_init_ckpt.DONOR_PRESETS["tk"] == {"donor_vocab": 2080, "donor_lang_rows": "0"}
    assert prepare_init_ckpt.DONOR_PRESETS["fa"] == {"donor_vocab": 1056, "donor_lang_rows": "0"}


def test_export_ug_tzf_positional_and_named_flags() -> None:
    parser = export_ug_tzf.build_parser()
    ns_pos = parser.parse_args(["/tmp/ckpt.pt", "/tmp/tok", "/tmp/out.tzf.gz"])
    assert ns_pos.ckpt == Path("/tmp/ckpt.pt")
    assert ns_pos.tok_dir == Path("/tmp/tok")
    assert ns_pos.out == Path("/tmp/out.tzf.gz")

    ns_named = parser.parse_args([
        "--tinyasr-train-dir", "/content/TinyASR/train",
        "--checkpoint", "/tmp/ckpt.pt",
        "--tok-dir", "/tmp/tok",
        "--output", "/tmp/out.tzf.gz",
    ])
    assert ns_named.ckpt_flag == Path("/tmp/ckpt.pt")
    assert ns_named.tok_dir_flag == Path("/tmp/tok")
    assert ns_named.out_flag == Path("/tmp/out.tzf.gz")
    assert ns_named.tinyasr_train_dir == Path("/content/TinyASR/train")


def test_prepare_thuyg20_stages_wavs_under_audio_out_dir(tmp_path: Path) -> None:
    thuyg_dir = tmp_path / "raw_thuyg"
    clean_dir = thuyg_dir / "data"
    noise_dir = thuyg_dir / "test_noise" / "0db_car"
    clean_dir.mkdir(parents=True)
    noise_dir.mkdir(parents=True)

    pcm = np.zeros(16000, dtype=np.float32)
    for stem in ("S1_01", "S1_02", "S2_01"):
        sf.write(clean_dir / f"{stem}.wav", pcm, 16000, subtype="PCM_16")
    sf.write(noise_dir / "S2_01.wav", pcm, 16000, subtype="PCM_16")

    csv_dir = tmp_path / "uey_csvs"
    csv_dir.mkdir()
    (csv_dir / "train_data _uey.csv").write_text("file,text\ndata/S1_01.wav,ياخشىمۇسىز\n", encoding="utf-8")
    (csv_dir / "valid_data _uey.csv").write_text("file,text\ndata/S1_02.wav,رەھمەت\n", encoding="utf-8")
    (csv_dir / "test_data_uey.csv").write_text("file,text\ndata/S2_01.wav,خەير خوش\n", encoding="utf-8")

    staged_dir = tmp_path / "audio_16k" / "thuyg20"
    out_dir = tmp_path / "manifests"

    stats = prepare_manifests.prepare_thuyg20(
        thuyg_dir=thuyg_dir,
        uey_csv_dir=csv_dir,
        out_dir=out_dir,
        wav_dir=staged_dir,
    )
    assert stats["splits"]["train"]["utterances"] == 1
    assert stats["splits"]["test_noise"]["utterances"] == 1

    train_row = json.loads((out_dir / "thuyg20_train.jsonl").read_text(encoding="utf-8").strip())
    noise_row = json.loads((out_dir / "thuyg20_test_noise.jsonl").read_text(encoding="utf-8").strip())
    assert Path(train_row["audio"]).is_relative_to(staged_dir.resolve() / "clean")
    assert Path(noise_row["audio"]).is_relative_to(staged_dir.resolve() / "noise")
    assert Path(train_row["audio"]).exists()
    assert Path(noise_row["audio"]).exists()


def test_train_ug_tokenizer_reads_lhotse_jsonl_gz_and_eval_manifests(tmp_path: Path) -> None:
    train_gz = tmp_path / "train.jsonl.gz"
    eval_gz = tmp_path / "dev.jsonl.gz"

    train_texts = [
        "ياخشىمۇسىز، بۈگۈن ھاۋا بەك ياخشى.",
        "ئۈرۈمچى شەھىرى ناھايىتى گۈزەل!",
        "سىز قەيەرگە بارىسىز؟ مەن مەكتەپكە بارىمەن.",
        "ئۇيغۇر تىلى مول ۋە گۈزەل تىل.",
    ] * 8
    eval_texts = [
        "ياخشىمۇسىز، سىز قەيەرگە بارىسىز؟",
        "بۈگۈن ھاۋا بەك ياخشى.",
    ]

    with gzip.open(train_gz, "wt", encoding="utf-8") as gz:
        for i, t in enumerate(train_texts):
            gz.write(json.dumps({"id": f"tr_{i}", "supervisions": [{"text": t}]}, ensure_ascii=False) + "\n")
    with gzip.open(eval_gz, "wt", encoding="utf-8") as gz:
        for i, t in enumerate(eval_texts):
            gz.write(json.dumps({"id": f"ev_{i}", "supervisions": [{"text": t}]}, ensure_ascii=False) + "\n")

    tok_dir = tmp_path / "tok_ug"
    report = train_ug_tokenizer.train_ug_tokenizer(
        tok_dir=tok_dir,
        manifests=[train_gz],
        eval_manifests=[eval_gz],
        size=128,
        lang="ug",
        overwrite=True,
    )
    assert report["v5_unk_count"] == 0
    assert "eval" in report
    assert report["eval"]["num_lines"] == 2
    assert report["eval"]["v5_unk_count"] == 0


# ---------------------------------------------------------------------------
# Mock ctypes FFI tests for scripts/tinyasr_ffi.py & eval_asr.run_tinyasr_ffi
# ---------------------------------------------------------------------------

class _MockTinyAsrLib:
    """Offline mock of libtinyasr C-API matching upstream include/tinyasr.h."""

    def __init__(
        self,
        stream_push_events: list[list[dict[str, Any]]],
        stream_finish_events: list[dict[str, Any]],
        file_chunks: list[list[dict[str, Any]]],
    ) -> None:
        self.loaded_paths: tuple[Path, Path] | None = None
        self.loaded_contents: tuple[bytes, bytes] | None = None
        self.threads_set: int | None = None
        self.stream_push_sizes: list[int] = []
        self.file_push_sizes: list[int] = []
        self.file_beam: int | None = None
        self._stream_push_events = list(stream_push_events)
        self._stream_finish_events = list(stream_finish_events)
        self._file_chunks = list(file_chunks)
        self._stream_idx = 0
        self._file_idx = 0
        self._file_finished = False
        self.freed_models = False

    def tinyasr_version(self) -> int:
        return 10

    def tinyasr_load_file(self, asr_path: bytes, vad_path: bytes, err: Any, err_len: int) -> int:
        p_asr = Path(asr_path.decode("utf-8"))
        p_vad = Path(vad_path.decode("utf-8"))
        self.loaded_paths = (p_asr, p_vad)
        self.loaded_contents = (p_asr.read_bytes(), p_vad.read_bytes())
        return 0x1001

    def tinyasr_free(self, m: int) -> None:
        self.freed_models = True

    def tinyasr_set_threads(self, m: int, threads: int) -> None:
        self.threads_set = threads

    def tinyasr_session_new(self, m: int, lang: bytes, clock: Any, beam: int, low_cpu: int, err: Any, err_len: int) -> int:
        assert lang == b"ug"
        self._stream_idx = 0
        return 0x2002

    def tinyasr_session_push(self, s: int, pcm_ptr: Any, n: int) -> bytes:
        self.stream_push_sizes.append(int(n))
        if self._stream_idx < len(self._stream_push_events):
            ev = self._stream_push_events[self._stream_idx]
            self._stream_idx += 1
            return json.dumps(ev, ensure_ascii=False).encode("utf-8")
        return b"[]"

    def tinyasr_session_finish(self, s: int) -> bytes:
        return json.dumps(self._stream_finish_events, ensure_ascii=False).encode("utf-8")

    def tinyasr_session_free(self, s: int) -> None:
        pass

    def tinyasr_file_new(self, m: int, lang: bytes, beam: int, err: Any, err_len: int) -> int:
        assert lang == b"ug"
        self.file_beam = beam
        self._file_idx = 0
        self._file_finished = False
        return 0x3003

    def tinyasr_file_push(self, f: int, pcm_ptr: Any, n: int) -> None:
        self.file_push_sizes.append(int(n))

    def tinyasr_file_finish(self, f: int) -> None:
        self._file_finished = True

    def tinyasr_file_next(self, f: int) -> bytes | None:
        if not self._file_finished:
            return None
        if self._file_idx < len(self._file_chunks):
            chunk = self._file_chunks[self._file_idx]
            self._file_idx += 1
            return json.dumps(chunk, ensure_ascii=False).encode("utf-8")
        return None

    def tinyasr_file_free(self, f: int) -> None:
        pass


def test_tinyasr_ffi_gz_decompression_and_event_assembly(tmp_path: Path) -> None:
    model_gz = tmp_path / "ug.tzf.gz"
    vad_gz = tmp_path / "silero_vad.onnx.gz"
    with gzip.open(model_gz, "wb") as f:
        f.write(b"TZF7_FAKE_MODEL")
    with gzip.open(vad_gz, "wb") as f:
        f.write(b"ONNX_FAKE_VAD")

    mock_lib = _MockTinyAsrLib(
        stream_push_events=[
            [{"type": "commit", "words": [{"text": "ياخشىمۇسىز"}, {"text": "،", "join": True}]}],
            [{"type": "partial", "open": [{"text": "بۈگۈن"}], "tail": [{"text": "ياخشى"}]}],
        ],
        stream_finish_events=[
            {
                "type": "replace",
                "words": [
                    {"text": "ياخشىمۇسىز"},
                    {"text": "،", "join": True},
                    {"text": "بۈگۈن"},
                    {"text": "ھاۋا"},
                ],
            },
            {"type": "partial", "open": [], "tail": [{"text": "ياخشى"}, {"text": ".", "join": True}]},
        ],
        file_chunks=[
            [{"text": "ياخشىمۇسىز"}, {"text": "،", "join": True}],
            [{"text": "رەھمەت"}, {"text": "!", "join": True}],
        ],
    )

    pcm = np.zeros(16000 + 5120, dtype=np.float32)  # 1.32 s
    with tinyasr_ffi.TinyAsrFFI(None, model_gz, vad_gz, threads=4, _lib=mock_lib) as ffi:
        assert ffi.version() == 10
        assert mock_lib.threads_set == 4
        assert mock_lib.loaded_paths is not None
        assert mock_lib.loaded_paths[0].suffix == ".tzf"
        assert mock_lib.loaded_paths[1].suffix == ".onnx"
        assert mock_lib.loaded_contents == (b"TZF7_FAKE_MODEL", b"ONNX_FAKE_VAD")

        res_stream = ffi.transcribe_streaming(pcm, lang="ug", chunk_samples=5120, beam=1, low_cpu=1)
        assert res_stream["text"] == "ياخشىمۇسىز، بۈگۈن ھاۋا ياخشى."
        assert mock_lib.stream_push_sizes == [5120, 5120, 5120, 5120, 640]
        assert res_stream["rtf"] >= 0.0

        res_file = ffi.transcribe_full_context(pcm, lang="ug", beam=4)
        assert mock_lib.file_beam == 4
        assert mock_lib.file_push_sizes == [16000, 5120]
        assert res_file["text"] == "ياخشىمۇسىز، رەھمەت!"
        assert res_file["rtf"] >= 0.0

    assert mock_lib.freed_models is True


def test_eval_asr_mean_rtf_in_report() -> None:
    refs = [{"id": "u1", "text": "ياخشىمۇسىز، رەھمەت."}]
    hyps = [{"id": "u1", "text": "ياخشىمۇسىز، رەھمەت.", "rtf": 0.085}]
    report = eval_asr.evaluate_predictions(refs, hyps, dataset_name="cv28_test", mode="streaming_320ms")
    assert report["mean_rtf"] == pytest.approx(0.085)
    md = eval_asr.render_markdown_report(report)
    assert "Mean RTF" in md
    assert "0.0850" in md
