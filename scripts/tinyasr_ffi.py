#!/usr/bin/env python3
"""Python ctypes FFI wrapper for dkaraush/tinyasr C API (include/tinyasr.h).

Build the shared library with zero edits to dkaraush/tinyasr:
    cargo rustc --release --features c-api -- --crate-type cdylib

Produces:
    target/release/libtinyasr.so     (Linux / Colab)
    target/release/libtinyasr.dylib  (macOS)
"""

from __future__ import annotations

import ctypes
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
DEFAULT_STREAM_CHUNK_SAMPLES = 5120  # 320 ms @ 16 kHz
DEFAULT_FILE_CHUNK_SAMPLES = 16000   # 1.0 s @ 16 kHz
ERR_BUF_SIZE = 1024


def maybe_decompress_gz(path: str | Path, tmp_dir: Path) -> Path:
    """If ``path`` ends with ``.gz``, decompress it into ``tmp_dir`` and return the uncompressed path."""
    src = Path(path)
    if src.suffix.lower() != ".gz":
        return src
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_name = src.stem
    dst = tmp_dir / out_name
    if dst.exists():
        # Avoid name collision if two different .gz files share the same stem
        dst = tmp_dir / f"{abs(hash(str(src.resolve())))}_{out_name}"
    with gzip.open(src, "rb") as gz_in, dst.open("wb") as raw_out:
        shutil.copyfileobj(gz_in, raw_out, length=1024 * 1024)
    return dst


def join_tinyasr_words(words: list[dict[str, Any]]) -> str:
    """Join tinyasr word dicts inserting spaces unless ``word.get('join')`` is truthy."""
    parts: list[str] = []
    for word in words:
        text = str(word.get("text", ""))
        if not text:
            continue
        if parts and not word.get("join"):
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def assemble_streaming_events(event_batches: list[list[dict[str, Any]]]) -> tuple[str, list[dict[str, Any]]]:
    """Assemble committed/replaced/final-partial words from streaming JSON event batches."""
    committed: list[dict[str, Any]] = []
    pending_partial: list[dict[str, Any]] = []

    for batch in event_batches:
        for ev in batch:
            ev_type = ev.get("type")
            if ev_type == "commit":
                committed.extend(ev.get("words") or [])
                pending_partial = []
            elif ev_type == "replace":
                committed = list(ev.get("words") or [])
                pending_partial = []
            elif ev_type == "partial":
                open_words = list(ev.get("open") or [])
                tail_words = list(ev.get("tail") or [])
                pending_partial = open_words + tail_words

    if pending_partial:
        committed.extend(pending_partial)

    return join_tinyasr_words(committed), committed


def _parse_json_ptr(raw: bytes | str | None) -> Any:
    if not raw:
        return None
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = text.strip()
    if not text:
        return None
    return json.loads(text)


def _load_pcm_16k_mono(wav_or_pcm: str | Path | np.ndarray) -> tuple[np.ndarray, float]:
    """Load a 16 kHz mono float32 waveform from a path or numpy array."""
    if isinstance(wav_or_pcm, (str, Path)):
        data, sr = sf.read(str(wav_or_pcm), dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected 16000 Hz audio, got {sr} Hz: {wav_or_pcm}")
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
    else:
        arr = np.asarray(wav_or_pcm, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1, dtype=np.float32)
        elif arr.ndim != 1:
            raise ValueError(f"Expected 1D or 2D PCM array, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, float(len(arr)) / float(SAMPLE_RATE)


class TinyAsrFFI:
    """In-process ctypes wrapper over ``libtinyasr.{so,dylib}``."""

    def __init__(
        self,
        lib_path: str | Path | None,
        model_tzf: str | Path,
        vad_onnx: str | Path,
        *,
        threads: int = 1,
        _lib: Any = None,
    ) -> None:
        self._models: int | None = None
        self._tmpdir = tempfile.TemporaryDirectory(prefix="tinyasr_ffi_")
        try:
            tmp_root = Path(self._tmpdir.name)
            self._model_path = maybe_decompress_gz(model_tzf, tmp_root)
            self._vad_path = maybe_decompress_gz(vad_onnx, tmp_root)

            if _lib is not None:
                self._lib = _lib
            else:
                if lib_path is None:
                    raise ValueError("lib_path is required when _lib is not provided")
                self._lib = ctypes.CDLL(str(Path(lib_path).resolve()))
                self._configure_signatures(self._lib)

            err_buf = ctypes.create_string_buffer(ERR_BUF_SIZE)
            models = self._lib.tinyasr_load_file(
                str(self._model_path).encode("utf-8"),
                str(self._vad_path).encode("utf-8"),
                err_buf,
                ERR_BUF_SIZE,
            )
            if not models:
                err_msg = err_buf.value.decode("utf-8", errors="replace").strip() or "tinyasr_load_file returned NULL"
                raise RuntimeError(f"Failed to load tinyasr model: {err_msg}")
            self._models = models

            if threads and threads > 1:
                self._lib.tinyasr_set_threads(self._models, int(threads))
        except Exception:
            self.close()
            raise

    @staticmethod
    def _configure_signatures(lib: ctypes.CDLL) -> None:
        c_float_p = ctypes.POINTER(ctypes.c_float)

        lib.tinyasr_version.argtypes = []
        lib.tinyasr_version.restype = ctypes.c_uint32

        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = ctypes.c_void_p

        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None

        lib.tinyasr_session_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_session_new.restype = ctypes.c_void_p

        lib.tinyasr_session_push.argtypes = [ctypes.c_void_p, c_float_p, ctypes.c_size_t]
        lib.tinyasr_session_push.restype = ctypes.c_char_p

        lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_finish.restype = ctypes.c_char_p

        lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_free.restype = None

        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p

        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, c_float_p, ctypes.c_size_t]
        lib.tinyasr_file_push.restype = None

        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None

        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p

        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

    def version(self) -> int:
        return int(self._lib.tinyasr_version())

    def close(self) -> None:
        if getattr(self, "_models", None):
            try:
                self._lib.tinyasr_free(self._models)
            finally:
                self._models = None
        if getattr(self, "_tmpdir", None) is not None:
            try:
                self._tmpdir.cleanup()
            finally:
                self._tmpdir = None

    def __enter__(self) -> "TinyAsrFFI":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def transcribe_streaming(
        self,
        wav_or_pcm: str | Path | np.ndarray,
        *,
        lang: str = "ug",
        chunk_samples: int = DEFAULT_STREAM_CHUNK_SAMPLES,
        beam: int = 1,
        low_cpu: int = 1,
    ) -> dict[str, Any]:
        """Stream audio in ``chunk_samples`` (default 5120 = 320 ms) chunks via ``tinyasr_session_*``."""
        if not self._models:
            raise RuntimeError("TinyAsrFFI is closed")
        pcm, audio_sec = _load_pcm_16k_mono(wav_or_pcm)

        err_buf = ctypes.create_string_buffer(ERR_BUF_SIZE)
        t0 = time.perf_counter()
        sess = self._lib.tinyasr_session_new(
            self._models,
            lang.encode("utf-8"),
            None,
            int(beam),
            int(low_cpu),
            err_buf,
            ERR_BUF_SIZE,
        )
        if not sess:
            err_msg = err_buf.value.decode("utf-8", errors="replace").strip() or "tinyasr_session_new returned NULL"
            raise RuntimeError(f"Failed to create tinyasr session: {err_msg}")

        event_batches: list[list[dict[str, Any]]] = []
        try:
            n_total = len(pcm)
            step = max(1, int(chunk_samples))
            for start in range(0, n_total, step):
                chunk = np.ascontiguousarray(pcm[start : start + step], dtype=np.float32)
                ptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                raw = self._lib.tinyasr_session_push(sess, ptr, len(chunk))
                parsed = _parse_json_ptr(raw)
                if isinstance(parsed, list):
                    event_batches.append(parsed)

            raw_fin = self._lib.tinyasr_session_finish(sess)
            parsed_fin = _parse_json_ptr(raw_fin)
            if isinstance(parsed_fin, list):
                event_batches.append(parsed_fin)
        finally:
            self._lib.tinyasr_session_free(sess)

        elapsed = time.perf_counter() - t0
        text, words = assemble_streaming_events(event_batches)
        rtf = (elapsed / audio_sec) if audio_sec > 0 else 0.0
        return {
            "text": text,
            "words": words,
            "audio_sec": round(audio_sec, 4),
            "elapsed_sec": round(elapsed, 6),
            "rtf": round(rtf, 6),
        }

    def transcribe_full_context(
        self,
        wav_or_pcm: str | Path | np.ndarray,
        *,
        lang: str = "ug",
        beam: int = 4,
        chunk_samples: int = DEFAULT_FILE_CHUNK_SAMPLES,
    ) -> dict[str, Any]:
        """Transcribe a full file in sliding-window full-context mode via ``tinyasr_file_*``."""
        if not self._models:
            raise RuntimeError("TinyAsrFFI is closed")
        pcm, audio_sec = _load_pcm_16k_mono(wav_or_pcm)

        err_buf = ctypes.create_string_buffer(ERR_BUF_SIZE)
        t0 = time.perf_counter()
        fobj = self._lib.tinyasr_file_new(
            self._models,
            lang.encode("utf-8"),
            int(beam),
            err_buf,
            ERR_BUF_SIZE,
        )
        if not fobj:
            err_msg = err_buf.value.decode("utf-8", errors="replace").strip() or "tinyasr_file_new returned NULL"
            raise RuntimeError(f"Failed to create tinyasr file decoder: {err_msg}")

        words: list[dict[str, Any]] = []
        try:
            n_total = len(pcm)
            step = max(1, int(chunk_samples))
            for start in range(0, n_total, step):
                chunk = np.ascontiguousarray(pcm[start : start + step], dtype=np.float32)
                ptr = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.tinyasr_file_push(fobj, ptr, len(chunk))
                while True:
                    raw = self._lib.tinyasr_file_next(fobj)
                    if not raw:
                        break
                    parsed = _parse_json_ptr(raw)
                    if isinstance(parsed, list):
                        words.extend(parsed)

            self._lib.tinyasr_file_finish(fobj)
            while True:
                raw = self._lib.tinyasr_file_next(fobj)
                if not raw:
                    break
                parsed = _parse_json_ptr(raw)
                if isinstance(parsed, list):
                    words.extend(parsed)
        finally:
            self._lib.tinyasr_file_free(fobj)

        elapsed = time.perf_counter() - t0
        text = join_tinyasr_words(words)
        rtf = (elapsed / audio_sec) if audio_sec > 0 else 0.0
        return {
            "text": text,
            "words": words,
            "audio_sec": round(audio_sec, 4),
            "elapsed_sec": round(elapsed, 6),
            "rtf": round(rtf, 6),
        }
