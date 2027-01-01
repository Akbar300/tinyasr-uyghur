import random
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import eou_head as H  # noqa: E402


def _name(s):
    return struct.pack("<H", len(s)) + s.encode()


def _tzf():
    """One f32 tensor and one 4-bit tensor, then the token table."""
    b = b"TZF7" + struct.pack("<I", 1) + _name("arch") + struct.pack("<i", 1) + struct.pack("<I", 1) + _name("lang.0") + _name("ug")
    b += struct.pack("<I", 2) + _name("a") + struct.pack("<BBI", 0, 1, 3)
    b += b"\0" * (-len(b) % 4) + np.arange(3, dtype="<f4").tobytes()
    b += _name("bb") + struct.pack("<BBII", 1, 2, 2, 64) + struct.pack("<BIB", 4, 64, 1)
    b += b"\0" * (-len(b) % 4) + bytes(64) + bytes(4)
    return b, struct.pack("<I", 1) + _name("x")


def test_attach_only_adds_the_head():
    body, tail = _tzf()
    at, count, end, names = H.split_tzf(body + tail)
    assert (count, end, names) == (2, len(body), ["a", "bb"])
    new = H.attach(body + tail, {"pos": np.ones((50, 2), np.float32), "att.bias": np.ones(1, np.float32)})
    assert H.split_tzf(new)[3] == ["a", "bb", "eou_head.pos", "eou_head.att.bias"]
    assert new[:at] == body[:at] and new[at + 4:end] == body[at + 4:] and new.endswith(tail)


def test_examples_are_labelled_by_where_they_stop():
    x = np.random.default_rng(0).normal(0, 0.1, 5 * H.SR).astype(np.float32)
    w = [{"text": t, "start": s, "end": e} for t, s, e in (("a", 0.1, 0.5), ("b", 0.6, 1.0), ("c", 1.6, 2.0), ("d.", 2.1, 3.0))]
    got = {k: (y, len(a) / H.SR) for y, k, a in H.examples(x, w, True, random.Random(0))}
    assert got["end"][0] == 1 and 3.3 < got["end"][1] < 3.6
    assert got["cut"][0] == 0 and got["cut"][1] < 2.6
    assert got["pause"][0] == 0 and 1.29 < got["pause"][1] < 1.6
    assert "end" not in {k for _, k, _ in H.examples(x, w, False, random.Random(0))}


def test_threshold_never_goes_below_zero():
    assert H.threshold(np.array([-5.0] * 100), 0.03) == 0
    assert H.threshold(np.linspace(0, 1, 101), 0.03) > 0.96


def test_patch_cap_wait_is_idempotent(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    sess = src / "session.rs"
    sess.write_text("            } else if q == if head { 75 } else { 40 } {\n                self.end_sentence();\n")
    H.patch_cap_wait(tmp_path)
    out = sess.read_text()
    assert H.CAP_WAIT_NEW in out
    assert H.CAP_WAIT_OLD not in out
    H.patch_cap_wait(tmp_path)
    assert sess.read_text() == out
