import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import data_gate as g  # noqa: E402


def _manifest(tmp_path, name, rows):
    lines = []
    for cid, spk, text, audio in rows:
        wav = tmp_path / f"{cid}.wav"
        wav.write_bytes(audio)
        lines.append(json.dumps({
            "id": cid,
            "supervisions": [{"text": text, "speaker": spk}],
            "recording": {"sources": [{"source": str(wav)}]},
        }, ensure_ascii=False))
    p = tmp_path / name
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def test_gate_blocks_conflicts_and_leaks(tmp_path):
    clean = _manifest(tmp_path, "clean.jsonl", [("folk-UYZH-S-1-S01", "S01", "بالا كەلدى", b"A")])
    wrong = _manifest(tmp_path, "wrong.jsonl", [("folk-UYZH-W-1-S04", "S04", "كىتاب", b"A")])
    test = _manifest(tmp_path, "test.jsonl", [("t-1", "S09", "بالا كەلدى", b"A")])
    other = _manifest(tmp_path, "other.jsonl", [("t-2", "S09", "ئالما", b"Z")])
    assert g.main(["--train", str(clean), "--test", str(other)]) == 0
    assert g.main(["--train", str(clean), str(wrong)]) == 2
    assert g.main(["--train", str(clean), "--test", str(test)]) == 2


def test_label_check_isolates_one_bad_speaker_and_type(tmp_path):
    rows = [(f"folk-UYZH-{k}-{i}-{s}", s, "بالا مەكتەپكە كەلدى", f"{k}{i}{s}".encode())
            for k in "SW" for s in ("S01", "S04") for i in range(20)]
    flat = g.read_manifest(_manifest(tmp_path, "m.jsonl", rows))
    decode = lambda w: "تامامەن باشقا بىر گەپ" if "-W-" in w and "S04" in w else "بالا مەكتەپكە كەلدى"  # noqa: E731
    blocked = [r["group"] for r in g.check_labels(flat, decode) if r["blocked"]]
    assert blocked == ["m.jsonl|folk-UYZH-W|S04"]
