import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_v2_1_data import _write_normalized_mix  # noqa: E402
from build_v2_2_data import clean_headword, select_new_sentences, sentence_key, split_dictionary  # noqa: E402
from build_v2_data import _make_lhotse_cut, _write_jsonl_gz  # noqa: E402


def test_clean_headword():
    assert clean_headword("پالⅠ") == "پال"
    assert clean_headword("ئابايا ") == "ئابايا"
    assert clean_headword("library") is None
    assert clean_headword("") is None


def test_split_dictionary_shares_no_word():
    entries = [(str(i), "ئانا" + "ب" * (i // 2)) for i in range(100)]  # every word recorded twice
    train, test = split_dictionary(entries, n_test=5)
    assert len(test) == 5
    assert not {sentence_key(w) for _, w in train} & {sentence_key(w) for _, w in test}


def test_select_new_sentences():
    def row(i, spk, s):
        return {"path": f"c{i}.mp3", "client_id": spk, "sentence": s}

    rows = [
        row(1, "a", "ئانا كەلدى."), row(2, "b", "ئانا كەلدى"),  # same sentence: keep one
        row(3, "a", "دادا كەتتى"), row(4, "test", "بالا ئوينىدى"),  # held-out speaker
        row(5, "b", "كىتاب ئوقۇدۇم"),  # held-out sentence
        row(6, "b", "سۇ ئىچتىم"),  # clip already used
    ]
    got = select_new_sentences(
        rows, blocked_speakers={"test"}, used_stems={"c6"}, used_sentences=set(),
        held_out_sentences={sentence_key("كىتاب ئوقۇدۇم.")}, per_speaker=5, limit=10,
    )
    assert sorted(sentence_key(r["sentence"]) for r in got) == sorted(map(sentence_key, ["ئانا كەلدى", "دادا كەتتى"]))


def test_mix_leaves_out_tiny_sources(tmp_path):
    def manifest(name, n):
        p = tmp_path / name
        _write_jsonl_gz(p, [_make_lhotse_cut(f"{name}{i}", Path("x.wav"), 2.0, "ئانا") for i in range(n)])
        return p

    big, tiny = manifest("big.jsonl.gz", 300), manifest("tiny.jsonl.gz", 4)
    mix = json.loads(_write_normalized_mix(tmp_path / "mix.json", [(big, 0.9), (tiny, 0.1)]).read_text())
    assert mix == {str(big): 1.0}
