import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from launch_conv_ab import add_source, paired_diff, usable


def test_usable_drops_pinyin_digits_and_bad_matches():
    assert usable("ھە، شۇنداق بولىدۇ؟ - ياخشى.", 0.3)
    assert not usable("بار cئۇīھۇàجì دەيدۇ", 0.1)
    assert not usable("ساەت 5 تە", 0.1)
    assert not usable("ھە شۇ شۇ.", 0.8)
    assert not usable("  ", 0.0)


def test_add_source_keeps_the_other_proportions():
    m = add_source({"a": 0.6, "b": 0.3}, "c", 0.1)
    assert abs(sum(m.values()) - 1) < 1e-5 and m["c"] == 0.1 and abs(m["a"] / m["b"] - 2) < 1e-4


def test_paired_diff_sign_and_interval():
    base = [[5, 10]] * 50
    d, lo, hi = paired_diff([[4, 10]] * 50, base)
    assert abs(d + 0.1) < 1e-9 and lo <= d <= hi < 0
    assert paired_diff(base, base) == (0, 0, 0)
