import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from label_podcasts import agreement, choose_rule, distance, join_speech, plausible  # noqa: E402


def test_join_speech_joins_short_pauses_and_respects_limits():
    assert join_speech([(0, 1.5), (1.8, 4), (6, 7), (20, 33), (33.2, 40)]) == [(0, 4), (20, 33), (33.2, 40)]


def test_distance_and_agreement():
    assert distance("ياخشىمۇسىز", "") == 1.0
    a = agreement({"v2.2": "مەن باردىم", "whisper": "مەن باردىم", "w2v": "مەن كەلدىم"})
    assert a["v2.2+whisper"] == 0 and a["all"] == a["v2.2+w2v"] > 0


def _row(s, e):
    return {"score": {"v2.2+whisper": s, "all": s}, "err": {"v2.2": e, "whisper": e, "w2v": e + 5}, "n": 100}


def test_choose_rule_takes_the_loosest_that_is_clean_enough():
    rows = [_row(0.0, 1)] * 10 + [_row(0.1, 6)] * 10 + [_row(0.3, 40)] * 10
    rule, _ = choose_rule(rows, 0.05, 5)
    assert (rule["max"], rule["clips"], rule["cer"]) == (0.25, 20, 0.035) or (rule["max"] < 0.3 and rule["clips"] == 20)
    assert rule["label"] != "w2v"
    assert choose_rule([_row(0.0, 50)] * 10, 0.05, 5)[0] is None


def test_plausible():
    assert plausible("مەن بۈگۈن مەكتەپكە باردىم", 2.5)
    assert not plausible("مەن OK دېدىم ئۇنىڭغا", 2)
    assert not plausible("مەن بۈگۈن مەكتەپكە باردىم", 12)


def test_spot_check_rejections_are_left_out():
    from launch_podcast_ab import without

    assert without([{"id": "a"}, {"id": "b"}], {"a"}) == [{"id": "b"}]


def test_round2_accepts_a_close_pair_or_three_that_roughly_agree():
    from launch_podcast_round2 import accept

    t = "مەن بۈگۈن مەكتەپكە باردىم"  # 25 letters and spaces
    assert accept(t, t, "باشقا گەپ")
    assert accept(t, t[:-2], t)  # two letters apart, and the third model agrees
    assert not accept(t, t[:-2], "باشقا گەپ")
    assert not accept("", "", "")
