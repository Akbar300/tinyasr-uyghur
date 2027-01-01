import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_models import regressions, surely_worse  # noqa: E402
from launch_v2_2 import STEPS  # noqa: E402


def suite(edits):
    return {"n": len(edits), "cer": sum(edits) / (20 * len(edits)), "empty": 0, "clips": [[e, 20] for e in edits]}


def test_one_bad_clip_is_not_a_regression_but_a_steady_loss_is():
    base = {"cv28": suite([1] * 100)}
    assert regressions({"cv28": suite([1] * 99 + [20])}, base) == []
    assert regressions({"cv28": suite([2] * 50 + [1] * 50)}, base)
    assert not surely_worse([[1, 20]] * 100, [[1, 20]] * 100)


def test_stage_ends_are_saved_checkpoints():
    assert [s % n for s, n in zip(STEPS[1:], (500, 250, 300))] == [0, 0, 0]
