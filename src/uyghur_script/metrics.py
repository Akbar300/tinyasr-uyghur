"""Pure-Python ASR evaluation metrics (CER, WER, and aligned Punctuation F1)."""

from __future__ import annotations

import re
from typing import Sequence, TypeVar

T = TypeVar("T")

_EVAL_PUNCT_CHARS = "،؟؛«».,!?;:\"'()—–-…"
_RE_EVAL_PUNCT = re.compile("[" + re.escape(_EVAL_PUNCT_CHARS) + "]")
_RE_MULTI_SPACE = re.compile(r"\s+")


def strip_punct_for_eval(text: str) -> str:
    """Strip Arabic and Latin punctuation and collapse whitespace for CER/WER."""
    if not text:
        return ""
    cleaned = _RE_EVAL_PUNCT.sub(" ", text)
    return _RE_MULTI_SPACE.sub(" ", cleaned).strip()


def _levenshtein_counts(ref: Sequence[T], hyp: Sequence[T]) -> tuple[int, int, int, int]:
    """Compute exact (distance, substitutions, insertions, deletions) via DP."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m, 0, m, 0
    if m == 0:
        return n, 0, 0, n

    # Each cell stores (edits, subs, ins, dels).
    prev = [(j, 0, j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr = [(i, 0, 0, i)] + [(0, 0, 0, 0)] * m
        r_item = ref[i - 1]
        for j in range(1, m + 1):
            if r_item == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                # Deletion (from ref)
                d_ed, d_sub, d_ins, d_del = prev[j]
                cand_del = (d_ed + 1, d_sub, d_ins, d_del + 1)
                # Insertion (into hyp)
                i_ed, i_sub, i_ins, i_del = curr[j - 1]
                cand_ins = (i_ed + 1, i_sub, i_ins + 1, i_del)
                # Substitution
                s_ed, s_sub, s_ins, s_del = prev[j - 1]
                cand_sub = (s_ed + 1, s_sub + 1, s_ins, s_del)

                best = cand_sub
                if cand_del[0] < best[0]:
                    best = cand_del
                if cand_ins[0] < best[0]:
                    best = cand_ins
                curr[j] = best
        prev = curr

    return prev[m]


def compute_cer_wer(
    references: list[str],
    hypotheses: list[str],
    strip_punct: bool = True,
) -> dict[str, float | int]:
    """Compute exact corpus-level CER and WER with S/I/D breakdowns."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses"
        )

    char_sub = char_ins = char_del = char_ref_total = char_hyp_total = 0
    word_sub = word_ins = word_del = word_ref_total = word_hyp_total = 0

    for ref_raw, hyp_raw in zip(references, hypotheses):
        if strip_punct:
            ref = strip_punct_for_eval(ref_raw)
            hyp = strip_punct_for_eval(hyp_raw)
        else:
            ref = _RE_MULTI_SPACE.sub(" ", ref_raw).strip()
            hyp = _RE_MULTI_SPACE.sub(" ", hyp_raw).strip()

        ref_chars = list(ref)
        hyp_chars = list(hyp)
        _, cs, ci, cd = _levenshtein_counts(ref_chars, hyp_chars)
        char_sub += cs
        char_ins += ci
        char_del += cd
        char_ref_total += len(ref_chars)
        char_hyp_total += len(hyp_chars)

        ref_words = ref.split()
        hyp_words = hyp.split()
        _, ws, wi, wd = _levenshtein_counts(ref_words, hyp_words)
        word_sub += ws
        word_ins += wi
        word_del += wd
        word_ref_total += len(ref_words)
        word_hyp_total += len(hyp_words)

    char_edits = char_sub + char_ins + char_del
    word_edits = word_sub + word_ins + word_del

    if char_ref_total > 0:
        cer = char_edits / char_ref_total
    else:
        cer = 0.0 if char_hyp_total == 0 else 1.0

    if word_ref_total > 0:
        wer = word_edits / word_ref_total
    else:
        wer = 0.0 if word_hyp_total == 0 else 1.0

    return {
        "cer": cer,
        "wer": wer,
        "char_substitutions": char_sub,
        "char_insertions": char_ins,
        "char_deletions": char_del,
        "char_edits": char_edits,
        "char_ref_total": char_ref_total,
        "word_substitutions": word_sub,
        "word_insertions": word_ins,
        "word_deletions": word_del,
        "word_edits": word_edits,
        "word_ref_total": word_ref_total,
        "num_utterances": len(references),
    }


def _extract_word_punct_slots(
    text: str, target_set: frozenset[str]
) -> list[tuple[str, str | None]]:
    """Parse text into ``(word, trailing_target_punct)`` pairs.

    Standalone punctuation tokens attach to the preceding word slot when one
    exists; otherwise they occupy their own empty-word slot so punctuation on
    otherwise empty inputs is still accounted for.
    """
    slots: list[tuple[str, str | None]] = []
    for tok in text.split():
        # Find the last target punctuation mark in the token's trailing punctuation.
        trailing_mark: str | None = None
        end = len(tok)
        while end > 0 and tok[end - 1] in _EVAL_PUNCT_CHARS:
            if trailing_mark is None and tok[end - 1] in target_set:
                trailing_mark = tok[end - 1]
            end -= 1

        word = strip_punct_for_eval(tok[:end])
        if word:
            slots.append((word, trailing_mark))
        elif trailing_mark is not None:
            if slots:
                prev_word, prev_mark = slots[-1]
                slots[-1] = (prev_word, trailing_mark if prev_mark is None else prev_mark)
            else:
                slots.append(("", trailing_mark))
    return slots


def _align_slots(
    ref_slots: list[tuple[str, str | None]],
    hyp_slots: list[tuple[str, str | None]],
) -> list[tuple[tuple[str, str | None] | None, tuple[str, str | None] | None]]:
    """Align reference and hypothesis word slots by word-level edit distance."""
    n = len(ref_slots)
    m = len(hyp_slots)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        rw = ref_slots[i - 1][0]
        for j in range(1, m + 1):
            cost = 0 if rw == hyp_slots[j - 1][0] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    aligned: list[tuple[tuple[str, str | None] | None, tuple[str, str | None] | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and dp[i][j]
            == dp[i - 1][j - 1] + (0 if ref_slots[i - 1][0] == hyp_slots[j - 1][0] else 1)
        ):
            aligned.append((ref_slots[i - 1], hyp_slots[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append((ref_slots[i - 1], None))
            i -= 1
        else:
            aligned.append((None, hyp_slots[j - 1]))
            j -= 1

    aligned.reverse()
    return aligned


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_punct_f1(
    references: list[str],
    hypotheses: list[str],
    targets: tuple[str, ...] = ("،", "؟", "."),
) -> dict[str, object]:
    """Compute word-aligned punctuation precision, recall, and F1 per mark, micro, and macro."""
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(hypotheses)} hypotheses"
        )

    target_set = frozenset(targets)
    counts = {mark: {"tp": 0, "fp": 0, "fn": 0} for mark in targets}

    for ref, hyp in zip(references, hypotheses):
        ref_slots = _extract_word_punct_slots(ref, target_set)
        hyp_slots = _extract_word_punct_slots(hyp, target_set)
        for r_slot, h_slot in _align_slots(ref_slots, hyp_slots):
            r_mark = r_slot[1] if r_slot is not None else None
            h_mark = h_slot[1] if h_slot is not None else None
            for mark in targets:
                if r_mark == mark and h_mark == mark:
                    counts[mark]["tp"] += 1
                elif r_mark != mark and h_mark == mark:
                    counts[mark]["fp"] += 1
                elif r_mark == mark and h_mark != mark:
                    counts[mark]["fn"] += 1

    per_mark: dict[str, dict[str, float | int]] = {}
    total_tp = total_fp = total_fn = 0
    active_f1s: list[float] = []

    for mark in targets:
        c = counts[mark]
        stats = _prf(c["tp"], c["fp"], c["fn"])
        per_mark[mark] = stats
        total_tp += c["tp"]
        total_fp += c["fp"]
        total_fn += c["fn"]
        if (c["tp"] + c["fp"] + c["fn"]) > 0:
            active_f1s.append(float(stats["f1"]))

    micro = _prf(total_tp, total_fp, total_fn)
    macro_f1 = sum(active_f1s) / len(active_f1s) if active_f1s else 0.0

    return {
        "precision": micro["precision"],
        "recall": micro["recall"],
        "f1": micro["f1"],
        "per_mark": per_mark,
        "micro": micro,
        "macro_f1": macro_f1,
    }
