"""Leave-one-out verification, driven by a scripted model so no call leaves the machine."""

from __future__ import annotations

import pytest

from src.tracing import TraceItem, capture
from src.verify import (
    BASELINES,
    meaning_compare,
    noise_floor,
    precision_recall_f1,
    render,
    similarity,
    verify,
)

KEY = "payment_service retries charges three times before raising PaymentTimeout"
FILLER = "the readme describes installing dependencies with poetry"


def _trace():
    return capture(
        "how does payment_service handle timeouts",
        [
            TraceItem(id="key", label="payments.py", content=KEY, source="stub"),
            TraceItem(id="filler", label="README", content=FILLER, source="stub"),
        ],
        None,
    )


def _scripted(full: str, without_key: str, *, wobble: list[str] | None = None):
    """An ``ask`` that answers from whatever the context holds."""
    wobble = list(wobble or [])
    calls = []

    def ask(question: str, context: str) -> str:
        calls.append(context)
        if "payment_service retries" not in context:
            return without_key
        if wobble:
            return wobble.pop(0)
        return full

    ask.calls = calls
    return ask


FULL = "payment_service retries charges three times then raises PaymentTimeout"
GONE = "The context does not say."


def test_removing_the_needed_item_marks_it_needed_and_only_it():
    ask = _scripted(FULL, GONE)
    result = verify(_trace(), ask)

    needed = {item.id: item.needed for item in result.items}
    assert needed == {"key": True, "filler": False}
    assert result.noise == 0.0


def test_baselines_are_asked_the_configured_number_of_times():
    ask = _scripted(FULL, GONE)
    verify(_trace(), ask, baselines=4)
    # four baselines, then one call per item
    assert len(ask.calls) == 4 + 2


def test_default_is_three_baselines():
    assert BASELINES == 3
    ask = _scripted(FULL, GONE)
    verify(_trace(), ask)
    assert len(ask.calls) == 3 + 2


def test_fewer_than_two_baselines_is_refused():
    with pytest.raises(ValueError):
        verify(_trace(), _scripted(FULL, GONE), baselines=1)


def test_noise_floor_is_the_widest_pair_not_the_first():
    a, b, c = "alpha beta gamma", "alpha beta gamma", "delta epsilon zeta"
    # The first two agree; only the third run shows the model's real spread.
    assert noise_floor([a, b, c], similarity) == 1.0
    assert noise_floor([a, b], similarity) == 0.0


def test_a_wobbly_model_raises_the_bar_for_needed():
    # The third baseline drifts, so the floor rises and a small move no longer counts.
    drift = "payment_service retries charges three times then raises error"
    ask = _scripted(FULL, GONE, wobble=[FULL, FULL, drift])
    result = verify(_trace(), ask)
    assert result.noise > 0.0
    assert {item.id: item.needed for item in result.items}["key"] is True


def test_meaning_fields_stay_empty_without_compare():
    result = verify(_trace(), _scripted(FULL, GONE))
    assert result.meaning_noise is None
    assert all(item.meaning_moved is None and item.needed_by_meaning is None for item in result.items)
    assert "confusion_by_meaning" not in result.as_dict()


def test_a_reworded_answer_moves_by_words_but_not_by_meaning():
    """The case meaning exists for: removing an item changes the wording, not the content."""
    reworded = "PaymentTimeout is raised after payment_service has retried a charge three times"

    def ask(question, context):
        return FULL if "README" in context else reworded

    # A stand-in for the embedding model: these two answers mean the same thing.
    same = {frozenset((FULL, reworded))}
    compare = lambda a, b: 1.0 if a == b or frozenset((a, b)) in same else 0.0  # noqa: E731

    result = verify(_trace(), ask, compare=compare)
    filler = {item.id: item for item in result.items}["filler"]
    assert filler.needed is True             # words: the answer looks changed
    assert filler.needed_by_meaning is False  # meaning: it is the same answer
    assert filler.meaning_moved == 0.0


def test_word_fields_do_not_change_when_compare_is_added():
    plain = verify(_trace(), _scripted(FULL, GONE))
    with_meaning = verify(_trace(), _scripted(FULL, GONE), compare=lambda a, b: 1.0 if a == b else 0.0)
    for left, right in zip(plain.items, with_meaning.items):
        assert (left.overlap, left.answer_moved, left.needed) == (right.overlap, right.answer_moved, right.needed)
    assert plain.noise == with_meaning.noise


def test_confusion_counts_each_combination():
    result = verify(_trace(), _scripted(FULL, GONE))
    counts = result.confusion()
    assert sum(counts.values()) == 2
    # key shares most of the answer and was needed; filler shares nothing and was not.
    assert counts == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_precision_recall_f1():
    assert precision_recall_f1({"tp": 3, "fp": 1, "fn": 3, "tn": 5}) == pytest.approx((0.75, 0.5, 0.6))


def test_precision_recall_f1_reports_none_not_zero_when_undefined():
    assert precision_recall_f1({"tp": 0, "fp": 0, "fn": 0, "tn": 4}) == (None, None, None)
    assert precision_recall_f1({"tp": 0, "fp": 2, "fn": 1, "tn": 0}) == (0.0, 0.0, None)


def test_render_shows_meaning_columns_only_when_measured():
    plain = render(verify(_trace(), _scripted(FULL, GONE)))
    assert "meaning" not in plain
    assert "precision" in plain

    meaning = render(verify(_trace(), _scripted(FULL, GONE), compare=lambda a, b: 1.0 if a == b else 0.0))
    assert "needed-by-meaning" in meaning
    assert "Against labels by meaning" in meaning


class _FixedVectors:
    """Two-dimensional stand-in embedder: answers about payments point one way."""

    dimension = 2
    identity = "fixed-2"

    def embed(self, text):
        return [1.0, 0.0] if "payment" in text.lower() else [0.0, 1.0]


def test_meaning_compare_is_cosine_through_similarity():
    from src.analysis.similarity import Similarity

    compare = meaning_compare(Similarity(_FixedVectors()))
    assert compare("payment retries", "Payment timeouts") == pytest.approx(1.0)
    assert compare("payment retries", "no idea") == pytest.approx(0.0)
    assert compare("", "anything") == 0.0
    assert compare("same", "same") == 1.0
