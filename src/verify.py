"""Leave-one-out: check the used/unused verdict against what the answer needed.

The viewer calls an item *used* when it shares enough words with the answer. That
is a cheap guess, and it can be wrong both ways: a paraphrased item looks
unused, and an item that shares words by chance looks used. This measures
instead. The question is answered from all the retrieved items, then once more
with each item removed. An item the answer depended on changes the answer when
it is gone.

Models do not answer identically twice even with nothing removed, so the
baseline is asked ``BASELINES`` times and the widest difference between any two
of those answers sets the noise floor. An item counts as **needed** only when
removing it moves the answer further than that, by ``MARGIN``.

How far an answer moved is measured by word sets (Jaccard). Words read a
reworded answer that says the same thing as a large move, which marks items
needed that were not. Passing ``compare`` adds a second measurement, by
meaning, beside the first: ``meaning_moved`` and ``needed_by_meaning`` are
filled in and the word-based fields stay as they were, so the two can be
compared on the same answers.

This is slow and costs model calls (``len(items) + BASELINES`` per trace), so
it is a separate, offline command and never part of recording or viewing a
trace.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Callable

from .tracing import Trace, TraceItem, is_used, overlap_score, tokens

#: How much further than the noise floor an answer must move to count as changed.
MARGIN = 0.15
#: How many times the unchanged question is asked to set the noise floor.
BASELINES = 3
#: Characters of each item put in front of the model.
ITEM_CHARS = 1500

Ask = Callable[[str, str], str]
#: Similarity of two answers, 1.0 for the same answer.
Compare = Callable[[str, str], float]

PROMPT = (
    "Answer the question using only the context below. If the context does not "
    "contain the answer, say so in one sentence.\n\nContext:\n{context}\n\nQuestion: {question}"
)


def similarity(a: str, b: str) -> float:
    """Word-set Jaccard similarity of two answers, 1.0 for identical word sets."""
    left, right = tokens(a), tokens(b)
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def meaning_compare(similarity_model=None) -> Compare:
    """A ``Compare`` by sentence embedding (all-MiniLM-L6-v2): cosine of the two answers.

    Needs the ``embeddings`` extra. The model reads at most 256 word pieces, so
    the tail of a long answer is not compared.
    """
    if similarity_model is None:
        from .analysis.similarity import Similarity

        similarity_model = Similarity()

    def compare(a: str, b: str) -> float:
        if a == b:
            return 1.0
        if not a.strip() or not b.strip():
            return 0.0
        return similarity_model.scores(a, [b])[0]

    return compare


def noise_floor(answers: list[str], compare: Compare) -> float:
    """The widest distance between any two of the unchanged answers."""
    return max((1.0 - compare(a, b) for a, b in combinations(answers, 2)), default=0.0)


def context_of(items: list[TraceItem]) -> str:
    return "\n\n".join(f"[{item.label or item.id}]\n{(item.content or '')[:ITEM_CHARS]}" for item in items)


@dataclass
class ItemVerdict:
    id: str
    label: str | None
    overlap: float | None
    overlap_says_used: bool | None
    answer_moved: float
    needed: bool
    meaning_moved: float | None = None
    needed_by_meaning: bool | None = None


@dataclass
class Verification:
    query: str
    baseline: str
    noise: float
    meaning_noise: float | None = None
    items: list[ItemVerdict] = field(default_factory=list)

    @property
    def agreement(self) -> float | None:
        judged = [item for item in self.items if item.overlap_says_used is not None]
        if not judged:
            return None
        return sum(item.overlap_says_used == item.needed for item in judged) / len(judged)

    def confusion(self, *, by_meaning: bool = False) -> dict[str, int]:
        """Word-overlap verdicts against the leave-one-out labels, counted.

        ``tp`` overlap said used and the item was needed, ``fp`` used but not
        needed, ``fn`` unused but needed, ``tn`` unused and not needed. Items
        missing either verdict are left out.
        """
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for item in self.items:
            needed = item.needed_by_meaning if by_meaning else item.needed
            if item.overlap_says_used is None or needed is None:
                continue
            key = ("t" if item.overlap_says_used == needed else "f") + ("p" if item.overlap_says_used else "n")
            counts[key] += 1
        return counts

    def as_dict(self) -> dict:
        data = asdict(self)
        data["agreement"] = self.agreement
        data["confusion"] = self.confusion()
        if self.meaning_noise is not None:
            data["confusion_by_meaning"] = self.confusion(by_meaning=True)
        return data


def precision_recall_f1(counts: dict[str, int]) -> tuple[float | None, float | None, float | None]:
    """Precision, recall and F1 of the "used" verdict, from confusion counts.

    ``None`` where a denominator is zero, rather than a 0 or 1 that would read
    as a result.
    """
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None or precision + recall == 0:
        return precision, recall, None
    return precision, recall, 2 * precision * recall / (precision + recall)


def verify(
    trace: Trace,
    ask: Ask,
    *,
    margin: float = MARGIN,
    baselines: int = BASELINES,
    compare: Compare | None = None,
) -> Verification:
    """Run leave-one-out over a trace's retrieved items with ``ask(question, context)``.

    ``compare``, when given, measures every move a second time, by meaning.
    """
    if baselines < 2:
        raise ValueError("at least two baseline answers are needed to measure noise")
    items = list(trace.items)
    question = trace.query
    context = context_of(items)
    answers = [ask(question, context) for _ in range(baselines)]
    baseline = answers[0]
    noise = noise_floor(answers, similarity)
    meaning_noise = noise_floor(answers, compare) if compare else None

    result = Verification(
        query=question, baseline=baseline, noise=round(noise, 3),
        meaning_noise=None if meaning_noise is None else round(meaning_noise, 3),
    )
    for index, item in enumerate(items):
        rest = items[:index] + items[index + 1:]
        without = ask(question, context_of(rest))
        moved = 1.0 - similarity(baseline, without)
        meaning_moved = None if compare is None else 1.0 - compare(baseline, without)
        overlap = overlap_score(item.content, baseline) if baseline else None
        result.items.append(ItemVerdict(
            id=item.id,
            label=item.label,
            overlap=None if overlap is None else round(overlap, 3),
            overlap_says_used=is_used(overlap),
            answer_moved=round(moved, 3),
            needed=moved > noise + margin,
            meaning_moved=None if meaning_moved is None else round(meaning_moved, 3),
            needed_by_meaning=None if meaning_moved is None else meaning_moved > meaning_noise + margin,
        ))
    return result


def openai_ask(model: str, *, api_key: str, base_url: str | None = None, max_tokens: int = 300) -> Ask:
    """An ``ask`` backed by any OpenAI-compatible endpoint, at temperature 0."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    def ask(question: str, context: str) -> str:
        response = client.chat.completions.create(
            model=model, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
        )
        return (response.choices[0].message.content or "").strip()

    return ask


def _show(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def render(result: Verification) -> str:
    meaning = result.meaning_noise is not None
    lines = [
        f"Question: {result.query}",
        f"Noise floor, words (identical runs differ by): {result.noise:.2f}",
    ]
    if meaning:
        lines.append(f"Noise floor, meaning (identical runs differ by): {result.meaning_noise:.2f}")
    header = f"{'item':40}  overlap  overlap-verdict  answer-moved  needed"
    if meaning:
        header += "  meaning-moved  needed-by-meaning"
    lines += ["", header]
    for item in result.items:
        verdict = "-" if item.overlap_says_used is None else ("used" if item.overlap_says_used else "unused")
        name = (item.label or item.id)[:40]
        line = (f"{name:40}  {item.overlap if item.overlap is not None else '-':>7}  {verdict:>15}  "
                f"{item.answer_moved:>12.2f}  {'yes' if item.needed else 'no':>6}")
        if meaning:
            line += f"  {item.meaning_moved:>13.2f}  {'yes' if item.needed_by_meaning else 'no':>17}"
        lines.append(line)
    if result.agreement is not None:
        lines += ["", f"Word overlap agreed with leave-one-out on {result.agreement:.0%} of items."]
    for title, by_meaning in (("words", False), ("meaning", True)):
        if by_meaning and not meaning:
            continue
        counts = result.confusion(by_meaning=by_meaning)
        precision, recall, f1 = precision_recall_f1(counts)
        lines.append(f"Against labels by {title}: tp {counts['tp']} fp {counts['fp']} fn {counts['fn']} "
                     f"tn {counts['tn']}; precision {_show(precision)} recall {_show(recall)} F1 {_show(f1)}")
    return "\n".join(lines)
