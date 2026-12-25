"""Okapi BM25 over every entity's text, used as a second list when choosing seeds.

The vector arm finds what a query means. It is weak at what a query literally
says: a function name, a flag, a word that appears in three issue bodies and
nowhere else. BM25 scores exactly that, with no model, so the walk can start
from an entity whose text contains the query's rare words even when its
embedding sits elsewhere.

What an entity's text is
------------------------

Its label, its type, and the first ``DOCS_PER_ENTITY`` documents that mention
it. Only that much, so a hub mentioned by hundreds of documents does not turn
into one enormous document that matches everything.

The tokenizer
-------------

Its own, not the overlap tokenizer in ``tracing._text``. The two answer
different questions: overlap compares an answer with an item and must never
change silently, while this one ranks entities for a query and keeps two-letter
tokens and dotted names (``os.path``) that the overlap tokenizer drops. This
is the tokenizer the change was measured with.

The index is built once per store and rebuilt when the number of entities or
documents changes.
"""

from __future__ import annotations

import logging
import math
import re
from threading import Lock

from ..tracing._text import STOP

logger = logging.getLogger(__name__)

#: Term-frequency saturation and length normalisation, the usual Okapi values.
K1 = 1.2
B = 0.75
#: Documents per entity folded into its text.
DOCS_PER_ENTITY = 3
#: Entities returned per query.
TOP_K = 50

_WORD = re.compile(r"[a-z0-9#][a-z0-9_#.-]*", re.IGNORECASE)

def lexical_tokens(text: str) -> list[str]:
    """Lowercased word tokens in order, two characters or longer, minus stopwords."""
    out = []
    for match in _WORD.findall(text or ""):
        token = match.lower().strip(".-")
        if len(token) > 1 and token not in STOP:
            out.append(token)
    return out


class LexicalIndex:
    """BM25 statistics over a fixed set of entity texts."""

    def __init__(self, texts: dict[str, str]):
        self.docs = {node_id: lexical_tokens(text) for node_id, text in texts.items()}
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs.values()) / self.n) if self.n else 1.0
        self.df: dict[str, int] = {}
        for doc in self.docs.values():
            for token in set(doc):
                self.df[token] = self.df.get(token, 0) + 1

    def rank(self, query: str, k: int = TOP_K) -> list[str]:
        """Entity ids by BM25 score for ``query``, best first, ties by id."""
        terms = set(lexical_tokens(query))
        if not terms or not self.n:
            return []
        idf = {t: math.log(1 + (self.n - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5)) for t in terms}
        scores: dict[str, float] = {}
        for node_id, doc in self.docs.items():
            if not doc:
                continue
            norm = K1 * (1 - B + B * len(doc) / self.avgdl)
            score = 0.0
            for term in terms:
                f = doc.count(term)
                if f:
                    score += idf[term] * f * (K1 + 1) / (f + norm)
            if score > 0:
                scores[node_id] = score
        return [node_id for node_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]]


def entity_texts(store) -> dict[str, str]:
    """Label, type and the first few mentioning documents of every entity in ``store``."""
    from ..common.config import NODE_TABLE

    rows = store.query(f"MATCH (e:{NODE_TABLE}) RETURN e.id, e.label, e.type")
    documents = store.documents_for_entities([row[0] for row in rows])
    texts = {}
    for node_id, label, kind in rows:
        bodies = [doc.get("content") or "" for doc in documents.get(node_id, [])][:DOCS_PER_ENTITY]
        texts[node_id] = " ".join([label or "", kind or "", *bodies])
    return texts


class LexicalCache:
    """One index per store, rebuilt when the store's size changes.

    A store that cannot list its entities (a test double, or a store without
    the methods) gets no index, and seed selection runs on vectors alone.
    """

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._index: LexicalIndex | None = None

    def rank(self, store, query: str) -> list[str]:
        try:
            key = (id(store), store.count_nodes(), store.count_documents())
        except Exception:
            return []
        with self._lock:
            if key != self._key:
                try:
                    self._index = LexicalIndex(entity_texts(store))
                except Exception as exc:
                    logger.debug("lexical index not built: %s", exc)
                    self._index = None
                self._key = key
            index = self._index
        return index.rank(query) if index is not None else []
