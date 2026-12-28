"""Intent-routed hybrid retrieval with a stable response contract."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from threading import Lock, RLock

from ..common.config import (
    EMBED_WORKERS,
    GRAPH_NEIGHBOR_K,
    GRAPH_WEIGHT_CONCEPTUAL,
    GRAPH_WEIGHT_RELATIONAL,
    INTENT_RELATIONAL,
    MAX_HOPS,
    MAX_QUERY_CHARS,
    MIN_VECTOR_K,
    QUERY_EXTRACT_CACHE,
    QUERY_THRESHOLD,
    RECENCY_ENABLED,
    RECENCY_FLOOR,
    RELATION_AUTHORED,
    RELATION_REPORTED,
    RELATION_RESOLVES,
    RELATION_REVIEWED,
    RELATION_TOUCHES,
    SEED_MIN_SIM,
    SEED_TOP_N,
    TOP_K_VECTOR,
    VECTOR_WEIGHT_CONCEPTUAL,
    VECTOR_WEIGHT_RELATIONAL,
)
from .graph_arm import traverse
from .intent import classify
from .lexical import LexicalCache
from .recency import age_and_decay
from .seeds import numbered_nodes
from .response import RetrievalResult, RankedEntity, build_context, display_name, documents_payload, relation_lines

logger = logging.getLogger(__name__)

#: The words of a query that may name a node: runs of letters, digits and the
#: punctuation usernames and package names carry.
_QUERY_WORD = re.compile(r"[\w][\w.-]*[\w]")

#: Shortest word looked up as a name. Shorter ones are articles and
#: prepositions, and an exact match on one is a coincidence.
NAMED_WORD_MIN_CHARS = 3

_EMBED_EXECUTOR: ThreadPoolExecutor | None = None
_EMBED_EXECUTOR_LOCK = Lock()
_QUERY_EXTRACT_STATE_LOCK = Lock()


def _extract_cache_state(extractor) -> tuple[OrderedDict[str, list], RLock]:
    """Return the LRU state owned by this shared extractor instance."""
    with _QUERY_EXTRACT_STATE_LOCK:
        cache = getattr(extractor, "_graphrag_query_extract_cache", None)
        lock = getattr(extractor, "_graphrag_query_extract_lock", None)
        if cache is None or lock is None:
            cache = OrderedDict()
            lock = RLock()
            setattr(extractor, "_graphrag_query_extract_cache", cache)
            setattr(extractor, "_graphrag_query_extract_lock", lock)
        return cache, lock


def _paths_to(ranked: Mapping[str, float], hops: list[dict]) -> dict[frozenset, float]:
    """The hop pairs on the walk's path from a seed to each ranked entity.

    ``ranked`` maps each ranked id to its final score. Each pair is given the
    best score among the ranked entities its path leads to, so a step toward
    the top result outranks a step toward the fifth. The first hop that
    reached a node is the one followed back, up to ``MAX_HOPS`` steps. Pairs
    are unordered: the walk ignores direction.
    """
    came_from: dict[str, str] = {}
    for hop in hops:
        came_from.setdefault(hop.get("to_id"), hop.get("from_id"))
    pairs: dict[frozenset, float] = {}
    for node, score in ranked.items():
        for _ in range(MAX_HOPS):
            parent = came_from.get(node)
            if parent is None or parent == node:
                break
            pair = frozenset((parent, node))
            pairs[pair] = max(score, pairs.get(pair, score))
            node = parent
    return pairs


def _fact_order(edges: list[dict], ranked: Mapping[str, float], path: Mapping[frozenset, float]) -> list[dict]:
    """Facts worth reading first: strong edges that lead to high-scoring results.

    An edge between two ranked entities is worth its weight times the better
    of their two scores; an edge on a walk path, its weight times the score of
    the best result that path leads to. Ties keep the store's order.
    """
    def worth(edge: dict) -> float:
        source, target = edge["source"], edge["target"]
        reach = path.get(frozenset((source, target)), 0.0)
        if source in ranked and target in ranked:
            reach = max(reach, ranked[source], ranked[target])
        return (edge.get("confidence") or 0.0) * reach

    return sorted(edges, key=worth, reverse=True)


#: Question words that ask for one kind of link, and the relation that answers them.
_ASKED_LINKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\breview(?:ed|er|ers|s|ing)?\b|\bapprov", re.I), RELATION_REVIEWED),
    (re.compile(r"\b(?:authored|author|wrote|written|opened|made|prepared|released|who (?:did|added|changed))\b", re.I),
     RELATION_AUTHORED),
    (re.compile(r"\b(?:fix(?:ed|es)?|resolv(?:e|ed|es)|clos(?:e|ed|es)|asked for|issue)\b", re.I), RELATION_RESOLVES),
    (re.compile(r"\breport(?:ed|er|s)?\b|\bfiled\b", re.I), RELATION_REPORTED),
    (re.compile(r"\b(?:touch(?:ed|es)?|files?|code)\b", re.I), RELATION_TOUCHES),
)
#: How many top results the asked-for links are fetched for.
ASKED_LINK_RESULTS = 3


def asked_links(question: str) -> list[str]:
    """The relations a question asks about, from its wording. Empty when it names none."""
    return [relation for pattern, relation in _ASKED_LINKS if pattern.search(question or "")]


#: Reciprocal rank fusion constant: rank r adds 1 / (RRF_K + r + 1).
RRF_K = 60


def reciprocal_rank(rankings: list[list[str]]) -> list[str]:
    """Merge rankings by reciprocal rank fusion, best first, ties by id."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, node_id in enumerate(ranking):
            scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (RRF_K + rank + 1)
    return sorted(scores, key=lambda node_id: (-scores[node_id], node_id))


def _executor() -> ThreadPoolExecutor:
    global _EMBED_EXECUTOR
    with _EMBED_EXECUTOR_LOCK:
        if _EMBED_EXECUTOR is None:
            _EMBED_EXECUTOR = ThreadPoolExecutor(
                max_workers=EMBED_WORKERS,
                thread_name_prefix="embed",
            )
        return _EMBED_EXECUTOR


def shutdown_embed_executor(wait: bool = True) -> None:
    global _EMBED_EXECUTOR
    with _EMBED_EXECUTOR_LOCK:
        executor, _EMBED_EXECUTOR = _EMBED_EXECUTOR, None
    if executor is not None:
        executor.shutdown(wait=wait)


#: How many walked nodes compete in the fused ranking. Every node within reach
#: of a handful of seeds, in practice; a bound rather than a choice.
WALK_KEEP = 500


def _best_first(scores: Mapping[str, float]) -> list[str]:
    return sorted(scores, key=lambda node_id: (-scores[node_id], node_id))


class _Known:
    """What one query has learned about the nodes it met.

    Every list a query consults carries some of a node's label, type and time.
    They are kept here the first time they are seen, and a node met by id alone
    is looked up once, so scoring never asks the store twice.
    """

    def __init__(self, store):
        self._store = store
        self._rows: dict[str, Mapping] = {}

    def note(self, row: Mapping) -> bool:
        """Remember a row. False for one that names no node."""
        if row.get("id") is None:
            return False
        self._rows.setdefault(row["id"], row)
        return True

    def _row(self, node_id: str) -> Mapping:
        if node_id not in self._rows:
            try:
                self._rows[node_id] = self._store.get_entity(node_id) or {}
            except Exception:
                self._rows[node_id] = {}
        return self._rows[node_id]

    def kind(self, node_id: str) -> str | None:
        return self._row(node_id).get("type")

    def scored(self, node_id: str, vector: float, graph: float, weights: tuple[float, float], now) -> RankedEntity:
        """The node with its two scores fused, then faded by its age."""
        row = self._row(node_id)
        age, fade = age_and_decay(row.get("timestamp", row.get("ts")), row.get("type"), now)
        return RankedEntity(
            id=node_id, label=row.get("label"), type=row.get("type"),
            score_total=(weights[0] * vector + weights[1] * graph) * fade,
            score_vector=vector, score_graph=graph,
            recency=round(fade, 4), age_days=None if age is None else round(age, 1),
        )


class RetrievalRouter:
    """Vector recall plus a bounded graph stream, fused by query intent."""

    def __init__(self, store, embedder, *, extractor=None, judge=None, now=None):
        self.store = store
        self.embedder = embedder
        self.extractor = extractor
        self.judge = judge
        self.now = now
        self._lexical = LexicalCache()
        if extractor is None:
            self._extract_cache = None
            self._extract_lock = None
        else:
            self._extract_cache, self._extract_lock = _extract_cache_state(extractor)

    def _entities(self, query: str) -> list:
        if self.extractor is None:
            return []
        if not QUERY_EXTRACT_CACHE:
            try:
                return list(self.extractor.extract(query))
            except Exception as exc:
                logger.debug("query entity extraction failed: %s", exc)
                return []
        with self._extract_lock:
            if query in self._extract_cache:
                self._extract_cache.move_to_end(query)
                return self._extract_cache[query]
        try:
            entities = list(self.extractor.extract(query))
        except Exception as exc:
            logger.debug("query entity extraction failed: %s", exc)
            return []
        with self._extract_lock:
            self._extract_cache[query] = entities
            self._extract_cache.move_to_end(query)
            while len(self._extract_cache) > QUERY_EXTRACT_CACHE:
                self._extract_cache.popitem(last=False)
        return entities

    def _embed(self, text: str) -> list[float]:
        return _executor().submit(self.embedder.vector, text).result()

    def embed_query(self, text: str) -> list[float]:
        """A query's vector, through the same bounded pool retrieval uses."""
        return self._embed(text)

    def _closest(self, text: str, k: int) -> list[dict]:
        """Rows nearest to ``text``. A store with no index yet has none."""
        vector = self._embed(text)
        try:
            return list(self.store.vector_search(vector, k=k))
        except Exception as exc:
            logger.debug("vector search returned no rows: %s", exc)
            return []

    def _named_nodes(self, query: str) -> list[dict]:
        """Nodes whose label is a word of the query, exactly (ignoring case).

        A username is a name the extractor does not recognise, and the text
        model cannot tell one from another: embedded, "kevinjosethomas" sits
        near "robertkeus" because their letters look alike. Looking each word
        up as a label finds the one the query actually names.
        """
        rows: list[dict] = []
        for word in dict.fromkeys(_QUERY_WORD.findall(query)):
            if len(word) >= NAMED_WORD_MIN_CHARS and not word.isdigit():
                rows.extend(self.store.find_by_label(word))
        return rows

    def _linked(self, query: str, named: list[dict]) -> list[dict]:
        """Rows for the nodes the query names, by label, by number or by likeness.

        ``named`` are the exact word matches. Each extracted entity adds the
        nodes carrying its number, else its label, else the single closest one
        when that is close enough to be the same thing.
        """
        rows = list(named)
        for entity in self._entities(query):
            rows += (
                numbered_nodes(self.store, entity)
                or self.store.find_by_label(entity.text)
                or [row for row in self._closest(entity.text, 1) if row["similarity"] >= QUERY_THRESHOLD]
            )
        return rows

    def route(self, query: str, top_k: int | None = None) -> RetrievalResult:
        query = (query or "")[:MAX_QUERY_CHARS]
        named = self._named_nodes(query)
        decision = classify(query, self.judge, named=bool(named))
        relational = decision.intent == INTENT_RELATIONAL
        alpha = VECTOR_WEIGHT_RELATIONAL if relational else VECTOR_WEIGHT_CONCEPTUAL
        beta = GRAPH_WEIGHT_RELATIONAL if relational else GRAPH_WEIGHT_CONCEPTUAL
        intent_type = "relational" if relational else "semantic"
        total_k = top_k if top_k is not None else TOP_K_VECTOR
        known = _Known(self.store)

        pool = {row["id"]: float(row["similarity"]) for row in self._closest(query, TOP_K_VECTOR) if known.note(row)}
        linked_seeds = list(dict.fromkeys(row["id"] for row in self._linked(query, named) if known.note(row)))
        # Deterministic links first, then the closest vectors. A linked seed
        # can be a weak match (a folder sharing a word with the query), so the
        # vector seeds stay. The exception is a vector seed of the same type
        # as a linked one: a query naming one person must not start from a
        # lookalike username and bring that person's work into the answer.
        linked_types = {known.kind(node_id) for node_id in linked_seeds}
        # The fuzzy seeds merge two rankings: the vector hits above the floor,
        # and BM25 over entity text, which finds the entity whose text holds
        # the query's rare words when its embedding sits elsewhere. Merged by
        # reciprocal rank, so neither list's score scale matters. Measured on
        # the 44-question set, Recall@5 0.686 to 0.750; held-out 0.708 to 0.726.
        vector_rank = [node_id for node_id in _best_first(pool) if pool[node_id] >= SEED_MIN_SIM]
        lexical_rank = self._lexical.rank(self.store, query)
        fuzzy_seeds = [
            node_id for node_id in reciprocal_rank([vector_rank, lexical_rank])
            if known.kind(node_id) not in linked_types
        ][:SEED_TOP_N]
        seeds = list(dict.fromkeys(linked_seeds + fuzzy_seeds)) or list(pool)[:SEED_TOP_N]

        walk = traverse(self.store, seeds, k=GRAPH_NEIGHBOR_K, keep=WALK_KEEP, notice=known.note)
        reached = dict.fromkeys(seeds, 1.0) | {hit.id: hit.score for hit in walk.hits}

        # A weak text match is worth something only when the walk found little.
        # So the vector list is held to the room the walk left. Counting every
        # match instead lowered held-out MRR from 0.875 to 0.812.
        close = dict(islice(pool.items(), max(MIN_VECTOR_K, total_k - len(walk.hits))))
        results = [
            known.scored(node_id, close.get(node_id, 0.0), reached.get(node_id, 0.0), (alpha, beta), self.now)
            for node_id in close.keys() | reached.keys()
        ]
        # Ties broken by id. Without it, equal scores kept the order of a set
        # of strings, which Python's per-process hash seed decides: the same
        # question ranked differently from one process to the next, and
        # held-out Recall@5 moved between 0.696 and 0.717 on that alone.
        results.sort(key=lambda row: (-row.score_total, row.id))
        # The walk's starting points lead, then what they connect to. A
        # neighbour scores up to 0.95 of its seed but carries none of the
        # seed's vector match, so by score alone a PR's reviewer, its repo and
        # its changelog file outrank the PR the question was about. Kept in
        # front, the subject arrives with its relations instead of being
        # replaced by them.
        seed_set = set(seeds)
        results = [row for row in results if row.id in seed_set] + [
            row for row in results if row.id not in seed_set
        ]
        # A PR or issue named by number is the answer, not a lead: it goes
        # first whatever the intent weights would have made of its score.
        numbered = list(dict.fromkeys(
            node["id"] for entity in self._entities(query)
            for node in numbered_nodes(self.store, entity)
        ))
        if numbered:
            first = [row for node_id in numbered for row in results if row.id == node_id]
            results = first + [row for row in results if row.id not in set(numbered)]
        results = results[:total_k]
        documents = self.store.documents_for_entities([row.id for row in results])
        for row in results:
            row.documents = documents_payload(documents.get(row.id, []))

        aged = [row for row in results if row.age_days is not None]
        return RetrievalResult(query, results, {
            "intent": dict(alpha=alpha, beta=beta, type=intent_type),
            "execution_path": dict(
                linked_seeds=linked_seeds,
                vector_seeds=seeds,
                graph_hops=[
                    dict(from_id=hop.source, to_id=hop.target, confidence=hop.confidence, relation=hop.relation)
                    for hop in walk.hops
                ],
            ),
            "recency": dict(
                enabled=RECENCY_ENABLED,
                floor=RECENCY_FLOOR,
                applied=[dict(id=row.id, age_days=row.age_days, factor=row.recency) for row in aged],
            ),
            "metrics": dict(
                graph_hits=len(walk.hits), vector_k=len(close), total_nodes_evaluated=len(close) + len(reached),
            ),
        })

    async def aroute(self, query: str, top_k: int | None = None) -> RetrievalResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(self.route, query, top_k))

    def build_context(
        self, results: list[RankedEntity], hops: list[dict] | None = None, question: str | None = None,
    ) -> str:
        """The answer context, with the relations that connect the ranked entities.

        Two kinds of edge are written: those between two ranked entities, and
        the walk's own path to each ranked entity (``hops``, from the trace
        log). A file is often ranked because a PR that did not make the cut
        touches it, and without the path the answer sees the file and the
        person and nothing joining them. Edges are read back from the store so
        each keeps its stored direction. A store that cannot list edges gives a
        context without relations rather than no context.

        With ``question``, the links it asks about (``asked_links``) are added
        for the top ``ASKED_LINK_RESULTS`` results even when the other end was
        neither ranked nor walked: "who reviewed the fix" needs the REVIEWED
        edges of the fix, and the reviewer is rarely a ranked result.
        """
        ranked = {node.id: node.score_total for node in results}
        path = _paths_to(ranked, hops or [])
        try:
            wanted = list(dict.fromkeys([*ranked, *(node for pair in path for node in pair)]))
            edges = [
                edge for edge in self.store.edges_among(wanted)
                if (edge["source"] in ranked and edge["target"] in ranked)
                or frozenset((edge["source"], edge["target"])) in path
            ]
            kinds = asked_links(question or "")
            if kinds:
                top = [node.id for node in results[:ASKED_LINK_RESULTS]]
                seen = {(edge["source"], edge["target"]) for edge in edges}
                path = dict(path)
                for edge in self.store.edges_of(top, kinds):
                    pair = (edge["source"], edge["target"])
                    if pair not in seen:
                        seen.add(pair)
                        edges.append(edge)
                        end = edge["source"] if edge["source"] in ranked else edge["target"]
                        key = frozenset(pair)
                        path[key] = max(path.get(key, 0.0), ranked[end])
                wanted = list(dict.fromkeys([*wanted, *(n for e in edges for n in (e["source"], e["target"]))]))
            edges = _fact_order(edges, ranked, path)
            names = {node.id: node.label or node.id for node in results}
            for node_id in wanted:
                if node_id not in names:
                    entity = self.store.get_entity(node_id) or {}
                    names[node_id] = entity.get("label") or node_id
        except Exception as exc:  # noqa: BLE001 - relations are an addition, not a requirement
            logger.debug("no relations for the context: %s", exc)
            return build_context(results)
        names = {node_id: display_name(node_id, label) for node_id, label in names.items()}
        return build_context(results, relation_lines(names, edges))

    def warm(self) -> None:
        self._embed("warmup query")
        self._entities("warmup query")
        # The first search, walk and document read each pay a one-off cost of
        # their own: measured, the first trace after a start took 1.7s and the
        # next 70ms. Run each once here, without the judge, which is a network
        # call and warms nothing in this process.
        seeds = [row["id"] for row in self._closest("warmup query", SEED_TOP_N)]
        traverse(self.store, seeds, k=GRAPH_NEIGHBOR_K)
        self.store.documents_for_entities(seeds)
        self._lexical.rank(self.store, "warmup query")
