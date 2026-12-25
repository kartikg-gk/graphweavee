"""BM25 seed list and the router's tie order."""

from __future__ import annotations

from src.retrieval.lexical import LexicalCache, LexicalIndex, lexical_tokens
from src.retrieval.router import RetrievalRouter, reciprocal_rank
from src.tests.test_router_24 import Embedder, Extractor, Store


def test_tokens_keep_dotted_and_short_names_and_drop_stopwords():
    assert lexical_tokens("What does os.path do for the CLI?") == ["os.path", "do", "cli"]
    assert lexical_tokens("payment_service #412") == ["payment_service", "#412"]


def test_rare_words_outrank_common_ones():
    index = LexicalIndex({
        "a": "retry timeout retry session",
        "b": "session session session request",
        "c": "unrelated words entirely",
    })
    assert index.rank("retry session")[:2] == ["a", "b"]
    assert index.rank("nothing matches here") == []


def test_ties_break_by_id():
    index = LexicalIndex({"b": "alpha", "a": "alpha"})
    assert index.rank("alpha") == ["a", "b"]


def test_reciprocal_rank_rewards_agreement():
    merged = reciprocal_rank([["x", "y", "z"], ["y", "x", "w"]])
    assert merged[:2] == ["x", "y"]
    assert set(merged) == {"x", "y", "z", "w"}


def test_a_store_that_cannot_list_entities_gets_no_lexical_list():
    assert LexicalCache().rank(object(), "anything") == []


class _CountedStore:
    def __init__(self, texts):
        self.texts = texts
        self.builds = 0

    def count_nodes(self):
        return len(self.texts)

    def count_documents(self):
        return 0

    def query(self, cypher, params=None):
        self.builds += 1
        return [(node_id, text, "File") for node_id, text in self.texts.items()]

    def documents_for_entities(self, ids):
        return {node_id: [] for node_id in ids}


def test_index_is_built_once_and_rebuilt_when_the_store_grows():
    store = _CountedStore({"a": "retry logic"})
    cache = LexicalCache()
    assert cache.rank(store, "retry") == ["a"]
    cache.rank(store, "logic")
    assert store.builds == 1
    store.texts["b"] = "retry again"
    assert set(cache.rank(store, "retry")) == {"a", "b"}
    assert store.builds == 2


def test_router_still_routes_on_a_store_without_entity_listing():
    router = RetrievalRouter(Store(), Embedder(), extractor=Extractor())
    response = router.route("anything at all", 5)
    ids = [node.id for node in response.results]
    assert ids == [node.id for node in router.route("anything at all", 5).results]
