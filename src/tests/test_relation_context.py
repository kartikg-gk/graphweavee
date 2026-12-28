"""Relations between ranked entities reach the answer context."""

from __future__ import annotations

from src.retrieval.response import MAX_RELATIONS, RankedEntity, build_context, relation_lines
from src.retrieval.router import RetrievalRouter, _fact_order, _paths_to
from src.tests.test_router_24 import Embedder, Extractor, Store


def _node(node_id, label, kind):
    return RankedEntity(id=node_id, label=label, type=kind, score_total=1.0, score_vector=0.0, score_graph=1.0)


ALICE = _node("person:alice", "alice", "Person")
PR = _node("pr:7", "PR #7", "PR")
ISSUE = _node("ticket:12", "Issue #12", "Ticket")


NAMES = {"person:alice": "alice", "pr:7": "PR #7", "ticket:12": "Issue #12"}


def test_edges_read_subject_relation_object_by_label():
    edges = [
        {"source": "person:alice", "relation": "AUTHORED", "target": "pr:7"},
        {"source": "pr:7", "relation": "RESOLVES", "target": "ticket:12"},
    ]
    assert relation_lines(NAMES, edges) == [
        "- alice AUTHORED PR #7",
        "- PR #7 RESOLVES Issue #12",
    ]


def test_an_edge_to_an_entity_outside_the_ranking_is_left_out():
    edges = [{"source": "person:alice", "relation": "AUTHORED", "target": "pr:99"}]
    assert relation_lines(NAMES, edges) == []


def test_repeats_collapse_and_the_count_is_capped():
    edges = [{"source": "person:alice", "relation": "AUTHORED", "target": "pr:7"}] * 3
    assert relation_lines(NAMES, edges) == ["- alice AUTHORED PR #7"]
    names = {f"n{i}": f"n{i}" for i in range(MAX_RELATIONS + 5)}
    many = [{"source": "n0", "relation": "TOUCHES", "target": f"n{i}"} for i in range(1, MAX_RELATIONS + 5)]
    assert len(relation_lines(names, many)) == MAX_RELATIONS


def test_part_of_the_repository_is_left_out():
    edges = [{"source": "pr:7", "relation": "PART_OF", "target": "repo:x"}]
    assert relation_lines({**NAMES, "repo:x": "x/y"}, edges) == []


def test_the_walk_path_to_a_ranked_entity_is_followed_back_to_its_seed():
    hops = [
        {"from_id": "person:alice", "to_id": "pr:7"},
        {"from_id": "pr:7", "to_id": "file:a.py"},
        {"from_id": "person:alice", "to_id": "pr:9"},
    ]
    assert _paths_to({"file:a.py": 0.5}, hops) == {
        frozenset(("pr:7", "file:a.py")): 0.5,
        frozenset(("person:alice", "pr:7")): 0.5,
    }


def test_a_shared_path_step_takes_the_best_score_it_leads_to():
    hops = [
        {"from_id": "person:alice", "to_id": "pr:7"},
        {"from_id": "pr:7", "to_id": "file:a.py"},
        {"from_id": "pr:7", "to_id": "file:b.py"},
    ]
    path = _paths_to({"file:a.py": 0.2, "file:b.py": 0.9}, hops)

    assert path[frozenset(("person:alice", "pr:7"))] == 0.9
    assert path[frozenset(("pr:7", "file:a.py"))] == 0.2


def test_facts_leading_to_the_top_result_come_first():
    ranked = {"pr:1": 0.9, "pr:2": 0.1}
    path = {frozenset(("person:a", "pr:1")): 0.9, frozenset(("person:b", "pr:2")): 0.1}
    edges = [
        {"source": "person:b", "relation": "AUTHORED", "target": "pr:2", "confidence": 0.95},
        {"source": "person:a", "relation": "REVIEWED", "target": "pr:1", "confidence": 0.85},
        {"source": "pr:1", "relation": "RESOLVES", "target": "pr:2", "confidence": 0.92},
    ]

    order = [(e["source"], e["target"]) for e in _fact_order(edges, ranked, path)]

    assert order == [("pr:1", "pr:2"), ("person:a", "pr:1"), ("person:b", "pr:2")]


def test_context_puts_relations_between_entities_and_source_text():
    context = build_context([ALICE, PR], ["- alice AUTHORED PR #7"])
    assert context == "GRAPH FACTS:\n- alice (Person)\n- PR #7 (PR)\n\nRELATIONS:\n- alice AUTHORED PR #7"


def test_context_without_relations_is_unchanged():
    assert build_context([ALICE]) == "GRAPH FACTS:\n- alice (Person)"


def test_router_context_survives_a_store_without_edges():
    router = RetrievalRouter(Store(), Embedder(), extractor=Extractor())
    response = router.route("anything at all", 5)
    assert "RELATIONS" not in router.build_context(response.results)


class _PathStore(Store):
    """A store whose only edges are alice -> PR #7 -> a.py."""

    def edges_among(self, ids):
        edges = [
            {"source": "person:alice", "relation": "AUTHORED", "target": "pr:7", "confidence": 0.95},
            {"source": "pr:7", "relation": "TOUCHES", "target": "file:a.py", "confidence": 0.8},
        ]
        return [e for e in edges if e["source"] in ids and e["target"] in ids]

    def get_entity(self, node_id):
        return {"label": {"pr:7": "PR #7"}.get(node_id, node_id)}


def test_router_writes_the_path_through_an_entity_that_was_not_ranked():
    router = RetrievalRouter(_PathStore(), Embedder(), extractor=Extractor())
    ranked = [_node("person:alice", "alice", "Person"), _node("file:a.py", "a.py", "File")]
    hops = [{"from_id": "person:alice", "to_id": "pr:7"}, {"from_id": "pr:7", "to_id": "file:a.py"}]
    context = router.build_context(ranked, hops)
    assert "RELATIONS:\n- alice AUTHORED PR #7\n- PR #7 TOUCHES a.py" in context


def test_questions_name_the_links_they_ask_for():
    from src.retrieval.router import asked_links

    assert asked_links("Who reviewed the fix for CVE-2024-47081?") == ["REVIEWED", "RESOLVES"]
    assert asked_links("Who prepared the click 8.5.0 release?") == ["AUTHORED"]
    assert asked_links("Which pull requests touched the cookie jar code?") == ["TOUCHES"]
    assert asked_links("How does the timeout parameter work?") == []


def test_numbered_entities_are_named_with_their_number_once():
    from src.retrieval.response import display_name

    assert display_name("pr:12", "Fix the pager") == "PR #12 Fix the pager"
    assert display_name("ticket:5", "Crash on start") == "Issue #5 Crash on start"
    assert display_name("pr:7", "PR #7") == "PR #7"
    assert display_name("person:alice", "alice") == "alice"
    assert display_name("file:a.py", None) == "file:a.py"
    assert display_name("commit:" + "ab12cd3" + "0" * 33, "Fix typo") == "commit ab12cd3 Fix typo"
    assert display_name("commit:" + "ab12cd3" + "0" * 33, None) == "commit ab12cd3"


class LinkStore:
    """Edges between ranked results, plus a reviewer who was not ranked."""

    def edges_among(self, ids):
        return []

    def edges_of(self, ids, relations):
        assert "REVIEWED" in relations
        return [{"source": "person:dave", "relation": "REVIEWED", "target": "pr:7", "confidence": 0.85}]

    def get_entity(self, node_id):
        return {"label": node_id.split(":", 1)[1]}


def test_the_links_a_question_asks_for_are_added_for_the_top_results():
    router = RetrievalRouter.__new__(RetrievalRouter)
    router.store = LinkStore()
    ranked = [RankedEntity(id="pr:7", label="Fix the pager", type="PR",
                         score_total=0.9, score_vector=0.9, score_graph=0.0)]

    with_question = router.build_context(ranked, [], "Who reviewed the pager fix?")
    without = router.build_context(ranked, [])

    assert "- dave REVIEWED PR #7 Fix the pager" in with_question
    assert "REVIEWED" not in without
