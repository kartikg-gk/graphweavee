"""Numbered references land on the pull request or issue that holds the number."""

from types import SimpleNamespace

from src.common.config import ENTITY_PR, ENTITY_TICKET
from src.knowledge.persist import shared_number_target
from src.retrieval.seeds import numbered_nodes


def test_a_bare_reference_to_an_ingested_pull_request_points_at_it():
    assert shared_number_target("ticket:3858", {"pr:3858"}) == "pr:3858"


def test_a_reference_keeps_its_own_kind_when_that_node_exists():
    assert shared_number_target("ticket:3822", {"ticket:3822", "pr:3822"}) == "ticket:3822"


def test_a_reference_to_nothing_ingested_is_left_alone():
    assert shared_number_target("ticket:9", {"pr:3858"}) == "ticket:9"
    assert shared_number_target("service:auth", {"pr:3858"}) == "service:auth"


class Store:
    def __init__(self, ids):
        self.ids = set(ids)

    def get_entity(self, entity_id):
        return {"id": entity_id} if entity_id in self.ids else None


def test_a_question_naming_a_pull_request_finds_it_by_number():
    store = Store({"pr:3858", "ticket:3858"})
    found = numbered_nodes(store, SimpleNamespace(type=ENTITY_PR, text="PR #3858"))
    assert found == [{"id": "pr:3858"}]


def test_an_issue_reference_falls_back_to_the_pull_request_with_that_number():
    store = Store({"pr:3858"})
    found = numbered_nodes(store, SimpleNamespace(type=ENTITY_TICKET, text="issue #3858"))
    assert found == [{"id": "pr:3858"}]


def test_other_entities_are_not_looked_up_by_number():
    assert numbered_nodes(Store({"pr:1"}), SimpleNamespace(type="Service", text="svc 1")) == []


def test_an_exactly_named_entity_is_pinned_first_and_not_duplicated():
    from src.retrieval.fuse import FusedHit, FusedResult, pin_exact

    fused = FusedResult(intent="semantic", alpha=0.5, beta=0.5, vector_k=3, graph_hits=1)
    fused.hits = [
        FusedHit(id="person:a", score=0.9, vector_score=0.0, graph_score=0.9, decay=1.0),
        FusedHit(id="pr:3858", score=0.2, vector_score=0.4, graph_score=0.0, decay=1.0),
        FusedHit(id="file:x", score=0.1, vector_score=0.2, graph_score=0.0, decay=1.0),
    ]
    pinned = pin_exact(fused, ["pr:3858"])
    assert [hit.id for hit in pinned.hits] == ["pr:3858", "person:a", "file:x"]
    assert pinned.hits[0].vector_score == 0.4
    assert pinned.hits[0].score > pinned.hits[1].score


def test_pinning_nothing_changes_nothing():
    from src.retrieval.fuse import FusedHit, FusedResult, pin_exact

    fused = FusedResult(intent="semantic", alpha=0.5, beta=0.5, vector_k=1, graph_hits=0)
    fused.hits = [FusedHit(id="pr:1", score=0.5, vector_score=0.5, graph_score=0.0, decay=1.0)]
    assert [hit.id for hit in pin_exact(fused, []).hits] == ["pr:1"]
