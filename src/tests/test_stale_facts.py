"""Edges that later GitHub history contradicts are kept and marked, not deleted."""

from __future__ import annotations

from datetime import datetime, timezone

from src.ingestion.models import Issue, PullRequest
from src.knowledge.graph_builder import (
    RELATION_RESOLVES,
    RELATION_REVIEWED,
    RELATION_TOUCHES,
    STALE_DISMISSED,
    STALE_ISSUE_OPEN,
    STALE_UNMERGED,
    GraphBuilder,
)
from src.retrieval.response import relation_lines
from src.tests.test_graph_builder import (
    make_changed_file,
    make_commit,
    make_review,
)


def pull(number: int, *, body: str | None = None, merged: str | None = None,
         closed: str | None = None, author: str = "octocat") -> PullRequest:
    return PullRequest.model_validate({
        "id": number, "number": number, "state": "closed" if closed else "open",
        "title": f"PR {number}", "body": body, "user": {"login": author, "id": 1},
        "html_url": f"https://github.com/o/r/pull/{number}", "labels": [],
        "created_at": "2024-01-01T00:00:00Z", "updated_at": "2024-01-02T00:00:00Z",
        "closed_at": closed, "merged_at": merged,
    })


def issue(number: int, *, state: str) -> Issue:
    return Issue.model_validate({
        "id": number, "number": number, "state": state, "title": f"Issue {number}",
        "user": {"login": "erin", "id": 2}, "html_url": f"https://github.com/o/r/issues/{number}",
        "labels": [], "created_at": "2024-01-01T00:00:00Z", "updated_at": "2024-01-02T00:00:00Z",
    })


def edge(builder: GraphBuilder, source: str, relation: str, target: str) -> dict:
    return next(e for e in builder.edges
                if (e["source"], e["type"], e["target"]) == (source, relation, target))


def at(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def test_a_pull_request_closed_without_merge_resolves_and_changes_nothing():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[pull(5, body="Fixes #10", closed="2024-03-01T00:00:00Z")],
        issues=[issue(10, state="closed")],
        changed_files={5: [make_changed_file("a.py")]},
    )

    for relation, target in ((RELATION_RESOLVES, "ticket:10"), (RELATION_TOUCHES, "file:a.py")):
        found = edge(builder, "pr:5", relation, target)
        assert found["stale_why"] == STALE_UNMERGED
        assert found["stale_since"] == at("2024-03-01T00:00:00Z")
    assert builder.stats.stale_edges == 2


def test_merged_and_still_open_pull_requests_are_left_alone():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(5, body="Fixes #10", merged="2024-03-01T00:00:00Z", closed="2024-03-01T00:00:00Z"),
            pull(6, body="Fixes #11"),
        ],
        issues=[issue(10, state="closed"), issue(11, state="closed")],
    )

    assert not any(e.get("stale_why") for e in builder.edges)
    assert builder.stats.stale_edges == 0


def test_a_merged_revert_pull_request_ends_what_the_reverted_one_did():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(5, body="Fixes #10", merged="2024-03-01T00:00:00Z", closed="2024-03-01T00:00:00Z"),
            pull(9, body="Reverts o/r#5\n\nBroke the build.",
                 merged="2024-04-01T00:00:00Z", closed="2024-04-01T00:00:00Z"),
        ],
        issues=[issue(10, state="closed")],
        changed_files={5: [make_changed_file("a.py")]},
    )

    resolved = edge(builder, "pr:5", RELATION_RESOLVES, "ticket:10")
    assert resolved["stale_why"] == "reverted by #9"
    assert resolved["stale_since"] == at("2024-04-01T00:00:00Z")
    assert edge(builder, "pr:5", RELATION_TOUCHES, "file:a.py")["stale_why"] == "reverted by #9"


def test_an_unmerged_revert_pull_request_ends_nothing():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(5, body="Fixes #10", merged="2024-03-01T00:00:00Z", closed="2024-03-01T00:00:00Z"),
            pull(9, body="Reverts o/r#5"),
        ],
        issues=[issue(10, state="closed")],
    )

    assert edge(builder, "pr:5", RELATION_RESOLVES, "ticket:10").get("stale_why") is None


def test_a_revert_commit_ends_the_closing_claim_of_the_commit_it_names():
    reverted = "a" * 40
    builder = GraphBuilder()
    builder.build(
        issues=[issue(10, state="closed")],
        commits=[
            make_commit(reverted, message="Fix parsing\n\nFixes #10"),
            make_commit("b" * 40, message=f'Revert "Fix parsing"\n\nThis reverts commit {reverted}.'),
        ],
    )

    found = edge(builder, f"commit:{reverted}", RELATION_RESOLVES, "ticket:10")
    assert found["stale_why"] == "reverted by bbbbbbb"


def test_a_revert_naming_a_short_hash_finds_the_one_commit_it_prefixes():
    reverted = "c0ffee" + "1" * 34
    builder = GraphBuilder()
    builder.build(
        issues=[issue(10, state="closed")],
        commits=[
            make_commit(reverted, message="Fixes #10"),
            make_commit("d" * 40, message="This reverts commit c0ffee1."),
        ],
    )

    assert edge(builder, f"commit:{reverted}", RELATION_RESOLVES, "ticket:10")["stale_why"]


def test_merged_work_claiming_to_close_an_open_issue_is_contradicted():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(5, body="Fixes #10", merged="2024-03-01T00:00:00Z", closed="2024-03-01T00:00:00Z"),
            pull(6, body="Fixes #11"),
        ],
        issues=[issue(10, state="open"), issue(11, state="open")],
    )

    contradicted = edge(builder, "pr:5", RELATION_RESOLVES, "ticket:10")
    assert contradicted["stale_why"] == STALE_ISSUE_OPEN
    assert contradicted["stale_since"] is None
    # An open pull request's claim is a plan, not a contradiction.
    assert edge(builder, "pr:6", RELATION_RESOLVES, "ticket:11").get("stale_why") is None


def test_a_removed_file_ends_earlier_touches_only():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(1, merged="2024-01-10T00:00:00Z", closed="2024-01-10T00:00:00Z"),
            pull(2, merged="2024-02-10T00:00:00Z", closed="2024-02-10T00:00:00Z"),
            pull(3, merged="2024-03-10T00:00:00Z", closed="2024-03-10T00:00:00Z"),
        ],
        changed_files={
            1: [make_changed_file("old.py")],
            2: [make_changed_file("old.py", status="removed")],
            3: [make_changed_file("old.py", status="added")],
        },
    )

    earlier = edge(builder, "pr:1", RELATION_TOUCHES, "file:old.py")
    assert earlier["stale_why"] == "file removed in #2"
    assert earlier["stale_since"] == at("2024-02-10T00:00:00Z")
    assert edge(builder, "pr:2", RELATION_TOUCHES, "file:old.py").get("stale_why") is None
    # Added back later: that touch is about the new file.
    assert edge(builder, "pr:3", RELATION_TOUCHES, "file:old.py").get("stale_why") is None


def test_a_rename_ends_touches_of_the_old_path():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[
            pull(1, merged="2024-01-10T00:00:00Z", closed="2024-01-10T00:00:00Z"),
            pull(2, merged="2024-02-10T00:00:00Z", closed="2024-02-10T00:00:00Z"),
        ],
        changed_files={
            1: [make_changed_file("old.py")],
            2: [make_changed_file("new.py", status="renamed", previous_filename="old.py")],
        },
    )

    assert edge(builder, "pr:1", RELATION_TOUCHES, "file:old.py")["stale_why"] == "file renamed to new.py in #2"


def test_a_removal_in_an_unmerged_pull_request_ends_nothing():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[pull(1, merged="2024-01-10T00:00:00Z", closed="2024-01-10T00:00:00Z"), pull(2)],
        changed_files={1: [make_changed_file("old.py")], 2: [make_changed_file("old.py", status="removed")]},
    )

    assert edge(builder, "pr:1", RELATION_TOUCHES, "file:old.py").get("stale_why") is None


def test_a_dismissed_review_is_marked_unless_another_review_stands():
    builder = GraphBuilder()
    builder.build(
        pull_requests=[pull(1)],
        reviews={1: [
            make_review(1, reviewer="dave", state="DISMISSED"),
            make_review(2, reviewer="erin", state="DISMISSED"),
            make_review(3, reviewer="erin", state="APPROVED"),
        ]},
    )

    dismissed = edge(builder, "person:dave", RELATION_REVIEWED, "pr:1")
    assert dismissed["stale_why"] == STALE_DISMISSED
    assert dismissed["stale_since"] is None
    assert edge(builder, "person:erin", RELATION_REVIEWED, "pr:1").get("stale_why") is None


def test_a_stale_edge_reads_as_past_in_the_context():
    names = {"pr:5": "PR 5", "ticket:10": "Issue 10", "person:a": "alice"}
    lines = relation_lines(names, [
        {"source": "pr:5", "relation": "RESOLVES", "target": "ticket:10",
         "stale_since": at("2024-04-01T00:00:00Z"), "stale_why": "reverted by #9"},
        {"source": "person:a", "relation": "AUTHORED", "target": "pr:5"},
        {"source": "pr:5", "relation": "RESOLVES", "target": "ticket:10", "stale_why": "issue is still open"},
    ])

    assert lines == [
        "- PR 5 RESOLVES Issue 10 (no longer holds: since 2024-04-01, reverted by #9)",
        "- alice AUTHORED PR 5",
        "- PR 5 RESOLVES Issue 10 (no longer holds: issue is still open)",
    ]


def reingested(tmp_path, first: dict, second: dict, source: str, target: str) -> dict:
    """The stored edge after two separate builds are written to one store."""
    from src.graphdb import open_context_graph
    from src.knowledge.persist import persist

    with open_context_graph(tmp_path / "graph") as store:
        for payloads in (first, second):
            builder = GraphBuilder()
            builder.build(**payloads)
            persist(store, builder)
        return store.get_relationship(source, target)


LANDED = {"merged": "2024-03-01T00:00:00Z", "closed": "2024-03-01T00:00:00Z"}


def test_closing_the_issue_lifts_the_still_open_mark(tmp_path):
    fix = pull(5, body="Fixes #10", **LANDED)
    stored = reingested(
        tmp_path,
        {"pull_requests": [fix], "issues": [issue(10, state="open")]},
        {"pull_requests": [fix], "issues": [issue(10, state="closed")]},
        "pr:5", "ticket:10",
    )
    assert stored["stale_why"] is None and stored["stale_since"] is None


def test_reopening_and_merging_lifts_the_unmerged_mark(tmp_path):
    issues = [issue(10, state="closed")]
    stored = reingested(
        tmp_path,
        {"pull_requests": [pull(5, body="Fixes #10", closed="2024-02-01T00:00:00Z")], "issues": issues},
        {"pull_requests": [pull(5, body="Fixes #10", **LANDED)], "issues": issues},
        "pr:5", "ticket:10",
    )
    assert stored["stale_why"] is None


def test_a_later_build_that_does_not_see_the_revert_keeps_its_mark(tmp_path):
    fix, issues = pull(5, body="Fixes #10", **LANDED), [issue(10, state="closed")]
    undo = pull(9, body="Reverts o/r#5", merged="2024-04-01T00:00:00Z", closed="2024-04-01T00:00:00Z")
    stored = reingested(
        tmp_path,
        {"pull_requests": [fix, undo], "issues": issues},
        {"pull_requests": [fix], "issues": issues},
        "pr:5", "ticket:10",
    )
    assert stored["stale_why"] == "reverted by #9"
    assert stored["stale_since"] == at("2024-04-01T00:00:00Z")
