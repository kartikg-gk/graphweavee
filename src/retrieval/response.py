"""What a traced query answers with, and the text built from it.

``RankedEntity`` keeps the public score fields together with the evidence for one
entity. ``RetrievalResult`` packages the ranking and its trace
log. ``build_context`` and ``format_page_content`` turn nodes into the text a
model would be given; both write each document's text once, and refer back to
it by id when a later node draws on the same document.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(slots=True, kw_only=True)
class RankedEntity:
    id: str
    score_total: float
    score_graph: float
    score_vector: float
    label: str | None
    type: str | None
    documents: list[dict] = field(default_factory=list)
    recency: float = 1.0
    age_days: float | None = None


@dataclass
class RetrievalResult:
    query: str
    results: list[RankedEntity]
    trace_log: dict


def display_name(node_id: str, label: str | None) -> str:
    """How an entity is named in a context: a PR or issue with its number, a commit with its short hash.

    A PR's label is its title, so without this the answer saw "Fix the pager"
    and could not say which PR it was.
    """
    kind, _, value = node_id.partition(":")
    if kind == "commit" and len(value) >= 7:
        short = value[:7]
        return f"commit {short} {label}" if label and label != node_id and short not in label else f"commit {short}"
    prefix = {"pr": "PR", "ticket": "Issue"}.get(kind)
    if prefix and value.isdigit() and f"#{value}" not in (label or ""):
        return f"{prefix} #{value} {label}" if label and label != node_id else f"{prefix} #{value}"
    return label or node_id


def _names(node: RankedEntity) -> tuple[str, str]:
    return display_name(node.id, node.label), node.type or "Unknown"


#: Most relation lines one context carries.
MAX_RELATIONS = 50


#: Relations every item has, which say nothing about a question.
SILENT_RELATIONS = frozenset({"PART_OF"})


def relation_lines(names: Mapping[str, str], edges: Iterable[Mapping[str, Any]]) -> list[str]:
    """Edges as ``SUBJECT RELATION OBJECT``, by label.

    The entity list alone names things and says nothing about how they connect,
    so a question like "who reviewed the fix for #12" had the reviewer, the PR
    and the issue in context and no line joining them. ``names`` maps id to
    label for every entity an edge may name; an edge naming any other is left
    out, as is one in ``SILENT_RELATIONS``. An edge history marked as no longer
    holding keeps its line, with the reason after it, so the model reads it as
    past rather than current. Edges keep their given order, at most
    ``MAX_RELATIONS``.
    """
    lines: list[str] = []
    for edge in edges:
        if edge.get("relation") in SILENT_RELATIONS:
            continue
        source, target = names.get(edge.get("source")), names.get(edge.get("target"))
        if source is None or target is None:
            continue
        line = f"- {source} {edge.get('relation') or 'RELATED_TO'} {target}"
        if edge.get("stale_why"):
            since = edge.get("stale_since")
            when = f"since {since:%Y-%m-%d}, " if since else ""
            line += f" (no longer holds: {when}{edge['stale_why']})"
        if line not in lines:
            lines.append(line)
        if len(lines) >= MAX_RELATIONS:
            break
    return lines


def build_context(results: Iterable[RankedEntity], relations: Iterable[str] = ()) -> str:
    """The ranked entities, how they connect, then each document's text once."""
    results = list(results)
    lines: list[str] = []
    chunks: list[str] = []
    first_under: dict[str, str] = {}

    for node in results:
        label, kind = _names(node)
        lines.append(f"- {label} ({kind})")
        for document in node.documents:
            text = (document.get("content") or "").strip()
            if not text:
                continue
            doc_id = document.get("doc_id")
            if doc_id in first_under:
                lines.append(f"  (its source text is listed below as {first_under[doc_id]})")
                continue
            first_under[doc_id] = f"[{label}]"
            chunks.append(f"[{label}] {text}")

    parts = (
        ("GRAPH FACTS", "\n".join(lines)),
        ("RELATIONS", "\n".join(relations)),
        ("SOURCE TEXT", "\n\n".join(chunks)),
    )
    return "\n\n".join(f"{heading}:\n{body}" for heading, body in parts if body)


def format_page_content(node: RankedEntity, seen: set[str] | None = None) -> str:
    """One node as text: its name, then what its documents say.

    ``seen`` holds the ids of documents already written, and is added to, so a
    caller printing several nodes can print each document once.
    """
    seen = set() if seen is None else seen
    label, kind = _names(node)
    paragraphs = [f"{label} ({kind})"]
    for document in node.documents:
        doc_id, text = document.get("doc_id"), (document.get("content") or "").strip()
        if text:
            paragraphs.append(f"(source {doc_id}, shown above)" if doc_id in seen else text)
            seen.add(doc_id)
    return "\n\n".join(paragraphs)


def documents_payload(records: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Store documents in the response's shape: ``doc_id``, ``content``, ``path``."""
    return [
        {"doc_id": record.get("id"), "content": record.get("content"), "path": record.get("path")}
        for record in records or ()
    ]


def routed_response(run, store) -> RetrievalResult:
    """A retrieval run as a ``RetrievalResult``, labels and documents attached."""
    from ..results import trace_payload

    hits = list(getattr(run, "hits", ()) or ())
    documents = store.documents_for_entities([hit.id for hit in hits]) if hits else {}

    results = []
    for hit in hits:
        entity = store.get_entity(hit.id) or {}
        age = getattr(hit, "age_days", None)
        results.append(
            RankedEntity(
                id=hit.id,
                label=entity.get("label"),
                type=entity.get("type") or getattr(hit, "node_type", None),
                score_total=float(hit.score),
                score_vector=float(getattr(hit, "vector_score", 0.0)),
                score_graph=float(getattr(hit, "graph_score", 0.0)),
                recency=round(float(getattr(hit, "decay", 1.0)), 4),
                age_days=round(age, 1) if age is not None else None,
                documents=documents_payload(documents.get(hit.id, [])),
            )
        )

    raw = getattr(run, "trace_log", None)
    trace_log = dict(raw) if isinstance(raw, dict) else (trace_payload(raw) or {})
    return RetrievalResult(query=getattr(run, "query", ""), results=results, trace_log=trace_log)
