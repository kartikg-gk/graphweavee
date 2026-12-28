"""What a tenant's graph actually is, between compiles.

Two tables: the entities an organisation has accumulated, and the
relationships between them. Everything ingestion learns lands here, and the
store file a process serves from is later *derived* from these rows.

That is a change in what counts as authoritative, and it is worth being
explicit about: on this path the database is the truth and the store file is a
build output, so a store that is lost or corrupted is rebuilt rather than
recovered. **Only on this path.** The single-process path still opens a store
directly and still treats it as the primary thing; nothing here touches it.

Why these live beside the control plane
---------------------------------------

Same database, same connection. The control plane holds which tenant is
served what; this holds what there is to serve. They are written by the same
processes in the same transactions — a compile reads an organisation's rows
and writes an artifact row about the result — and splitting them would make
that two connections and no transaction spanning both.

Splitting them later is one environment variable and a second engine. Merging
two databases back into one is a migration, so the reversible direction is the
one to start from.

The schema call still creates **only these two tables**, the way the control
plane's creates only its own. Both share one model registry, and a call that
created everything in it would mean importing a module for one constant was
enough to put somebody else's tables in your database.

Keys, and the tenant that scopes them
-------------------------------------

A node identifier is unique **within** an organisation and nowhere else. Two
tenants can each hold a pull request numbered 41, and they are different
nodes. So the key is the pair, and every index leads with the organisation
because there is no query here that is not scoped to one tenant.

An edge carries a generated key so a row has a stable handle, but its
*identity* is the four-tuple of organisation, source, target and relation
type. The constraint on those four is what stops the same relationship being
recorded twice; the surrogate is a handle, not an identity.
"""

from __future__ import annotations

import uuid
from importlib import import_module
from typing import Any, Optional
from weakref import WeakSet

from sqlalchemy import JSON, Column, Engine, Index, UniqueConstraint
from sqlmodel import Field, Session, SQLModel

#: Longest relationship kind an edge may carry.
RELATION_TYPE_MAX = 64


def _by_tenant(table: str, name: str, *columns: str) -> Index:
    """An index led by the organisation, which every query here is scoped to."""
    return Index(f"{table}_org_{name}", "org_id", *columns)


def _open_ended() -> Any:
    """A nullable JSON column, for a value whose shape the producer decides."""
    return Field(default=None, sa_column=Column(JSON, nullable=True))


class EntityNode(SQLModel, table=True):
    """One entity in one organisation's graph, keyed by the pair."""

    __tablename__ = "entity_nodes"
    __table_args__ = (
        _by_tenant("entity_nodes", "repo", "repo_id"),
        _by_tenant("entity_nodes", "label", "label"),
    )

    org_id: str = Field(primary_key=True)
    node_id: str = Field(primary_key=True)
    #: The display name and entity kind are required even for shared entities.
    name: str
    label: str
    created_at: int
    updated_at: int
    repo_id: Optional[str] = Field(default=None, index=True)
    entity_metadata: Optional[dict[str, Any]] = _open_ended()
    semantic_vector: Optional[list[float]] = _open_ended()


#: What makes two edges the same edge. ``edge_id`` is only a handle for a row.
_EDGE_IDENTITY = ("org_id", "source_id", "target_id", "relation_type")


class EntityEdge(SQLModel, table=True):
    """One relationship in one organisation's graph."""

    __tablename__ = "entity_edges"
    __table_args__ = (
        UniqueConstraint(*_EDGE_IDENTITY, name="entity_edges_one_per_relation"),
        # Walked both ways, and an index on one end cannot answer for the other.
        _by_tenant("entity_edges", "source", "source_id"),
        _by_tenant("entity_edges", "target", "target_id"),
    )

    edge_id: str = Field(default_factory=lambda: uuid.uuid4().hex, primary_key=True)
    org_id: str = Field(index=True)
    source_id: str
    target_id: str
    relation_type: str = Field(max_length=RELATION_TYPE_MAX)
    #: How strongly the two are related.
    weight: float = Field(default=1.0)
    created_at: int


#: Exactly the tables this module owns, in creation order.
GRAPH_STORE_MODELS = (EntityNode, EntityEdge)
GRAPH_STORE_TABLES = tuple(model.__table__ for model in GRAPH_STORE_MODELS)

#: Databases this process has set up. Held weakly, so a closed one is let go.
_prepared: WeakSet[Engine] = WeakSet()


def create_graph_store_schema(engine: Engine) -> None:
    """Bring these two tables up, and no others. Safe to call on every start."""
    SQLModel.metadata.create_all(engine, tables=list(GRAPH_STORE_TABLES), checkfirst=True)


def ensure_graph_store_schema(engine: Engine) -> bool:
    """Set ``engine`` up the first time it is seen. Returns whether it was.

    Ingestion calls this before every batch, so the answer is remembered
    instead of asked for. It is remembered per database: a process that writes
    to a second one sets that up too.
    """
    if engine in _prepared:
        return False
    create_graph_store_schema(engine)
    _prepared.add(engine)
    return True


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------


def upsert_nodes(db: Session, rows: list[dict[str, Any]]) -> int:
    """Write these entities, renewing any already there. Returns how many.

    When an entity was first seen is the one thing a rewrite leaves alone.
    """
    identity = ("org_id", "node_id")
    renewed = set(EntityNode.model_fields) - {*identity, "created_at"}
    stored_rows = []
    for row in rows:
        stored = row.copy()
        stored["entity_metadata"] = stored.pop("properties", None)
        stored["semantic_vector"] = stored.pop("embedding", None)
        stored_rows.append(stored)
    return _merge(db, EntityNode, stored_rows, identity, renewed)


def upsert_edges(db: Session, rows: list[dict[str, Any]]) -> int:
    """Write these relationships, renewing the weight of any already there."""
    handled = [{"edge_id": uuid.uuid4().hex} | row for row in rows]
    return _merge(db, EntityEdge, handled, _EDGE_IDENTITY, {"weight"})


def _merge(db: Session, model, rows: list[dict[str, Any]], identity, renewed) -> int:
    """Insert ``rows`` in one statement; where ``identity`` exists, set ``renewed``.

    An upsert is spelled per database, by the dialect module of the connection
    in use. One statement for the list, because ingestion sends hundreds.
    """
    if rows:
        dialect = db.get_bind().dialect.name
        statement = import_module(f"sqlalchemy.dialects.{dialect}").insert(model.__table__).values(rows)
        fresh = {column: statement.excluded[column] for column in sorted(renewed)}
        db.execute(statement.on_conflict_do_update(index_elements=list(identity), set_=fresh))
    return len(rows)
