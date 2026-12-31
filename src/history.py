"""Sessions and traces, and who is allowed to see them.

The operations around the history tables. Two rules run through all of them.

Ownership is checked on every path, separately
----------------------------------------------

Renaming somebody else's session is refused, and **so is reading one**. The
read check is written out where the read happens rather than being assumed to
follow from the write check: a system that guards the operation that changes
things and not the one that shows them is a system that looks protected from
the outside and is not, and the read is the one that leaks.

A session that belongs to somebody else and a session that does not exist
raise the **same** refusal, carrying nothing that distinguishes them. Telling
the two apart would let anyone enumerate which identifiers are real.

History never breaks a query
----------------------------

The two operations the query path calls — finding who owns a session, and
writing a trace into one — swallow every database failure and return nothing.
Answering a question without recording it is a materially better outcome than
refusing to answer because the recording failed, and the person asking cannot
do anything about a history database being down.

That tolerance stops at the query path. The operations a route calls
directly — creating, listing, reading — raise, because a caller who asked to
see their sessions and got an empty list would believe they had none.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, and_, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select

from .models.history import (
    DEFAULT_SESSION_TITLE,
    ChatSession,
    TraceLog,
    User,
    create_history_engine,
    create_history_schema,
    history_sessions,
)

logger = logging.getLogger("graphrag.history")

#: The domain a made-up address is built under when a real one cannot be
#: used. Never deliverable, which is the point: it is a placeholder, not a way
#: to reach anybody.
PLACEHOLDER_DOMAIN = "users.graphrag.local"


class SessionNotAvailable(RuntimeError):
    """This session cannot be acted on by this caller.

    **One error for two situations**: no such session, and somebody else's
    session. Distinguishing them in the response would turn this into a way
    to ask whether a given identifier exists.
    """


@dataclass(frozen=True)
class SessionRecord:
    """One session, as its owner sees it."""

    id: str
    user_id: str
    title: str
    created_at: datetime


@dataclass(frozen=True)
class TraceRecord:
    """One recorded question and what answering it involved."""

    id: str
    session_id: str
    query: str
    execution_plan: dict[str, Any]
    graph_payload: Any
    created_at: datetime
    graph_id: str | None = None
    answer: str | None = None
    answer_status: str = "pending"


# --------------------------------------------------------------------------
# the people
# --------------------------------------------------------------------------


def ensure_user(db: Session, user_id: str, email: str | None = None) -> User:
    """The row for ``user_id``, created on first sight.

    **An address that belongs to a different identifier does not fail the
    request.** Two identifiers claiming one address is a question about
    identity that this table cannot answer, and answering it wrongly in
    either direction is worse than not answering: refusing would block a
    session over an email, and merging would hand one person another's
    history. So the second identifier gets a placeholder address instead,
    which nothing sends mail to and nobody sees. No address at all gets the
    placeholder too.
    """
    user = db.get(User, user_id)
    if user is not None:
        return user

    address = email or ""
    holder = db.exec(select(User.id).where(User.email == address)).first() if address else None
    if holder is not None:
        logger.warning("%s claims an address already held by %s; using a placeholder", user_id, holder)
    if holder is not None or not address:
        address = f"{user_id}@{PLACEHOLDER_DOMAIN}"

    user = User(id=user_id, email=address)
    db.add(user)
    # Surfaces any remaining uniqueness conflict here rather than at commit.
    db.flush()
    return user


# --------------------------------------------------------------------------
# what a route calls
# --------------------------------------------------------------------------


def create_or_rename_session(
    user_id: str,
    title: str = DEFAULT_SESSION_TITLE,
    *,
    session_id: str | None = None,
    email: str | None = None,
    engine: Engine | None = None,
) -> SessionRecord:
    """Start a session, or retitle one this caller already owns."""
    made = engine if engine is not None else create_history_engine()
    sessions = history_sessions(made)

    with sessions() as db:
        if session_id:
            session = _owned(db, session_id, user_id)
            session.title = title
        else:
            # The user row is created here rather than anywhere earlier
            # because this is the first moment anything needs one to exist.
            ensure_user(db, user_id, email)
            session = ChatSession(user_id=user_id, title=title)
            db.add(session)
        db.commit()
        db.refresh(session)
        return _session_record(session)


def list_sessions(user_id: str, *, engine: Engine | None = None) -> list[SessionRecord]:
    """This caller's sessions, most recent first."""
    made = engine if engine is not None else create_history_engine()
    sessions = history_sessions(made)

    with sessions() as db:
        rows = db.exec(
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.created_at.desc())
        ).all()

    return [_session_record(row) for row in rows]


def list_traces(
    user_id: str, session_id: str, *, engine: Engine | None = None,
    limit: int | None = None, before: str | None = None,
) -> list[TraceRecord]:
    """Everything recorded in one session, oldest first.

    **The ownership check here is its own**, not a consequence of the one on
    renaming. This is the path that would hand somebody another person's
    questions, and it is the one worth being explicit about.
    """
    made = engine if engine is not None else create_history_engine()
    sessions = history_sessions(made)

    with sessions() as db:
        _owned(db, session_id, user_id)

        statement = select(TraceLog).where(TraceLog.session_id == session_id)
        if limit is None:
            statement = statement.order_by(TraceLog.created_at.asc(), TraceLog.id.asc())
        else:
            if before is not None:
                anchor = db.get(TraceLog, before)
                if anchor is None or anchor.session_id != session_id:
                    raise SessionNotAvailable(session_id)
                statement = statement.where(or_(
                    TraceLog.created_at < anchor.created_at,
                    and_(TraceLog.created_at == anchor.created_at, TraceLog.id < anchor.id),
                ))
            statement = statement.order_by(TraceLog.created_at.desc(), TraceLog.id.desc()).limit(limit)
        rows = db.exec(statement).all()

    return [
        TraceRecord(
            id=row.id,
            session_id=row.session_id,
            query=row.query,
            execution_plan=row.retrieval_steps,
            graph_payload=_graph_results(row.evidence),
            created_at=row.created_at,
            graph_id=_graph_id(row.evidence),
            answer=_answer(row.evidence),
            answer_status=_answer_status(row.evidence),
        )
        for row in rows
    ]


def _owned(db: Session, session_id: str, user_id: str) -> ChatSession:
    """The session, if this caller owns it. Otherwise the same refusal either
    way — see ``SessionNotAvailable``."""
    session = db.get(ChatSession, session_id)
    if session is None or session.user_id != user_id:
        raise SessionNotAvailable(session_id)
    return session


# --------------------------------------------------------------------------
# what the query path calls
# --------------------------------------------------------------------------


def _leniently(work, engine: Engine | None, purpose: str):
    """``work(db)``, or ``None`` with a logged warning if anything goes wrong.

    For the query path only: a question that was answered and not recorded is
    a lost trace, while one refused because it could not be recorded is a lost
    answer, which is worse. Connecting is inside the guard too.
    """
    try:
        with history_sessions(engine if engine is not None else create_history_engine())() as db:
            return work(db)
    except Exception:  # noqa: BLE001 - history must not break a query
        logger.warning("could not %s", purpose, exc_info=True)
        return None


def session_owner(session_id: str, *, engine: Engine | None = None) -> str | None:
    """Who owns ``session_id``, or ``None``.

    ``None`` covers two things that the caller treats identically: no such
    session, and a history database that could not be reached.
    """
    owner = select(ChatSession.user_id).where(ChatSession.id == session_id)
    return _leniently(lambda db: db.exec(owner).first(), engine, f"read the owner of session {session_id}")


def persist_trace(
    session_id: str,
    query: str,
    execution_plan: dict[str, Any],
    graph_payload: Any,
    *,
    graph_id: str | None = None,
    engine: Engine | None = None,
) -> str | None:
    """Write one trace. Returns its identifier, or ``None`` if it was lost.

    With ``graph_id`` the payload is stored beside the graph it came from.
    """
    def write(db: Session) -> str:
        row = TraceLog(session_id=session_id, query=query, retrieval_steps=execution_plan)
        row.evidence = {"results": graph_payload, "graph_id": graph_id} if graph_id else graph_payload
        db.add(row)
        db.commit()
        return row.id

    return _leniently(write, engine, f"record a trace for {session_id}")


def _trace_for_answer(db: Session, user_id: str, trace_id: str, *, query: str | None = None) -> TraceLog:
    row = db.get(TraceLog, trace_id)
    if row is None or (query is not None and row.query != query):
        raise SessionNotAvailable(trace_id)
    _owned(db, row.session_id, user_id)
    return row


def check_trace_for_answer(user_id: str, trace_id: str, query: str) -> None:
    with history_sessions(create_history_engine())() as db:
        _trace_for_answer(db, user_id, trace_id, query=query)


def save_trace_answer(
    user_id: str, trace_id: str, answer: str, *, query: str | None = None, engine: Engine | None = None
) -> TraceRecord:
    """Save a completed answer on a trace owned by the caller."""
    made = engine if engine is not None else create_history_engine()
    with history_sessions(made)() as db:
        row = _trace_for_answer(db, user_id, trace_id, query=query)
        payload = row.evidence
        if isinstance(payload, dict) and "results" in payload and (
            "graph_id" in payload or "answer_status" in payload
        ):
            stored = dict(payload)
        else:
            stored = {"results": payload}
        stored.update(answer=answer, answer_status="complete")
        row.evidence = stored
        db.add(row)
        db.commit()
        db.refresh(row)
        return TraceRecord(
            id=row.id, session_id=row.session_id, query=row.query,
            execution_plan=row.retrieval_steps,
            graph_payload=_graph_results(row.evidence),
            created_at=row.created_at, graph_id=_graph_id(row.evidence),
            answer=_answer(row.evidence), answer_status=_answer_status(row.evidence),
        )


def _graph_id(payload: Any) -> str | None:
    """The graph recorded in a wrapped payload, absent on legacy traces."""
    if not isinstance(payload, dict):
        return None
    value = payload.get("graph_id")
    return value if isinstance(value, str) and value else None


def _answer(payload: Any) -> str | None:
    value = payload.get("answer") if isinstance(payload, dict) else None
    return value if isinstance(value, str) else None


def _answer_status(payload: Any) -> str:
    if isinstance(payload, dict) and payload.get("answer_status") == "complete":
        return "complete"
    return "pending"


def _graph_results(payload: Any) -> Any:
    """Expose the original result payload while keeping provenance internal."""
    if isinstance(payload, dict) and "results" in payload and (
        "graph_id" in payload or "answer_status" in payload
    ):
        return payload["results"]
    return payload


# --------------------------------------------------------------------------
# bringing it up
# --------------------------------------------------------------------------


def initialize(engine: Engine | None = None) -> Engine:
    """Create the history tables."""
    made = engine if engine is not None else create_history_engine()
    try:
        create_history_schema(made)
    except SQLAlchemyError:
        logger.warning("could not bring up the history tables", exc_info=True)
    return made


def _session_record(session: ChatSession) -> SessionRecord:
    return SessionRecord(
        id=session.id,
        user_id=session.user_id,
        title=session.title,
        created_at=session.created_at,
    )
