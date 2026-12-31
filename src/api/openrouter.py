"""Connect an individual GraphWeave account to its own OpenRouter key."""

from base64 import urlsafe_b64encode
from contextlib import contextmanager
from hashlib import sha256
import os
import secrets
import time
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .. import vault
from ..models.history import (
    HistoryNotConfigured, OpenRouterAuthorization, OpenRouterConnection,
    create_history_engine, history_sessions,
)
from . import auth
from .auth import get_current_user
from .ratelimit import limiter


router = APIRouter(prefix="/api/openrouter", tags=["OpenRouter"])
BASE_URL = "https://openrouter.ai/api/v1"
CALLBACK_VARIABLE = "GRAPHRAG_OPENROUTER_CALLBACK_URL"
MODEL_VARIABLE = "GRAPHRAG_OPENROUTER_MODEL"
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
AUTHORIZATION_SECONDS = 600
CONNECT_MESSAGE = "Connect OpenRouter in Settings to use your own credits."


def enabled() -> bool:
    return bool(os.environ.get(CALLBACK_VARIABLE, "").strip())


def _require_account() -> None:
    if not auth.CLERK_ENABLED:
        raise HTTPException(503, "OpenRouter connections require GraphWeave sign-in.")


def billing_user(user: str = Depends(get_current_user)) -> str | None:
    if enabled():
        _require_account()
        return user
    return None


@contextmanager
def _session():
    try:
        engine = create_history_engine()
    except HistoryNotConfigured:
        raise HTTPException(503, "OpenRouter connection storage is unavailable.") from None
    try:
        with history_sessions(engine)() as session:
            yield session
    finally:
        engine.dispose()


def _upsert(session, model, values):
    insert = sqlite_insert if session.get_bind().dialect.name == "sqlite" else pg_insert
    statement = insert(model).values(**values)
    session.exec(statement.on_conflict_do_update(
        index_elements=["user_id"],
        set_={key: value for key, value in values.items() if key != "user_id"},
    ))


def _encrypted(value: str) -> str:
    try:
        return vault.encrypt(value)
    except vault.VaultError:
        raise HTTPException(503, "OpenRouter connection encryption is unavailable.") from None


def _decrypted(value: str) -> str:
    try:
        return vault.decrypt(value)
    except vault.VaultError:
        raise HTTPException(503, "OpenRouter connection encryption is unavailable.") from None


def _callback(state: str) -> str:
    target = urlsplit(os.environ.get(CALLBACK_VARIABLE, "").strip())
    local = target.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not target.hostname or target.username or target.password or target.query or target.fragment
        or not target.path or not (target.scheme == "https" or (local and target.scheme == "http"))
    ):
        raise HTTPException(503, "Set a valid OpenRouter callback URL before connecting.")
    return urlunsplit(target._replace(query=urlencode({"state": state})))


class CompleteAuthorization(BaseModel):
    code: str = Field(min_length=1, max_length=2048)
    state: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


@router.get("")
def status(user: str = Depends(get_current_user)) -> dict:
    if not enabled():
        return {"enabled": False, "connected": False}
    _require_account()
    with _session() as session:
        return {"enabled": True, "connected": session.get(OpenRouterConnection, user) is not None}


@router.post("/connect")
@limiter.limit("10/minute")
def connect(request: Request, user: str | None = Depends(billing_user)) -> dict:
    if user is None:
        raise HTTPException(404, "OpenRouter connections are disabled.")
    state = secrets.token_urlsafe(32)
    callback = _callback(state)
    verifier = secrets.token_urlsafe(64)
    challenge = urlsafe_b64encode(sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    with _session() as session:
        _upsert(session, OpenRouterAuthorization, {
            "user_id": user, "state": state, "encrypted_verifier": _encrypted(verifier),
            "expires_at": int(time.time()) + AUTHORIZATION_SECONDS,
        })
        session.commit()
    return {"authorization_url": "https://openrouter.ai/auth?" + urlencode({
        "callback_url": callback, "code_challenge": challenge, "code_challenge_method": "S256",
    })}


def _exchange(code: str, verifier: str) -> str:
    try:
        response = httpx.post(
            f"{BASE_URL}/auth/keys",
            json={"code": code, "code_verifier": verifier, "code_challenge_method": "S256"},
            timeout=12,
        )
        response.raise_for_status()
        key = response.json().get("key")
    except (httpx.HTTPError, ValueError, AttributeError):
        raise HTTPException(400, "OpenRouter authorization failed. Start the connection again.") from None
    if not isinstance(key, str) or not key:
        raise HTTPException(400, "OpenRouter did not return a key. Start the connection again.")
    return key


@router.post("/complete")
@limiter.limit("10/minute")
def complete(request: Request, body: CompleteAuthorization, user: str | None = Depends(billing_user)) -> dict:
    if user is None:
        raise HTTPException(404, "OpenRouter connections are disabled.")
    expired = HTTPException(400, "This OpenRouter connection expired or was already used. Start again.")
    with _session() as session:
        pending = session.get(OpenRouterAuthorization, user)
        if (pending is None or not secrets.compare_digest(pending.state, body.state)
                or pending.expires_at <= time.time()):
            raise expired
        verifier = _decrypted(pending.encrypted_verifier)

    encrypted_key = _encrypted(_exchange(body.code, verifier))
    with _session() as session:
        consumed = session.exec(delete(OpenRouterAuthorization).where(
            OpenRouterAuthorization.user_id == user,
            OpenRouterAuthorization.state == body.state,
            OpenRouterAuthorization.expires_at > int(time.time()),
        ).returning(OpenRouterAuthorization.user_id)).first()
        if consumed is None:
            raise expired
        _upsert(session, OpenRouterConnection, {"user_id": user, "encrypted_key": encrypted_key})
        session.commit()
    return {"connected": True}


@router.delete("", status_code=204)
def disconnect(user: str | None = Depends(billing_user)) -> Response:
    if user is None:
        raise HTTPException(404, "OpenRouter connections are disabled.")
    with _session() as session:
        for model in (OpenRouterAuthorization, OpenRouterConnection):
            session.exec(delete(model).where(model.user_id == user))
        session.commit()
    return Response(status_code=204)


def configured_model() -> str:
    return os.environ.get(MODEL_VARIABLE, "").strip() or DEFAULT_MODEL


def client_for(user: str, timeout: float):
    from openai import OpenAI

    with _session() as session:
        connection = session.get(OpenRouterConnection, user)
        if connection is None:
            raise HTTPException(428, CONNECT_MESSAGE)
        key = _decrypted(connection.encrypted_key)
    model = configured_model()
    return OpenAI(base_url=BASE_URL, api_key=key, timeout=timeout, max_retries=0), model


def safe_model_error(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if status_code == 402 or code in (402, "402", "payment_required", "insufficient_credits"):
        return "Add credits to your OpenRouter account, then try again."
    if status_code in {401, 403}:
        return "OpenRouter rejected this key. Reconnect it in Settings."
    if status_code == 429:
        return "OpenRouter is rate-limiting requests. Try again shortly."
    return "OpenRouter could not complete the request. Try again."
