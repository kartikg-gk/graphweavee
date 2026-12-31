"""Two isolated identities exercising the real HTTP, OAuth and history paths."""

from base64 import urlsafe_b64encode
from hashlib import sha256
import json
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
import httpx
import openai

from src.api import auth, openrouter
from src.api.app import create_app
from src.api.ratelimit import limiter
from src.models.history import OpenRouterConnection
from src.tests.test_api_surface import FakeEngine


def test_two_connected_accounts_stream_and_keep_separate_history(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHRAG_DATABASE_URL", f"sqlite:///{tmp_path / 'accounts.db'}")
    monkeypatch.delenv("GRAPHRAG_HISTORY_DATABASE_URL", raising=False)
    monkeypatch.setenv("GRAPHRAG_OPENROUTER_CALLBACK_URL", "https://www.graphweave.online/settings")
    monkeypatch.setenv("GRAPHRAG_ENCRYPTION_MASTER_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(auth, "CLERK_ENABLED", True)
    monkeypatch.setattr(auth, "MULTI_TENANCY_ENABLED", False)
    monkeypatch.setattr(auth, "verify_session_token", lambda token: {"sub": token})
    limiter.reset()

    tokens = {"alice": "fixture-openrouter-alice", "bob": "fixture-openrouter-bob"}
    challenges = {}
    routed = []
    exhausted = set()
    model_errors = []

    def exchange(url, *, json, timeout):
        assert url == "https://openrouter.ai/api/v1/auth/keys"
        assert json["code_challenge_method"] == "S256"
        challenge = urlsafe_b64encode(sha256(json["code_verifier"].encode()).digest()).rstrip(b"=").decode()
        assert challenge == challenges[json["code"]]
        return httpx.Response(200, json={"key": tokens[json["code"]]}, request=httpx.Request("POST", url))

    def model(request):
        assert request.url.host == "openrouter.ai"
        credential = request.headers["authorization"].removeprefix("Bearer ")
        owner = next(user for user, key in tokens.items() if key == credential)
        routed.append(owner)
        if owner in exhausted:
            return httpx.Response(402, json={"error": {"message": "private upstream detail"}})
        events = [
            {"choices": [{"delta": {"content": f"Answer billed to {owner}."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        for event in events:
            event.update({"id": "chatcmpl-fixture", "object": "chat.completion.chunk",
                          "created": 1, "model": "fixture-model"})
            event["choices"][0]["index"] = 0
        stream = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream)

    original_client = openai.OpenAI
    original_error = openrouter.safe_model_error

    def remember_error(error):
        model_errors.append(repr(error))
        return original_error(error)

    monkeypatch.setattr(openrouter, "safe_model_error", remember_error)
    monkeypatch.setattr(openrouter.httpx, "post", exchange)
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: original_client(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(model)),
    ))
    alice = {"Authorization": "Bearer alice"}
    bob = {"Authorization": "Bearer bob"}
    with TestClient(create_app(engine_factory=FakeEngine)) as api:
        assert api.post("/api/openrouter/connect").status_code == 401
        payload = {"query": "What changed?", "context": "The fixture changed.", "stream_events": True}
        assert api.post("/api/answer/stream", json=payload, headers=alice).status_code == 428

        alice_state = None
        for user, headers, other in (("alice", alice, bob), ("bob", bob, alice)):
            response = api.post("/api/openrouter/connect", headers=headers)
            assert response.status_code == 200, response.text
            params = parse_qs(urlsplit(response.json()["authorization_url"]).query)
            challenges[user] = params["code_challenge"][0]
            state = parse_qs(urlsplit(params["callback_url"][0]).query)["state"][0]
            if user == "alice":
                alice_state = state
            body = {"code": user, "state": state}
            assert api.post("/api/openrouter/complete", json=body, headers=other).status_code == 400
            assert api.post("/api/openrouter/complete", json=body, headers=headers).json() == {"connected": True}
            assert api.post("/api/openrouter/complete", json=body, headers=headers).status_code == 400
            assert api.get("/api/openrouter", headers=headers).json() == {"enabled": True, "connected": True}
            with openrouter._session() as session:
                stored = session.get(OpenRouterConnection, user)
                assert stored.encrypted_key != tokens[user]

        for user, headers, other in (("alice", alice, bob), ("bob", bob, alice)):
            saved_session = api.post("/api/sessions", json={"title": "Streaming check"}, headers=headers).json()
            session = saved_session["id"]
            trace = api.post("/api/trace", json={"query": "What changed?", "session_id": session}, headers=headers)
            assert trace.status_code == 200, trace.text
            trace_id = trace.json()["trace_id"]
            stream_payload = {**payload, "trace_id": trace_id}
            assert api.post("/api/answer/stream", json=stream_payload, headers=other).status_code == 404
            assert api.post("/api/answer/stream", json={**stream_payload, "query": "Another question"}, headers=headers).status_code == 404
            response = api.post("/api/answer/stream", json=stream_payload, headers=headers)
            assert response.status_code == 200, response.text
            events = [json.loads(line) for line in response.text.splitlines()]
            saved_record = events[-1].pop("record")
            assert saved_record["answer_status"] == "complete"
            assert events == [
                {"type": "token", "text": f"Answer billed to {user}."}, {"type": "done", "text": "", "saved": True},
            ], model_errors
            save_url = f"/api/traces/{trace_id}/answer"
            assert api.put(save_url, json={"answer": events[0]["text"]}, headers=other).status_code == 404
            history_url = f"/api/sessions/{session}/traces"
            assert api.get(history_url, headers=other).status_code == 404
            stored_trace = api.get(history_url, headers=headers).json()[0]
            assert stored_trace["answer"] == events[0]["text"]
            assert stored_trace["answer_status"] == "complete"

        assert routed == ["alice", "bob"]
        exhausted.add("bob")
        pending = api.post("/api/trace", json={"query": "What changed?", "session_id": session}, headers=bob)
        assert pending.status_code == 200
        pending_id = pending.json()["trace_id"]
        rejected = api.post("/api/answer/stream", json={**payload, "trace_id": pending_id}, headers=bob)
        assert json.loads(rejected.text) == {
            "type": "error", "text": "Add credits to your OpenRouter account, then try again.",
        }
        records = api.get(f"/api/sessions/{session}/traces", headers=bob).json()
        pending_trace = next(trace for trace in records if trace["id"] == pending_id)
        assert pending_trace["answer_status"] == "pending"
        assert pending_trace["answer"] is None
        assert api.delete("/api/openrouter", headers=alice).status_code == 204
        assert api.post("/api/answer/stream", json=payload, headers=alice).status_code == 428
        assert api.post("/api/openrouter/complete", json={"code": "alice", "state": alice_state}, headers=alice).status_code == 400
        assert len(api.get("/api/sessions", headers=alice).json()) == 1
        assert api.get("/api/openrouter", headers=bob).json()["connected"] is True
