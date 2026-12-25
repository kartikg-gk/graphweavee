"""Only answering a tenant's request from the pod assigned to it.

With more than one serving process, a tenant request can land on a process
that is not the one holding that tenant's graph. Before this, such a process
either had the graph by accident or returned 503, and nothing told the caller
whether to wait, go elsewhere, or give up. This middleware says which.

The lookup
----------

``assignment_status`` reads every assignment for a tenant and classifies it
relative to this pod. It is a plain function over the control plane, so each
verdict is testable without an application.

A tenant assigned to another pod counts as elsewhere even if that pod is still
loading: the caller still needs to be pointed there, and a pod that is ready is
preferred over one that is not when there is a choice.

The gate
--------

It runs only for routes that read a tenant's graph, only with tenancy on, and
never for preflight requests. The route dependencies still run after it lets a
request through: the tenant is resolved again there, and ``engine_for`` still
answers 503 when the control plane says this pod is ready but the graph has not
reached this process's registry.

Every refusal other than a bad key is also reported, because each one means the
fleet and the traffic reaching it disagree.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import HTTPException
from sqlmodel import select
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..common.config import POD_ID
from ..models import LOAD_READY, PodAssignment, control_plane_sessions
from . import auth as auth_module

logger = logging.getLogger("graphrag.api.routing")

#: The routes that read a tenant's graph. Everything else passes untouched.
TENANT_SCOPED_PREFIXES = ("/api/trace", "/api/subgraph", "/api/suggestions")

READY_HERE = "ready_here"
PULLING_HERE = "pulling_here"
READY_ELSEWHERE = "ready_elsewhere"
UNASSIGNED = "unassigned"

PULLING_DETAIL = "this tenant's graph is still loading on this pod; retry shortly"
ELSEWHERE_DETAIL = "this tenant is served by a different pod"
UNASSIGNED_DETAIL = "no pod is serving this tenant yet"
UNAVAILABLE_DETAIL = "routing unavailable"

RETRY_AFTER_SECONDS = "5"
ASSIGNED_POD_HEADER = "X-Graphrag-Assigned-Pod"


def assignment_status(org_id: str, *, pod_id=None, engine=None) -> tuple[str, dict]:
    """How ``org_id`` is placed relative to ``pod_id``, and the detail to report.

    ``pod_id`` defaults to this process's pod and ``engine`` to the process's
    control plane.
    """
    pod_id = pod_id if pod_id is not None else POD_ID
    engine = engine if engine is not None else auth_module.control_plane().engine

    with control_plane_sessions(engine)() as session:
        placed = dict(session.exec(
            select(PodAssignment.pod_id, PodAssignment.load_status).where(PodAssignment.org_id == org_id)
        ).all())
    if not placed:
        return UNASSIGNED, {}

    # This pod if it has the tenant, else one that can answer now, else any.
    chosen = min(placed, key=lambda pod: (pod != pod_id, placed[pod] != LOAD_READY))
    detail = {"pod_id": chosen, "load_status": placed[chosen]}
    if chosen != pod_id:
        return READY_ELSEWHERE, detail
    if placed[chosen] == LOAD_READY:
        return READY_HERE, {"pod_id": chosen}
    return PULLING_HERE, detail


def _unauthorized() -> JSONResponse:
    """The project's one uniform credential refusal, as a response.

    A middleware cannot raise ``HTTPException``, so this is what the dependency
    would have produced, built directly.
    """
    return JSONResponse(
        {"detail": auth_module.INVALID_CREDENTIALS},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _reads_a_tenant_graph(request: Request) -> bool:
    return (
        auth_module.MULTI_TENANCY_ENABLED
        and request.method != "OPTIONS"
        and request.url.path.startswith(TENANT_SCOPED_PREFIXES)
    )


def _refusal(org_id: str, verdict: str, detail: dict) -> tuple[str, JSONResponse]:
    """What to log and what to answer when this pod is not serving the tenant."""
    body: dict = {"org_id": org_id}
    if verdict == PULLING_HERE:
        return "request arrived while its graph is loading here", JSONResponse(
            {"detail": PULLING_DETAIL, **body}, 503, {"Retry-After": RETRY_AFTER_SECONDS}
        )
    if verdict == READY_ELSEWHERE:
        pod = detail["pod_id"]
        return f"request reached {POD_ID}, served by {pod}", JSONResponse(
            {"detail": ELSEWHERE_DETAIL, **body, "assigned_pod": pod}, 421, {ASSIGNED_POD_HEADER: str(pod)}
        )
    return "request arrived with no pod assigned", JSONResponse({"detail": UNASSIGNED_DETAIL, **body}, 409)


class TenantRoutingMiddleware(BaseHTTPMiddleware):
    """Let a tenant request through only on the pod serving that tenant."""

    async def dispatch(self, request: Request, call_next) -> Response:
        refused = await self._check(request) if _reads_a_tenant_graph(request) else None
        return refused if refused is not None else await call_next(request)

    async def _check(self, request: Request) -> Response | None:
        """The refusal for this request, or ``None`` to let it through."""
        api_key = auth_module.api_key_from(request)
        try:
            # Database reads, here and below, stay off the event loop.
            org_id = await asyncio.to_thread(auth_module.resolve_org, api_key) if api_key is not None else None
        except HTTPException:
            org_id = None
        if org_id is None:
            return _unauthorized()

        try:
            verdict, detail = await asyncio.to_thread(assignment_status, org_id)
        except Exception as exc:  # noqa: BLE001 - any lookup failure is unavailability
            auth_module._report(f"routing lookup failed for {org_id}", exc)
            return JSONResponse({"detail": UNAVAILABLE_DETAIL}, status_code=503)
        if verdict == READY_HERE:
            request.state.org_id = org_id
            return None
        event, response = _refusal(org_id, verdict, detail)
        auth_module._report(f"{org_id}: {event}")
        return response
