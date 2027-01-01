"""Atomic cognitive continuity endpoints (wave 37)."""

from __future__ import annotations

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from styx import sleep
from styx.http import registry
from styx.http.auth import require_auth
from styx.http.models import (
    CognitionCommitRequest,
    CognitionCommitResponse,
    CognitionObserveRequest,
    CognitionObserveResponse,
    CognitionPreturnRequest,
    CognitionPreturnResponse,
    CognitionReadyClaimRequest,
    CognitionReadyClaimResponse,
    CognitionReadyResolveRequest,
    CognitionReadyResolveResponse,
    CognitionReadySignalRequest,
    CognitionReadySignalResponse,
    CognitionWillProjection,
)
from styx.providers.memory import _coerce_session_id
from styx.storage.cognition import (
    CognitionPromptBudgetExceeded,
    CognitiveCommitConflict,
    PredecessorNotReady,
    SnapshotReplayConflict,
)
from styx.storage.observations import ObservationBackpressure, ObservationConflict
from styx.storage.ready_events import ReadyEventBackpressure, ReadyEventConflict

router = APIRouter()


@router.post(
    "/cognition/observations",
    response_model=CognitionObserveResponse,
    dependencies=[Depends(require_auth)],
)
def observe(req: CognitionObserveRequest) -> CognitionObserveResponse:
    """Append one preliminary-reduced external difference."""
    session = registry.get(req.agent_id)
    payload = req.model_dump(exclude={"agent_id"})
    try:
        result = session.core.cognition_observe(**payload)
    except ObservationConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ObservationBackpressure, ReadyEventBackpressure) as exc:
        pending_count = getattr(exc, "pending_count", 0)
        retry_after_s = getattr(exc, "retry_after_s", 5)
        raise HTTPException(
            status_code=429,
            detail={
                "code": "observation_backpressure",
                "pending_count": pending_count,
                "retry_after_s": retry_after_s,
            },
            headers={"Retry-After": str(retry_after_s)},
        ) from exc
    return CognitionObserveResponse.model_validate(result)


@router.get(
    "/cognition/will",
    response_model=CognitionWillProjection,
    dependencies=[Depends(require_auth)],
)
def inspect_will(
    response: Response, agent_id: str = Query(min_length=1, max_length=256),
) -> CognitionWillProjection:
    """Compute the current agent's projection without a preturn, wake-up or inference."""
    response.headers["Cache-Control"] = "no-store"
    return CognitionWillProjection.model_validate(registry.get(agent_id).core.cognition_will())


@router.post(
    "/cognition/preturn",
    response_model=CognitionPreturnResponse,
    dependencies=[Depends(require_auth)],
)
def preturn(req: CognitionPreturnRequest, request: Request) -> CognitionPreturnResponse:
    session = registry.get(req.agent_id)
    registry.note_activity(request, req.agent_id, entering=True, host_key=req.host_key)
    payload = req.model_dump(exclude={"agent_id"})
    try:
        result = session.core.cognition_preturn(**payload)
    except PredecessorNotReady as exc:
        terminal = str(exc) == "terminal_failure"
        raise HTTPException(
            status_code=409 if terminal else 503,
            detail={"reduction_status": str(exc), "retryable": not terminal},
            headers=None if terminal else {"Retry-After": "1"},
        ) from exc
    except SnapshotReplayConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CognitionPromptBudgetExceeded as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return CognitionPreturnResponse.model_validate(result)


@router.post(
    "/cognition/commit",
    response_model=CognitionCommitResponse,
    dependencies=[Depends(require_auth)],
)
def commit(req: CognitionCommitRequest, request: Request) -> CognitionCommitResponse:
    session = registry.get(req.agent_id)
    payload = req.model_dump(exclude={"agent_id"})
    try:
        result = session.core.cognition_commit(**payload)
        broker = request.app.state.host_model_broker
        if request.app.state.config.sleep and broker and not result.get("duplicate"):
            broker.wake(req.agent_id)
    except CognitiveCommitConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return CognitionCommitResponse.model_validate(result)


@router.post(
    "/cognition/ready-events/claim",
    response_model=CognitionReadyClaimResponse,
    dependencies=[Depends(require_auth)],
)
def claim_ready(req: CognitionReadyClaimRequest, request: Request) -> CognitionReadyClaimResponse:
    session = registry.get(req.agent_id)
    if registry.is_sleeping(request, req.agent_id):
        # Leave autonomous events unleased until the agent wakes.
        return CognitionReadyClaimResponse()
    try:
        result = session.core.cognition_ready_claim(**req.model_dump(exclude={"agent_id"}))
    except ReadyEventBackpressure as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return CognitionReadyClaimResponse.model_validate(result)


@router.post(
    "/cognition/ready-events/resolve",
    response_model=CognitionReadyResolveResponse,
    dependencies=[Depends(require_auth)],
)
def resolve_ready(req: CognitionReadyResolveRequest) -> CognitionReadyResolveResponse:
    session = registry.get(req.agent_id)
    try:
        result = session.core.cognition_ready_resolve(**req.model_dump(exclude={"agent_id"}))
    except ReadyEventConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return CognitionReadyResolveResponse.model_validate(result)


@router.post(
    "/cognition/ready-events/signal",
    response_model=CognitionReadySignalResponse,
    dependencies=[Depends(require_auth)],
)
def signal_ready(req: CognitionReadySignalRequest) -> CognitionReadySignalResponse:
    session = registry.get(req.agent_id)
    try:
        result = session.core.cognition_ready_signal(signal_generation=req.signal_generation)
    except ReadyEventBackpressure as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return CognitionReadySignalResponse.model_validate(result)


class SleepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    agent_id: str = Field(min_length=1, max_length=256)
    session_id: str = Field(min_length=1, max_length=256)
    resume_intent: str = Field(min_length=1, max_length=500)
    tool_event_id: str | None = Field(default=None, min_length=1, max_length=256)
    reason: str | None = Field(default=None, max_length=300)


class SleepWake(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_id: str = Field(min_length=1, max_length=256)
    session_id: str = Field(min_length=1, max_length=256)
    ticket: str = Field(pattern="^[0-9a-f]{32}$")


@router.post("/sleep/request", dependencies=[Depends(require_auth)])
def request_sleep(req: SleepRequest, request: Request):
    config = request.app.state.config
    if not config.sleep:
        raise HTTPException(status_code=409, detail="sleep disabled")
    registry.get(req.agent_id)
    with psycopg.connect(config.database_url) as conn:
        try:
            ticket = sleep.request_sleep(
                conn,
                req.agent_id,
                _coerce_session_id(req.session_id),
                req.resume_intent,
                tool_event_id=req.tool_event_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ticket": ticket, "status": "after_turn"}


@router.post("/sleep/wake", dependencies=[Depends(require_auth)])
def sleep_wake(req: SleepWake, request: Request):
    # A pending wake can survive a daemon restart; do not require a live registry entry.
    config = request.app.state.config
    if not config.sleep:
        return {"status": "cancelled"}
    with psycopg.connect(config.database_url) as conn:
        status = sleep.claim_wake(
            conn,
            req.agent_id,
            _coerce_session_id(req.session_id),
            req.ticket,
            llm_timeout_s=config.llm_timeout_s,
        )
    return {"status": status}
