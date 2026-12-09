"""Credential-scoped model execution, independent of memory API credentials."""

from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from styx.host_model import HostModelBroker

router = APIRouter(prefix="/model/host")


class ClaimRequest(BaseModel):
    agent_id: str = Field(min_length=1, max_length=256)


class CompleteRequest(ClaimRequest):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    status: Literal["ok", "retry", "invalid"]
    text: str | None = Field(default=None, max_length=131072)


def _executor(request: Request, agent_id: str, token: str | None) -> HostModelBroker:
    broker = request.app.state.host_model_broker
    if broker is None or not broker.authorize(agent_id, token or ""):
        raise HTTPException(status_code=403, detail="host model executor not authorized")
    return broker


@router.post("/claim")
def claim(body: ClaimRequest, request: Request,
          x_styx_model_token: Annotated[str | None, Header()] = None) -> dict:
    broker = _executor(request, body.agent_id, x_styx_model_token)
    return {"request": broker.claim(body.agent_id)}


@router.post("/complete")
def complete(body: CompleteRequest, request: Request,
             x_styx_model_token: Annotated[str | None, Header()] = None) -> dict:
    broker = _executor(request, body.agent_id, x_styx_model_token)
    if not broker.complete(body.agent_id, body.request_id, body.status, body.text):
        raise HTTPException(status_code=409, detail="host model request no longer active")
    return {"accepted": True}
