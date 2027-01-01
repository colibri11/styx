"""Personal world context for compression and explicit operator corrections."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from styx.http import registry
from styx.http.auth import require_auth
from styx.providers.memory import _coerce_session_id
from styx.storage import world

router = APIRouter(prefix="/world", dependencies=[Depends(require_auth)])


class Agent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_id: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00]+$")


class Query(Agent):
    query: str = Field(min_length=1, max_length=4096, pattern=r"^[^\x00]+$")


class Context(Query):
    session_id: str | None = Field(default=None, max_length=512)


class Profile(Agent):
    files: dict[
        Literal["SOUL.md", "MEMORY.md", "USER.md"],
        Annotated[str, StringConstraints(min_length=1, max_length=65536, pattern=r"^[^\x00]+$")],
    ] = Field(min_length=1, max_length=3)


class Merge(Agent):
    operation: Literal["merge"]
    source_id: UUID
    target_id: UUID


class Split(Agent):
    operation: Literal["split"]
    source_id: UUID
    name: str = Field(min_length=2, max_length=96)
    memory_ids: list[UUID] = Field(min_length=1, max_length=64)


def _run(req, operation, **kwargs):
    core = registry.get(req.agent_id).core
    try:
        return core.agent_transaction("world_" + operation.__name__, operation, **kwargs)
    except ValueError as exc:
        raise HTTPException(
            status_code=409, detail="world request conflicts with current evidence"
        ) from exc


@router.post("/context")
def context(req: Context):
    return {
        "context": _run(req, world.checkpoint, session=_coerce_session_id(req.session_id), query=req.query)
    }


@router.post("/profile/import")
def import_profile(req: Profile):
    return {"files": _run(req, world.import_profile, files=req.files)}


@router.post("/objects")
def objects(req: Query):
    return _run(req, world.describe, query=req.query)


@router.post("/revise")
def revise(req: Merge | Split):
    return _run(req, world.revise, **req.model_dump(exclude={"agent_id", "operation"}))
