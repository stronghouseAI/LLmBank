"""HTTP API for private mode, and the checks other routes use to respect it."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from stronghouse.core.privacy import OFFLINE_REASON, PRIVATE_LIMITS, saved_work_reason

router = APIRouter(prefix="/api")


class PrivateBody(BaseModel):
    on: bool


@router.get("/private")
def get_private(request: Request) -> dict:
    return {"on": is_private(request), "limits": PRIVATE_LIMITS}


@router.put("/private")
def set_private(body: PrivateBody, request: Request) -> dict:
    request.app.state.services.private.set(body.on)
    return get_private(request)


def is_private(request: Request) -> bool:
    return request.app.state.services.private.on


def require_online(request: Request) -> None:
    """Refuse a request that would make shai contact the internet while private."""
    if is_private(request):
        raise HTTPException(409, OFFLINE_REASON)


def require_saving(request: Request, what: str) -> None:
    """Refuse to start work that is always written to disk while private."""
    if is_private(request):
        raise HTTPException(409, saved_work_reason(what))
