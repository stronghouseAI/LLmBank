"""The phone remote's web server: sign-in, a few model actions and an SSH terminal.

It runs apart from the main app (which has no sign-in and stays on 127.0.0.1) and
reaches it through the same client `shai` uses. Only the actions below are passed on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from importlib import resources

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnect

from stronghouse.api.errors import install_error_handlers
from stronghouse.cli.client import ApiClient, ApiError, connect
from stronghouse.config import Settings
from stronghouse.core.remote_access import LoginThrottle, same_origin, token_matches
from stronghouse.services.last_answer import read_last_answer
from stronghouse.services.terminal import TerminalSession, ssh_command

log = logging.getLogger(__name__)

COOKIE = "shai_remote"
COOKIE_SECONDS = 30 * 24 * 3600
MAX_TERMINALS = 4
# WebSocket close codes the page understands.
CLOSE_NOT_SIGNED_IN = 4401
CLOSE_BUSY = 4429
SECURITY_HEADERS = {
    # xterm.js positions text with inline styles; everything else must be our own file.
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}

# (start_if_needed) -> a client for the main app
Connector = Callable[[bool], ApiClient]
TerminalFactory = Callable[[], TerminalSession]


class LoginRequest(BaseModel):
    token: str = Field(max_length=200)


class LoadRequest(BaseModel):
    model_id: int
    context: int = Field(8192, gt=0, le=1_048_576)
    kv_cache_type: str = Field("f16", pattern="^(f16|q8_0)$")
    n_gpu_layers: int | None = Field(None, ge=0)
    n_cpu_moe: int | None = Field(None, ge=0)

    def plan_body(self) -> dict:
        return self.model_dump(exclude={"model_id"}, exclude_none=True)


def create_remote_app(
    settings: Settings,
    token: str,
    connector: Connector | None = None,
    terminal_factory: TerminalFactory | None = None,
) -> FastAPI:
    app = FastAPI(title="StronghouseAI remote", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token
    app.state.answer_path = settings.last_answer_path
    app.state.throttle = LoginThrottle()
    app.state.terminals = 0
    app.state.connect = connector or (lambda start: connect(settings, start_if_needed=start))
    app.state.open_terminal = terminal_factory or (
        lambda: TerminalSession(ssh_command(settings.remote_ssh_target, settings.remote_ssh_port))
    )
    install_error_handlers(app)
    app.add_exception_handler(ApiError, _app_error)
    app.add_exception_handler(httpx.HTTPError, _app_error)
    app.middleware("http")(_add_security_headers)
    app.add_middleware(GZipMiddleware, minimum_size=1000)  # phones on slow links
    app.include_router(public)
    app.include_router(private)
    app.add_api_websocket_route("/remote/terminal", terminal)
    static_dir = resources.files("stronghouse.ui") / "remote"
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="remote-ui")
    return app


async def _add_security_headers(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


async def _app_error(_request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(error)})


def _require_own_page(request: Request) -> None:
    if not same_origin(request.headers.get("origin"), request.headers.get("host")):
        raise HTTPException(403, "This request did not come from the remote's own page.")


def _require_signed_in(request: Request) -> None:
    if not token_matches(request.cookies.get(COOKIE), request.app.state.token):
        raise HTTPException(401, "Sign in first.")
    if request.method != "GET":
        _require_own_page(request)


public = APIRouter(prefix="/remote/api")
private = APIRouter(prefix="/remote/api", dependencies=[Depends(_require_signed_in)])


@public.post("/login")
def login(body: LoginRequest, request: Request, response: Response) -> dict:
    _require_own_page(request)
    throttle, now = request.app.state.throttle, time.monotonic()
    if throttle.is_locked(now):
        raise HTTPException(429, "Too many wrong tokens. Wait a minute and try again.")
    ok = token_matches(body.token.strip(), request.app.state.token)
    throttle.record(ok, now)
    if not ok:
        log.warning("remote sign-in refused: wrong token")
        raise HTTPException(401, "Wrong token.")
    log.info("remote sign-in")
    response.set_cookie(
        COOKIE,
        request.app.state.token,
        max_age=COOKIE_SECONDS,
        httponly=True,
        samesite="strict",
        secure=request.headers.get("origin", "").startswith("https://"),
    )
    return {"ok": True}


@private.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE)
    return {"ok": True}


@private.get("/state")
def state(request: Request) -> dict:
    """Everything the home screen shows. Never starts the app, so `shai stop` sticks."""
    try:
        api = request.app.state.connect(False)
        return {
            "app_running": True,
            "engine": api.get("/engine"),
            "hardware": api.get("/hardware"),
            "models": api.get("/library"),
        }
    except (ApiError, httpx.HTTPError) as error:
        return {"app_running": False, "detail": str(error)}


@private.get("/answer")
def answer(request: Request) -> dict:
    return {"text": read_last_answer(request.app.state.answer_path)}


@private.post("/wake")
def wake(request: Request) -> dict:
    request.app.state.connect(True)
    return {"ok": True}


@private.post("/plan")
def plan(body: LoadRequest, request: Request) -> dict:
    api = request.app.state.connect(True)
    return api.post(f"/library/{body.model_id}/plan", body.plan_body())


@private.post("/load")
def load(body: LoadRequest, request: Request) -> dict:
    api = request.app.state.connect(True)
    log.info("remote load model", extra={"model_id": body.model_id})
    return api.post("/engine/start", {**body.plan_body(), "model_id": body.model_id})


@private.post("/unload")
def unload(request: Request) -> dict:
    log.info("remote unload model")
    return request.app.state.connect(True).post("/engine/stop")


@private.post("/bench")
def bench(request: Request) -> dict:
    return request.app.state.connect(True).post("/engine/benchmark")


@private.post("/rescan")
def rescan(request: Request) -> dict:
    return request.app.state.connect(True).post("/library/rescan")


async def terminal(socket: WebSocket) -> None:
    """Carry one SSH session: JSON {"input"} / {"resize"} in, raw bytes out."""
    app = socket.app
    signed_in = token_matches(socket.cookies.get(COOKIE), app.state.token)
    if not (signed_in and same_origin(socket.headers.get("origin"), socket.headers.get("host"))):
        await socket.close(CLOSE_NOT_SIGNED_IN)
        return
    await socket.accept()
    if app.state.terminals >= MAX_TERMINALS:
        await socket.close(CLOSE_BUSY)
        return
    app.state.terminals += 1
    try:
        await _run_terminal(socket, app.state.open_terminal)
    finally:
        app.state.terminals -= 1


async def _run_terminal(socket: WebSocket, open_terminal: TerminalFactory) -> None:
    try:
        session = open_terminal()
    except OSError as error:
        log.warning("terminal did not start: %s", error)
        await socket.send_bytes(f"Could not start ssh: {error}\r\n".encode())
        await socket.close()
        return
    log.info("terminal opened")
    output = asyncio.create_task(_send_output(socket, session))
    keys = asyncio.create_task(_read_keys(socket, session))
    try:
        await asyncio.wait({output, keys}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        keys.cancel()
        await asyncio.to_thread(session.stop)
        await asyncio.gather(output, keys, return_exceptions=True)
        session.close()
        log.info("terminal closed")


async def _send_output(socket: WebSocket, session: TerminalSession) -> None:
    while data := await asyncio.to_thread(session.read):
        await socket.send_bytes(data)
    await socket.close()


async def _read_keys(socket: WebSocket, session: TerminalSession) -> None:
    try:
        while True:
            message = json.loads(await socket.receive_text())
            if "input" in message:
                await asyncio.to_thread(session.write, str(message["input"]).encode())
            elif "resize" in message:
                columns, rows = message["resize"]
                session.resize(int(columns), int(rows))
    except WebSocketDisconnect:
        return
    except (ValueError, TypeError, KeyError, OSError) as error:
        log.warning("terminal input refused: %s", type(error).__name__)
