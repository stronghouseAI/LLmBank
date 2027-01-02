"""`shai remote`: run the phone remote until Ctrl+C."""

from __future__ import annotations

import logging

import uvicorn

from stronghouse.api.remote_app import create_remote_app
from stronghouse.config import SHUTDOWN_GRACE_SECONDS, Settings
from stronghouse.services.remote_token import load_or_create_token


def serve_remote(settings: Settings, new_token: bool = False) -> None:
    token = load_or_create_token(settings.remote_token_path, new=new_token)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(startup_message(settings, token), flush=True)
    uvicorn.run(
        create_remote_app(settings, token),
        host=settings.remote_host,
        port=settings.remote_port,
        log_level="warning",
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )


def startup_message(settings: Settings, token: str) -> str:
    return "\n".join(
        [
            f"StronghouseAI remote on http://{settings.remote_host}:{settings.remote_port}",
            f"Sign-in token: {token}",
            f"Terminal tab connects to: ssh {settings.remote_ssh_target}",
            f"For your phone (Tailscale): tailscale serve --bg {settings.remote_port}",
        ]
    )
