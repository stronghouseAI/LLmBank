"""The phone remote's sign-in token, kept in a file only its owner can read."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

TOKEN_BYTES = 18  # 24 characters: short enough to type on a phone once


def load_or_create_token(path: Path, new: bool = False) -> str:
    """The saved token, or a fresh one if there is none or `new` is set."""
    if not new and path.exists():
        saved = path.read_text(encoding="utf-8").strip()
        if saved:
            path.chmod(0o600)
            return saved
    token = secrets.token_urlsafe(TOKEN_BYTES)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token + "\n")
    return token
