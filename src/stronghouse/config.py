"""Application settings: the single source of truth for paths, ports and tunables.

Every value can be overridden with an environment variable prefixed STRONGHOUSE_
(for example STRONGHOUSE_ARCHIVE_DIR=/run/media/me/ext/models). Nothing else in
the codebase reads environment variables directly, except the optional
Hugging Face token (HF_TOKEN), which is a standard name other tools share.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from stronghouse.core.models import GpuBackend, MemorySpeedOverrides

ENV_PREFIX = "STRONGHOUSE_"
_DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "stronghouse"
# Folders `shai read` searches, separated by ":" like PATH (STRONGHOUSE_READ_DIRS).
_DEFAULT_READ_DIRS = "~/Desktop:~/Documents"
# The Markdown books that `shai bookcheck` looks through (STRONGHOUSE_BOOKS_DIR).
_DEFAULT_BOOKS_DIR = "~/Documents/ingest"
# Books that tools/convert_book.py made from their PDFs (STRONGHOUSE_CONVERTED_BOOKS_DIR).
_DEFAULT_CONVERTED_BOOKS_DIR = "~/Documents/books-converted"
# Books per book check (STRONGHOUSE_BOOKCHECK_BOOKS).
DEFAULT_BOOKS_PER_CHECK = 5
GB = 1_000_000_000
# Read speeds for speed estimates (STRONGHOUSE_GPU_GBPS / _RAM_GBPS / _DISK_GBPS) are
# optional; unset, core/machine_profile.py picks them for the detected hardware.
# STRONGHOUSE_GPU_BACKEND: "auto" asks llama-server which backend it was built with.
_AUTO = "auto"
_OFF_WORDS = ("0", "false", "no", "off")
# app.log is rotated at this size, keeping this many old files (app.log.1, app.log.2).
LOG_FILE_MAX_BYTES = 5_000_000
LOG_FILE_BACKUPS = 2
# The Logs page reads at most this much from the end of a log file.
LOG_READ_MAX_BYTES = 2_000_000
# On Ctrl+C or `kill`, open connections (a streaming chat, a browser tab) get this long
# to finish before the app quits anyway, so a stop never hangs with the port held.
SHUTDOWN_GRACE_SECONDS = 5


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, built once at start-up and passed down explicitly."""

    data_dir: Path
    archive_dir: Path
    llama_server_path: str
    host: str
    port: int
    engine_port: int
    huggingface_url: str
    huggingface_token: str | None
    # llama-server flags added to every launch, e.g. "-b 4096 -ub 1024" (STRONGHOUSE_EXTRA_ARGS).
    extra_args: str = ""
    # Read speeds the person set; unset ones are picked per machine (core/machine_profile.py).
    speed_overrides: MemorySpeedOverrides = field(default_factory=MemorySpeedOverrides)
    # cuda, vulkan, rocm or cpu (STRONGHOUSE_GPU_BACKEND); None asks llama-server.
    gpu_backend: GpuBackend | None = None
    # Finished background jobs are written here as Markdown files.
    jobs_dir: Path | None = None
    # Show a desktop notification (notify-send) when a background job finishes.
    notify: bool = True
    # `shai read` looks for Markdown files under these folders, and in jobs_output_dir.
    read_dirs: tuple[Path, ...] = ()
    # `shai bookcheck` reads the books here and never writes to it.
    books_dir: Path = Path(_DEFAULT_BOOKS_DIR)
    # A book here is read instead of an older copy with the same title anywhere else.
    converted_books_dir: Path | None = None
    books_per_check: int = DEFAULT_BOOKS_PER_CHECK
    # Start in private mode every time (STRONGHOUSE_PRIVATE), whatever was chosen last.
    private: bool = False

    # The phone remote (`shai remote`). It listens on this computer only; reach it
    # from a phone through `tailscale serve` (ADR 0026).
    remote_host: str = "127.0.0.1"
    remote_port: int = 8770
    # Where the remote's Terminal tab connects with ssh: "host" or "user@host".
    remote_ssh_target: str = "localhost"
    remote_ssh_port: int = 22

    @property
    def projects_dir(self) -> Path:
        """One folder of Markdown notes per project, for `shai chat --project`."""
        return self.data_dir / "projects"

    @property
    def last_answer_path(self) -> Path:
        """The latest `shai chat` / `shai ask` reply, for the phone remote to hand over."""
        return self.data_dir / "last-answer.md"

    @property
    def remote_token_path(self) -> Path:
        """The secret the phone signs in with (owner-readable only)."""
        return self.data_dir / "remote.token"

    @property
    def jobs_output_dir(self) -> Path:
        return self.jobs_dir or self.data_dir / "jobs"

    @property
    def book_notes_dir(self) -> Path:
        """The only folder the book check can write to."""
        return self.data_dir / "book-notes"

    @property
    def jobs_database_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "library.sqlite3"

    @property
    def agents_database_path(self) -> Path:
        return self.data_dir / "agents.sqlite3"

    @property
    def app_log_path(self) -> Path:
        """Everything the app server logs (rotated, see LOG_FILE_MAX_BYTES)."""
        return self.data_dir / "app.log"

    @property
    def engine_log_path(self) -> Path:
        """llama-server output for the model loaded last."""
        return self.data_dir / "engine.log"

    @property
    def engine_pid_path(self) -> Path:
        """Process id of the running llama-server, so a crashed app's one can be stopped."""
        return self.data_dir / "engine.pid"

    @property
    def startup_log_path(self) -> Path:
        """Terminal output of the app when `shai` starts it in the background."""
        return self.data_dir / "server.log"

    @property
    def private_marker_path(self) -> Path:
        """Exists while private mode is on, so a restart keeps it on."""
        return self.data_dir / "private-mode"

    def log_path(self, file: str) -> Path:
        """The path of a log by its short name: "app", "engine" or "startup"."""
        paths = {
            "app": self.app_log_path,
            "engine": self.engine_log_path,
            "startup": self.startup_log_path,
        }
        return paths[file]


def load_settings(environ: dict[str, str] | None = None) -> Settings:
    """Build Settings from the environment, falling back to sensible defaults.

    Args:
        environ: mapping to read from; defaults to os.environ (injectable for tests).

    Raises:
        ValueError: if a numeric setting is not a valid integer.
    """
    env = dict(os.environ if environ is None else environ)

    def _get(name: str, default: str) -> str:
        return env.get(ENV_PREFIX + name, default)

    data_dir = Path(_get("DATA_DIR", str(_DEFAULT_DATA_DIR))).expanduser()
    return Settings(
        data_dir=data_dir,
        archive_dir=Path(_get("ARCHIVE_DIR", str(data_dir / "archive"))).expanduser(),
        llama_server_path=_get("LLAMA_SERVER", "llama-server"),
        host=_get("HOST", "127.0.0.1"),
        port=_parse_port(_get("PORT", "8765"), "PORT"),
        engine_port=_parse_port(_get("ENGINE_PORT", "8766"), "ENGINE_PORT"),
        huggingface_url=_get("HF_URL", "https://huggingface.co").rstrip("/"),
        huggingface_token=env.get("HF_TOKEN") or None,
        extra_args=_get("EXTRA_ARGS", ""),
        speed_overrides=MemorySpeedOverrides(
            gpu_bytes_per_second=_parse_speed(_get("GPU_GBPS", ""), "GPU_GBPS"),
            ram_bytes_per_second=_parse_speed(_get("RAM_GBPS", ""), "RAM_GBPS"),
            disk_bytes_per_second=_parse_speed(_get("DISK_GBPS", ""), "DISK_GBPS"),
        ),
        gpu_backend=_parse_backend(_get("GPU_BACKEND", _AUTO)),
        jobs_dir=Path(env[ENV_PREFIX + "JOBS_DIR"]).expanduser()
        if env.get(ENV_PREFIX + "JOBS_DIR")
        else None,
        remote_host=_get("REMOTE_HOST", "127.0.0.1"),
        remote_port=_parse_port(_get("REMOTE_PORT", "8770"), "REMOTE_PORT"),
        remote_ssh_target=_parse_ssh_target(_get("REMOTE_SSH", "localhost")),
        remote_ssh_port=_parse_port(_get("REMOTE_SSH_PORT", "22"), "REMOTE_SSH_PORT"),
        notify=_get("NOTIFY", "1").strip().lower() not in _OFF_WORDS,
        read_dirs=_parse_folders(_get("READ_DIRS", _DEFAULT_READ_DIRS)),
        converted_books_dir=Path(
            _get("CONVERTED_BOOKS_DIR", _DEFAULT_CONVERTED_BOOKS_DIR)
        ).expanduser(),
        books_dir=Path(_get("BOOKS_DIR", _DEFAULT_BOOKS_DIR)).expanduser(),
        books_per_check=_parse_count(
            _get("BOOKCHECK_BOOKS", str(DEFAULT_BOOKS_PER_CHECK)), "BOOKCHECK_BOOKS"
        ),
        private=_get("PRIVATE", "0").strip().lower() not in ("", *_OFF_WORDS),
    )


def _parse_folders(raw: str) -> tuple[Path, ...]:
    return tuple(Path(part).expanduser() for part in raw.split(os.pathsep) if part.strip())


def _parse_backend(raw: str) -> GpuBackend | None:
    value = raw.strip().lower()
    if value in ("", _AUTO):
        return None
    try:
        return GpuBackend(value)
    except ValueError as error:
        choices = ", ".join([_AUTO, *(backend.value for backend in GpuBackend)])
        message = f"{ENV_PREFIX}GPU_BACKEND must be one of {choices}, got {raw!r}"
        raise ValueError(message) from error


def _parse_speed(raw: str, name: str) -> float | None:
    if not raw.strip():
        return None
    try:
        speed = float(raw)
    except ValueError as error:
        raise ValueError(f"{ENV_PREFIX}{name} must be a number in GB/s, got {raw!r}") from error
    if speed <= 0:
        raise ValueError(f"{ENV_PREFIX}{name} must be above 0, got {speed}")
    return speed * GB


def _parse_ssh_target(raw: str) -> str:
    target = raw.strip()
    # A leading "-" would be read by ssh as an option, not a host.
    if not target or target.startswith("-") or any(char.isspace() for char in target):
        raise ValueError(f"{ENV_PREFIX}REMOTE_SSH must be host or user@host, got {raw!r}")
    return target


def _parse_count(raw: str, name: str) -> int:
    if not raw.strip().isdecimal() or int(raw) < 1:
        raise ValueError(f"{ENV_PREFIX}{name} must be a whole number above 0, got {raw!r}")
    return int(raw)


def _parse_port(raw: str, name: str) -> int:
    try:
        port = int(raw)
    except ValueError as error:
        raise ValueError(f"{ENV_PREFIX}{name} must be a number, got {raw!r}") from error
    if not 1 <= port <= 65535:
        raise ValueError(f"{ENV_PREFIX}{name} must be between 1 and 65535, got {port}")
    return port
