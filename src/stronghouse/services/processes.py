"""Find, stop and tie child processes to the app, and find free TCP ports (Linux).

Reads /proc directly, so no extra packages are needed. Only processes this user
owns are visible in detail, which is also the only kind the app may stop.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)
PROC = Path("/proc")
_TCP_TABLES = ("net/tcp", "net/tcp6")
_TCP_LISTEN = "0A"
_PR_SET_PDEATHSIG = 1
_POLL_SECONDS = 0.1
_SCOPE_COMMAND = ("systemd-run", "--user", "--scope", "--quiet", "--collect", "--")
_SCOPE_CHECK_TIMEOUT_SECONDS = 5
# How readily Linux picks the engine when memory runs out (0 to 1000; desktop apps get
# about 200). GPU memory is not counted against a process, so without this Linux may
# close a browser instead, which frees too little.
_ENGINE_OOM_SCORE = "800"


def command_line(pid: int, proc: Path = PROC) -> list[str]:
    """A process's argv, or [] if it is gone or not readable."""
    try:
        raw = (proc / str(pid) / "cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def all_pids(proc: Path = PROC) -> list[int]:
    """Every process id currently in /proc."""
    try:
        return [int(entry.name) for entry in proc.iterdir() if entry.name.isdigit()]
    except OSError:
        return []


def listening_pids(port: int, proc: Path = PROC) -> set[int]:
    """Processes (of this user) with a TCP socket listening on this port."""
    inodes = _listening_inodes(port, proc)
    if not inodes:
        return set()
    return {pid for pid in all_pids(proc) if inodes & _socket_links(pid, proc)}


def is_alive(pid: int, proc: Path = PROC) -> bool:
    """True while the process exists and is not a zombie waiting to be reaped."""
    try:
        stat = (proc / str(pid) / "stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def end_process(pid: int, timeout: float) -> None:
    """Ask a process to stop (SIGTERM); kill it if it is still there after timeout."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        log.warning("not allowed to stop this process", extra={"pid": pid})
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_alive(pid):
            return
        time.sleep(_POLL_SECONDS)
    log.warning("process did not stop in time; killing it", extra={"pid": pid})
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return


def port_is_free(host: str, port: int) -> bool:
    """Whether this host and port can be listened on right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def free_port(host: str) -> int:
    """A port the system says is free on this host now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def in_own_scope(command: list[str]) -> list[str]:
    """The command, wrapped so systemd tracks it apart from the terminal it came from.

    When Linux kills one process for memory, systemd ends everything in the same scope,
    and a terminal tab is one scope: the shell, the app and the engine would all go.
    systemd-run replaces itself with the command, so the process id stays the same.
    Returns the command unchanged where systemd cannot do this.
    """
    if shutil.which(command[0]) is None or not _scopes_work():
        return command
    return [*_SCOPE_COMMAND, *command]


@lru_cache(maxsize=1)
def _scopes_work() -> bool:
    try:
        subprocess.run(
            [*_SCOPE_COMMAND, "true"],
            check=True,
            capture_output=True,
            timeout=_SCOPE_CHECK_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        log.info("no systemd user scopes here", extra={"error": str(error)})
        return False
    return True


def prepare_engine_process() -> Callable[[], None] | None:
    """A Popen preexec_fn for the engine: stop with the app, and go first when memory is out."""
    tie = die_with_parent()
    if tie is None:
        return None

    def _prepare() -> None:
        tie()
        try:
            with open("/proc/self/oom_score_adj", "w") as score:
                score.write(_ENGINE_OOM_SCORE)
        except OSError:
            pass  # only a preference; the engine still runs without it

    return _prepare


def die_with_parent() -> Callable[[], None] | None:
    """A Popen preexec_fn that stops the child (SIGTERM) when the app process dies.

    Covers the cases the app cannot clean up after itself: a crash, `kill -9`, or a
    closed terminal. Linux only; None elsewhere. The child is tied to the thread that
    starts it, so call Popen from a thread that lives as long as the app.
    """
    if not sys.platform.startswith("linux"):
        return None
    parent = os.getpid()

    def _tie() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
        if os.getppid() != parent:  # the app died before prctl took effect
            os._exit(1)

    return _tie


def _socket_links(pid: int, proc: Path) -> set[str]:
    try:
        fds = list((proc / str(pid) / "fd").iterdir())
    except OSError:
        return set()  # gone, or another user's process
    links: set[str] = set()
    for fd in fds:
        try:
            links.add(os.readlink(fd))
        except OSError:
            continue  # closed while we looked
    return links


def _listening_inodes(port: int, proc: Path) -> set[str]:
    wanted = f"{port:04X}"
    inodes: set[str] = set()
    for table in _TCP_TABLES:
        try:
            rows = (proc / table).read_text().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) > 9 and fields[3] == _TCP_LISTEN and fields[1].endswith(":" + wanted):
                inodes.add(f"socket:[{fields[9]}]")
    return inodes
