"""One SSH session on a pseudo-terminal, for the phone remote's Terminal tab.

ssh does the authentication (password or key), exactly as from a laptop. The remote
only carries keystrokes and screen output.
"""

from __future__ import annotations

import fcntl
import logging
import os
import pty
import struct
import subprocess
import termios

log = logging.getLogger(__name__)

READ_BYTES = 4096
STOP_TIMEOUT_SECONDS = 3
MAX_SIZE = 500
# Run tmux when it is there, so a locked phone or lost signal does not kill the work.
REMOTE_COMMAND = (
    "command -v tmux >/dev/null 2>&1 && exec tmux new-session -A -s phone; exec $SHELL -l"
)


def ssh_command(target: str, port: int) -> list[str]:
    return [
        "ssh",
        "-tt",
        "-p",
        str(port),
        "-o",
        "ServerAliveInterval=30",
        "--",
        target,
        REMOTE_COMMAND,
    ]


class TerminalSession:
    """A program attached to its own terminal. read() blocks; run it in a thread."""

    def __init__(self, command: list[str]) -> None:
        self._master, slave = pty.openpty()
        env = {**os.environ, "TERM": "xterm-256color"}
        try:
            # setsid --ctty gives ssh a controlling terminal, which it needs to ask
            # for a password and to hear about window size changes.
            self._process = subprocess.Popen(
                ["setsid", "--ctty", *command],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
            )
        except OSError:
            os.close(self._master)
            raise
        finally:
            os.close(slave)
        self._closed = False

    def read(self) -> bytes:
        """The next chunk of output, or b"" once the program has ended."""
        try:
            return os.read(self._master, READ_BYTES)
        except OSError:  # Linux reports a closed terminal as EIO
            return b""

    def write(self, data: bytes) -> None:
        while data:
            data = data[os.write(self._master, data) :]

    def resize(self, columns: int, rows: int) -> None:
        columns = max(1, min(columns, MAX_SIZE))
        rows = max(1, min(rows, MAX_SIZE))
        fcntl.ioctl(self._master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))

    def stop(self) -> None:
        """End the program; a read() blocked in another thread then returns b""."""
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                log.warning("terminal did not stop, killing it")
                self._process.kill()
                self._process.wait()

    def close(self) -> None:
        """Free the terminal. Call only after the last read() has returned."""
        if not self._closed:
            self._closed = True
            os.close(self._master)
