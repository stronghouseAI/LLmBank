"""Explain why llama-server stopped, and spot flags a llama.cpp build does not know.

Pure functions over text (the engine log and `llama-server --help`), so the rules
can be tested without a GPU. The engine service calls them; the UI shows the result.
"""

from __future__ import annotations

import re
import signal
from collections.abc import Iterable
from pathlib import Path

# The first matching rule wins, so the specific ones come first.
_PROBLEMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"couldn't bind HTTP server socket|address already in use", re.IGNORECASE),
        "The engine's port was taken by another program, often a llama-server left over "
        "from an earlier run. Load the model again: the app now stops leftovers first "
        "and picks a free port if it has to.",
    ),
    (
        re.compile(r"(?:invalid|unknown) argument:\s*(\S+)", re.IGNORECASE),
        "This llama.cpp build does not accept the flag {0}. Remove it from your extra "
        "flags, or update llama.cpp.",
    ),
    (
        re.compile(r"unknown model architecture:\s*'?([\w.-]+)", re.IGNORECASE),
        "This llama.cpp build cannot run '{0}' models yet. Update llama.cpp and rebuild it.",
    ),
    (
        re.compile(
            r"failed to allocate|ErrorOutOfDeviceMemory|out of device memory|"
            r"cudaMalloc failed|unable to allocate",
            re.IGNORECASE,
        ),
        "Ran out of GPU memory. Try a smaller context, a q8_0 KV cache, or more experts "
        "on the CPU.",
    ),
    (
        re.compile(r"ErrorDeviceLost|device lost", re.IGNORECASE),
        "The graphics driver reset while loading (Vulkan device lost). Try fewer GPU "
        "layers or more experts on the CPU, then load again.",
    ),
    (
        re.compile(r"failed to load model|error loading model", re.IGNORECASE),
        "llama.cpp could not read the model file. It may be incomplete, or need a newer "
        "llama.cpp. The engine log below has the details.",
    ),
)
# Flags in `--help` look like "-ngl, --n-gpu-layers N"; values like "-1" are not flags.
_HELP_FLAG = re.compile(r"(?<![\w-])(--?[A-Za-z][\w-]*)")
_FLAG = re.compile(r"^--?[A-Za-z]")
# Real llama-server help always lists this; anything else is not help text to trust.
_HELP_SANITY_FLAG = "--model"


def diagnose_exit(return_code: int | None) -> str | None:
    """A plain-language reason when Linux killed the engine, which leaves nothing in its log."""
    if return_code != -signal.SIGKILL:
        return None
    return (
        "Linux stopped the engine, almost always because the computer ran out of memory. "
        "Close other programs, use a smaller context, or pick a smaller quantization."
    )


def diagnose_engine_log(lines: Iterable[str]) -> str | None:
    """A plain-language reason for a crash, from the end of the engine log, or None."""
    text = "\n".join(lines)
    for pattern, message in _PROBLEMS:
        match = pattern.search(text)
        if match:
            return message.format(*match.groups())
    return None


def unsupported_flags(args: Iterable[str], help_text: str) -> list[str]:
    """The flags in a llama-server command that its `--help` does not list.

    Returns [] when the help text does not look like llama-server help, so a build
    with odd output is never blocked by this check.
    """
    known = set(_HELP_FLAG.findall(help_text))
    if _HELP_SANITY_FLAG not in known:
        return []
    flags = (arg.split("=", 1)[0] for arg in args if _FLAG.match(arg))
    return list(dict.fromkeys(flag for flag in flags if flag not in known))


def is_engine_command(command: list[str], executable: str) -> bool:
    """Whether a process command line is llama-server (the configured one or any)."""
    if not command:
        return False
    name = Path(command[0]).name
    return name in {Path(executable).name, "llama-server"}


def is_leftover_engine(command: list[str], executable: str, host: str, port: int) -> bool:
    """Whether a process is a llama-server the app started on this host and port.

    The app always passes "--host H --port P", so a match is one of ours from an
    earlier run (or a crashed app) and is safe to stop.
    """
    if not is_engine_command(command, executable):
        return False
    return _flag_value(command, "--host") == host and _flag_value(command, "--port") == str(port)


def _flag_value(command: list[str], flag: str) -> str | None:
    for index, word in enumerate(command):
        if word == flag and index + 1 < len(command):
            return command[index + 1]
        if word.startswith(flag + "="):
            return word.split("=", 1)[1]
    return None
