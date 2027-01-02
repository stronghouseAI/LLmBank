"""Start, stop and talk to one llama-server process (the inference engine).

StronghouseAI does not do inference itself; llama.cpp does. See
docs/adr/0001-wrap-llama-cpp.md for why.
"""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import httpx

from stronghouse.core.agents import ModelTurn, ToolCall
from stronghouse.core.engine_problems import (
    diagnose_engine_log,
    diagnose_exit,
    is_engine_command,
    is_leftover_engine,
    unsupported_flags,
)
from stronghouse.core.launch_args import build_server_args
from stronghouse.core.models import LaunchPlan
from stronghouse.core.text_tool_calls import (
    as_text_conversation,
    find_text_tool_calls,
    template_supports_tools,
)
from stronghouse.services import processes

log = logging.getLogger(__name__)

VERSION_TIMEOUT_SECONDS = 10
# Starting each GPU backend to list devices can take a few seconds on first run.
LIST_DEVICES_TIMEOUT_SECONDS = 20
HELP_TIMEOUT_SECONDS = 20
STOP_TIMEOUT_SECONDS = 15
LOG_TAIL_LINES = 40
BENCHMARK_PROMPT = "Write a short paragraph explaining how a mixture-of-experts model works."
BENCHMARK_TOKENS = 128
WRITE_TEXT_TEMPERATURE = 0.2  # notes and summaries should stick to the text
# How llama-server marks the error for a request longer than the context.
CONTEXT_FULL_TYPE = "exceed_context_size_error"


class EngineState(StrEnum):
    STOPPED = "stopped"
    LOADING = "loading"
    READY = "ready"
    CRASHED = "crashed"


class EngineError(RuntimeError):
    """The engine is not running, not ready, or could not be started."""


class ContextFullError(EngineError):
    """The request is longer than the loaded model's context."""


@dataclass(frozen=True)
class EngineStatus:
    state: EngineState
    model_path: str | None
    plan: LaunchPlan | None
    command: list[str]
    log_tail: list[str]
    # Why the engine stopped, in plain words, when the log says (crashed only).
    problem: str | None = None


@dataclass(frozen=True)
class EngineActivity:
    """Whether the engine is answering someone, and the ids of the latest requests."""

    busy: bool
    requests: tuple[int, ...]


@dataclass(frozen=True)
class BenchmarkResult:
    prompt_tokens_per_second: float
    generated_tokens_per_second: float
    generated_tokens: int


class EngineController:
    def __init__(
        self,
        executable: str,
        host: str,
        port: int,
        log_path: Path,
        http: httpx.Client | None = None,
        pid_path: Path | None = None,
    ) -> None:
        self._executable = executable
        self._host = host
        # The configured port; _port is the one in use, which differs if it was taken.
        self._preferred_port = port
        self._port = port
        self._log_path = log_path
        self._pid_path = pid_path
        self._http = http or httpx.Client(timeout=httpx.Timeout(10.0, read=600.0))
        self._process: subprocess.Popen[bytes] | None = None
        self._model_path: str | None = None
        self._plan: LaunchPlan | None = None
        self._command: list[str] = []
        self._lock = threading.Lock()
        self._cached_version: str | None = None
        self._cached_devices: str | None = None
        self._cached_help: str | None = None
        # llama-server is started from this one long-lived thread, because Linux ties
        # "stop when the parent dies" to the starting thread, not the whole app.
        self._spawner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine-start")

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self._port}"

    def version(self) -> str | None:
        """llama-server's version line, or None if it is not installed."""
        if self._cached_version is None:
            try:
                result = subprocess.run(
                    [self._executable, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=VERSION_TIMEOUT_SECONDS,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            lines = (result.stdout + result.stderr).strip().splitlines()
            version_lines = [line for line in lines if "version" in line.lower()]
            self._cached_version = (version_lines or lines or [""])[0].strip() or None
        return self._cached_version

    def list_devices(self) -> str | None:
        """`llama-server --list-devices` output (which GPUs and backend it can use).

        Asked once and then remembered, because the build does not change while the
        app runs. Returns None if llama-server is missing or does not know the flag.
        """
        if self._cached_devices is None:
            try:
                result = subprocess.run(
                    [self._executable, "--list-devices"],
                    capture_output=True,
                    text=True,
                    timeout=LIST_DEVICES_TIMEOUT_SECONDS,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            if result.returncode != 0:
                log.info("llama-server --list-devices failed", extra={"code": result.returncode})
                return None
            self._cached_devices = result.stdout + result.stderr
        return self._cached_devices

    def help_text(self) -> str | None:
        """`llama-server --help` output (the flags this build accepts), remembered."""
        if self._cached_help is None:
            try:
                result = subprocess.run(
                    [self._executable, "--help"],
                    capture_output=True,
                    text=True,
                    timeout=HELP_TIMEOUT_SECONDS,
                )
            except (OSError, subprocess.SubprocessError):
                return None
            self._cached_help = result.stdout + result.stderr
        return self._cached_help

    def start(self, model_path: Path, plan: LaunchPlan) -> EngineStatus:
        """Launch llama-server with the plan, replacing any running model.

        Leftover llama-servers from earlier runs are stopped first. If the engine port
        is still taken (by another program), a free port is used instead.
        Returns immediately; poll status() until READY. Large models take a while.

        Raises:
            EngineError: if the executable cannot be started, or this llama.cpp build
                does not accept one of the flags.
        """
        self.stop()
        self.stop_leftovers()
        port = self._pick_port()
        command = build_server_args(self._executable, model_path, plan, self._host, port)
        self._check_flags(command)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("starting engine", extra={"model": str(model_path), "command": command})
        with self._lock:
            try:
                self._process = self._spawner.submit(self._spawn, command).result()
            except OSError as error:
                raise EngineError(
                    f"Could not start {self._executable}. Is llama.cpp installed? ({error})"
                ) from error
            self._port = port
            self._model_path, self._plan, self._command = str(model_path), plan, command
            self._record_pid(self._process.pid)
        return self.status()

    def stop_leftovers(self) -> list[int]:
        """Stop llama-servers left behind by an earlier run of the app; return their pids.

        A leftover is one recorded in the pid file, holding the engine port, or started
        with this app's host and port. Only llama-server processes are ever stopped.
        """
        with self._lock:
            ours = self._process.pid if self._process else None
        suspects = set(self._recorded_pids()) | processes.listening_pids(self._preferred_port)
        leftovers = []
        for pid in processes.all_pids():
            if pid in (ours, os.getpid()):
                continue
            command = processes.command_line(pid)
            named = pid in suspects and is_engine_command(command, self._executable)
            if named or is_leftover_engine(
                command, self._executable, self._host, self._preferred_port
            ):
                leftovers.append(pid)
        for pid in leftovers:
            log.warning("stopping a leftover llama-server", extra={"pid": pid})
            processes.end_process(pid, STOP_TIMEOUT_SECONDS)
        if not ours:
            self._record_pid(None)
        return leftovers

    def stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            self._model_path, self._plan, self._command = None, None, []
        if process is None:
            return
        self._record_pid(None)
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            log.warning("engine did not stop in time; killing it")
            process.kill()
            process.wait()

    def status(self) -> EngineStatus:
        with self._lock:
            process = self._process
            snapshot = (self._model_path, self._plan, list(self._command))
        state = self._state(process)
        tail = self._log_tail()
        problem = None
        if state is EngineState.CRASHED and process is not None:
            problem = diagnose_exit(process.returncode) or diagnose_engine_log(tail)
        return EngineStatus(state, *snapshot, log_tail=tail, problem=problem)

    def benchmark(self) -> BenchmarkResult:
        """Generate a fixed number of tokens and report llama-server's own timings."""
        self._require_ready()
        response = self._http.post(
            f"{self.base_url}/completion",
            json={"prompt": BENCHMARK_PROMPT, "n_predict": BENCHMARK_TOKENS, "cache_prompt": False},
        )
        response.raise_for_status()
        timings = response.json().get("timings", {})
        return BenchmarkResult(
            prompt_tokens_per_second=round(timings.get("prompt_per_second", 0.0), 2),
            generated_tokens_per_second=round(timings.get("predicted_per_second", 0.0), 2),
            generated_tokens=timings.get("predicted_n", 0),
        )

    def complete_chat(
        self, messages: list[dict], tools: list[dict], temperature: float
    ) -> ModelTurn:
        """One non-streaming chat turn with tool definitions, for agents.

        A model whose template has no tool support gets the tools as text instead.

        Raises:
            ContextFullError: if the messages do not fit the context.
            EngineError: if no model is ready.
            httpx.HTTPError: if the engine fails mid-request.
        """
        if tools and not self._supports_tools():
            return self._complete_chat_in_text(messages, tools, temperature)
        payload: dict = {"messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
        choice = self._complete(payload)
        message = choice["message"]
        calls = [
            ToolCall(
                id=call.get("id") or f"call_{index}",
                name=call["function"]["name"],
                arguments=call["function"].get("arguments") or "{}",
            )
            for index, call in enumerate(message.get("tool_calls") or [])
        ]
        cut_off = choice.get("finish_reason") == "length"
        return ModelTurn(message.get("content") or "", calls, cut_off)

    def _complete_chat_in_text(
        self, messages: list[dict], tools: list[dict], temperature: float
    ) -> ModelTurn:
        names = tuple(tool["function"]["name"] for tool in tools)
        text_messages = as_text_conversation(messages, names)
        choice = self._complete({"messages": text_messages, "temperature": temperature})
        content = choice["message"].get("content") or ""
        calls = [
            ToolCall(call.id, call.name, call.arguments)
            for call in find_text_tool_calls(content, set(names))
        ]
        # The call itself is shown as an action, so it is not repeated as a message.
        return ModelTurn("" if calls else content, calls, choice.get("finish_reason") == "length")

    def _supports_tools(self) -> bool:
        """Whether the loaded model's template handles tools; yes if the engine does not say."""
        self._require_ready()
        try:
            response = self._http.get(f"{self.base_url}/props", timeout=10.0)
            template = response.json().get("chat_template") if response.is_success else None
        except (httpx.HTTPError, ValueError):
            return True
        return template_supports_tools(template) if template else True

    def write_text(self, prompt: str, max_tokens: int) -> str:
        """One plain answer without tools or thinking, for reading long texts in pieces.

        Raises: as complete_chat.
        """
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": WRITE_TEXT_TEMPERATURE,
            "max_tokens": max_tokens,
            # Thinking would use up max_tokens before the answer starts.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return self._complete(payload)["message"].get("content") or ""

    def _complete(self, payload: dict) -> dict:
        self._require_ready()
        response = self._http.post(f"{self.base_url}/v1/chat/completions", json=payload)
        if response.status_code == 400 and CONTEXT_FULL_TYPE in response.text:
            raise ContextFullError("The conversation no longer fits the model's context.")
        response.raise_for_status()
        return response.json()["choices"][0]

    def activity(self) -> EngineActivity:
        """What llama-server's slots are doing, whoever sent the requests.

        Raises:
            EngineError: if this build does not report it.
            httpx.HTTPError: if the engine does not answer.
        """
        response = self._http.get(f"{self.base_url}/slots", timeout=10.0)
        slots = response.json() if response.status_code == httpx.codes.OK else None
        if not isinstance(slots, list):
            raise EngineError("This llama-server does not report its activity.")
        return EngineActivity(
            busy=any(slot.get("is_processing") for slot in slots),
            requests=tuple(slot.get("id_task", -1) for slot in slots),
        )

    def render_prompt(self, payload: dict) -> str:
        """The exact text the model reads for this request, from llama-server's own
        chat template (its /apply-template endpoint). For `shai chat --debug`.

        Raises:
            EngineError: if no model is ready.
            httpx.HTTPError: if the engine refuses or fails.
        """
        self._require_ready()
        response = self._http.post(f"{self.base_url}/apply-template", json=payload)
        response.raise_for_status()
        return str(response.json().get("prompt", ""))

    def stream_chat(self, payload: dict) -> Iterator[bytes]:
        """Forward an OpenAI-style chat request and stream the raw SSE bytes back."""
        self._require_ready()
        with self._http.stream(
            "POST", f"{self.base_url}/v1/chat/completions", json={**payload, "stream": True}
        ) as response:
            response.raise_for_status()
            yield from response.iter_bytes()

    def _require_ready(self) -> None:
        status = self.status()
        if status.state is not EngineState.READY:
            raise EngineError(status.problem or "No model is loaded and ready yet.")

    def _state(self, process: subprocess.Popen[bytes] | None) -> EngineState:
        if process is None:
            return EngineState.STOPPED
        if process.poll() is not None:
            return EngineState.CRASHED
        try:
            health = self._http.get(f"{self.base_url}/health", timeout=2.0)
        except httpx.HTTPError:
            return EngineState.LOADING
        return EngineState.READY if health.status_code == httpx.codes.OK else EngineState.LOADING

    def _spawn(self, command: list[str]) -> subprocess.Popen[bytes]:
        with self._log_path.open("wb") as log_file:
            return subprocess.Popen(
                processes.in_own_scope(command),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                preexec_fn=processes.prepare_engine_process(),
            )

    def _pick_port(self) -> int:
        if processes.port_is_free(self._host, self._preferred_port):
            return self._preferred_port
        port = processes.free_port(self._host)
        log.warning(
            "engine port is taken; using another",
            extra={"wanted": self._preferred_port, "using": port},
        )
        return port

    def _check_flags(self, command: list[str]) -> None:
        unknown = unsupported_flags(command[1:], self.help_text() or "")
        if unknown:
            raise EngineError(
                f"This llama.cpp build does not accept {', '.join(unknown)}. Remove "
                "it from your extra flags, or update llama.cpp."
            )

    def _record_pid(self, pid: int | None) -> None:
        if self._pid_path is None:
            return
        if pid is None:
            self._pid_path.unlink(missing_ok=True)
            return
        self._pid_path.parent.mkdir(parents=True, exist_ok=True)
        self._pid_path.write_text(str(pid))

    def _recorded_pids(self) -> list[int]:
        if self._pid_path is None or not self._pid_path.exists():
            return []
        text = self._pid_path.read_text().strip()
        return [int(text)] if text.isdigit() else []

    def _log_tail(self) -> list[str]:
        if not self._log_path.exists():
            return []
        lines = self._log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-LOG_TAIL_LINES:]
