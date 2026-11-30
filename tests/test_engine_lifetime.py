"""Leftover llama-servers, taken ports, unknown flags and crash explanations."""

import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from stronghouse.__main__ import port_taken_message
from stronghouse.config import load_settings
from stronghouse.core.engine_problems import (
    diagnose_engine_log,
    is_leftover_engine,
    unsupported_flags,
)
from stronghouse.core.models import KvCacheType, LaunchPlan, OffloadStrategy
from stronghouse.services import processes
from stronghouse.services.engine import EngineController, EngineError, EngineState

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
HELP = (
    "-m, --model FNAME\n--host HOST\n--port PORT\n-c, --ctx-size N\n-ngl, --n-gpu-layers N\n--jinja"
)
# Runs as a process named "llama-server" that keeps its arguments, like the real one.
HELP_ANSWER = f'if [ "$1" = "--help" ]; then printf \'%s\\n\' "{HELP}"; exit 0; fi\n'
FAKE_SERVER = (
    "#!/bin/bash\n"
    + HELP_ANSWER
    + f"exec -a llama-server {sys.executable} -c 'import time; time.sleep(60)' \"$@\"\n"
)


def plan(**changes) -> LaunchPlan:
    values = dict(
        strategy=OffloadStrategy.FULL_GPU,
        n_gpu_layers=42,
        n_cpu_moe=0,
        context_size=8192,
        kv_cache_type=KvCacheType.F16,
        estimated_gpu_bytes=0,
        estimated_cpu_bytes=0,
    )
    values.update(changes)
    return LaunchPlan(**values)


def fake_server(tmp_path: Path) -> Path:
    path = tmp_path / "llama-server"
    path.write_text(FAKE_SERVER)
    path.chmod(0o755)
    return path


def free_port() -> int:
    return processes.free_port("127.0.0.1")


def controller(tmp_path: Path, port: int) -> EngineController:
    return EngineController(
        str(fake_server(tmp_path)),
        "127.0.0.1",
        port,
        log_path=tmp_path / "engine.log",
        pid_path=tmp_path / "engine.pid",
    )


def wait_gone(process: subprocess.Popen) -> None:
    process.wait(timeout=10)


# ---------- reading the log and the help text ----------


def test_port_bind_failure_is_explained():
    log = ["main: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8766"]
    assert "port was taken" in diagnose_engine_log(log)


def test_unknown_flag_is_named():
    assert "--foo" in diagnose_engine_log(["error: invalid argument: --foo"])


def test_vulkan_out_of_memory_is_explained():
    log = [
        "ggml_vulkan: Device memory allocation of size 123 failed.",
        "vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
    ]
    assert "out of GPU memory" in diagnose_engine_log(log)


def test_unknown_architecture_is_named():
    log = ["llama_model_load: error loading model: unknown model architecture: 'qwen9'"]
    assert "'qwen9'" in diagnose_engine_log(log)


def test_clean_log_has_no_problem():
    assert diagnose_engine_log(["main: server is listening on http://127.0.0.1:8766"]) is None


def test_unsupported_flags_are_found_from_help():
    command = ["--model", "m.gguf", "-ngl", "42", "--n-cpu-moe", "3", "--flash-attn=on"]
    assert unsupported_flags(command, HELP) == ["--n-cpu-moe", "--flash-attn"]


def test_flag_check_trusts_only_real_help_text():
    assert unsupported_flags(["--anything"], "llama-server: command not found") == []


def test_negative_values_are_not_flags():
    assert unsupported_flags(["--n-gpu-layers", "-1"], HELP + "\n--n-gpu-layers") == []


def test_leftover_needs_the_same_host_and_port():
    command = ["/usr/local/bin/llama-server", "--host", "127.0.0.1", "--port", "8766"]
    assert is_leftover_engine(command, "llama-server", "127.0.0.1", 8766)
    assert not is_leftover_engine(command, "llama-server", "127.0.0.1", 9000)
    assert not is_leftover_engine(["python", "--port", "8766"], "llama-server", "127.0.0.1", 8766)


# ---------- processes and ports ----------


@linux_only
def test_listening_pids_finds_this_process():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert processes.os.getpid() in processes.listening_pids(port)
        assert not processes.port_is_free("127.0.0.1", port)


def test_zombie_counts_as_gone(tmp_path: Path):
    (tmp_path / "7").mkdir()
    (tmp_path / "7" / "stat").write_text("7 (llama-server) Z 1 7 7")
    assert not processes.is_alive(7, proc=tmp_path)
    (tmp_path / "7" / "stat").write_text("7 (llama server) S 1 7 7")
    assert processes.is_alive(7, proc=tmp_path)


@linux_only
def test_app_port_message_names_the_holder(tmp_path: Path):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        settings = load_settings(
            {"STRONGHOUSE_DATA_DIR": str(tmp_path), "STRONGHOUSE_PORT": str(port)}
        )
        message = port_taken_message(settings)
    assert f"port {port} is already in use" in message
    assert f"process {processes.os.getpid()}" in message


@linux_only
def test_child_stops_when_the_app_dies(tmp_path: Path):
    parent = textwrap.dedent(f"""\
        import subprocess, sys
        sys.path.insert(0, {str(Path(__file__).parents[1] / "src")!r})
        from stronghouse.services.processes import die_with_parent
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 preexec_fn=die_with_parent())
        print(child.pid, flush=True)
    """)  # the parent exits at once, as if it were killed
    result = subprocess.run([sys.executable, "-c", parent], capture_output=True, text=True)
    child = int(result.stdout.strip())
    deadline = time.monotonic() + 5
    while processes.is_alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not processes.is_alive(child)


# ---------- the engine controller ----------


@linux_only
def test_leftover_llama_server_is_stopped(tmp_path: Path):
    port = free_port()
    leftover = subprocess.Popen(
        [
            str(fake_server(tmp_path)),
            "--model",
            "m.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )
    time.sleep(0.3)  # let bash exec into "llama-server"
    engine = controller(tmp_path, port)
    assert engine.stop_leftovers() == [leftover.pid]
    wait_gone(leftover)


@linux_only
def test_other_programs_are_never_stopped(tmp_path: Path):
    port = free_port()
    other = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(60)",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )
    try:
        assert controller(tmp_path, port).stop_leftovers() == []
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


@linux_only
def test_taken_port_falls_back_to_a_free_one(tmp_path: Path):
    with socket.socket() as squatter:
        squatter.bind(("127.0.0.1", 0))
        squatter.listen()
        taken = squatter.getsockname()[1]
        engine = controller(tmp_path, taken)
        try:
            status = engine.start(Path("m.gguf"), plan())
            port = int(status.command[status.command.index("--port") + 1])
            assert port != taken
            assert engine.base_url.endswith(f":{port}")
            assert (tmp_path / "engine.pid").exists()
        finally:
            engine.stop()
    assert not (tmp_path / "engine.pid").exists()


@linux_only
def test_flag_this_build_does_not_know_is_a_clear_error(tmp_path: Path):
    engine = controller(tmp_path, free_port())
    with pytest.raises(EngineError, match="does not accept --n-cpu-moe"):
        engine.start(Path("m.gguf"), plan(n_cpu_moe=4))
    assert engine.status().state is EngineState.STOPPED


@linux_only
def test_crash_status_carries_the_reason(tmp_path: Path):
    script = tmp_path / "llama-server"
    script.write_text(
        "#!/bin/bash\n"
        + HELP_ANSWER
        + 'echo "couldn\'t bind HTTP server socket, hostname: 127.0.0.1, port: 8766"; exit 1\n'
    )
    script.chmod(0o755)
    engine = EngineController(str(script), "127.0.0.1", free_port(), tmp_path / "engine.log")
    engine.start(Path("m.gguf"), plan())
    deadline = time.monotonic() + 5
    while engine.status().state is not EngineState.CRASHED and time.monotonic() < deadline:
        time.sleep(0.05)
    status = engine.status()
    assert status.state is EngineState.CRASHED
    assert "port was taken" in status.problem
