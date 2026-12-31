"""Built-in graphics that share the system's RAM (phil's office box, Radeon 780M). ADR 0021."""

import signal
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from stronghouse.core.engine_problems import diagnose_exit
from stronghouse.core.gpu_backend import combine_hardware, parse_engine_devices
from stronghouse.core.hub_filters import fit_limits
from stronghouse.core.launch_args import build_server_args, loads_whole_file
from stronghouse.core.machine_profile import machine_profile
from stronghouse.core.model_profiler import profile_model
from stronghouse.core.models import (
    GpuReading,
    GpuVendor,
    HardwareProfile,
    MemoryMode,
    ModelProfile,
    OffloadStrategy,
    PlanSettings,
)
from stronghouse.core.offload_planner import SHARED_RAM_HEADROOM_BYTES, gpu_reserve_bytes
from stronghouse.core.run_setup import forecast, plan_with_settings
from stronghouse.services import processes
from stronghouse.services.engine import EngineController, EngineError, EngineState
from stronghouse.services.gguf_reader import TensorInfo
from stronghouse.services.hardware_probe import read_amd_gpu
from tests.test_amd_gpus import write_card
from tests.test_api import client  # noqa: F401
from tests.test_engine_lifetime import FAKE_SERVER, free_port, linux_only, plan

GIB = 1024**3
MIB = 1024**2
GB = 1_000_000_000


def office_box(
    vram_gib: float = 4, ram_available_gib: float = 22, gtt_free_gib: float = 12
) -> HardwareProfile:
    """Radeon 780M through Vulkan. How much is set aside for graphics is a BIOS choice."""
    vram = int(vram_gib * GIB)
    listed = int((vram + 12 * GIB) / MIB)
    listing = (
        "Available devices:\n"
        f"  Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) ({listed} MiB, {listed} MiB free)\n"
    )
    card = GpuReading(GpuVendor.AMD, None, vram, vram, 12 * GIB, int(gtt_free_gib * GIB))
    return combine_hardware(
        card, parse_engine_devices(listing), 24 * GIB, int(ram_available_gib * GIB), 16
    )


def qwen4() -> ModelProfile:
    """Shaped like Qwen4-35B-A3B UD-IQ3_XXS: 26.8 GB, 11.5 GB of it the n-gram table."""
    return ModelProfile(
        architecture="qwen4exp",
        block_count=40,
        context_length=262144,
        expert_count=128,
        experts_used=8,
        expert_bytes_per_layer=[330 * MIB] * 40,
        dense_bytes_per_layer=[25 * MIB] * 40,
        output_bytes=200 * MIB,
        token_embedding_bytes=200 * MIB,
        kv_bytes_per_token_f16=40 * 4 * 128 * 2 * 2,
        lookup_table_bytes=int(11.5 * GB),
    )


def borrowed(launch, hardware) -> int:
    wanted = launch.estimated_gpu_bytes + gpu_reserve_bytes(hardware)
    return max(0, wanted - hardware.gpu_dedicated_free_bytes)


# ---------- spotting built-in graphics ----------


def test_engine_total_above_vram_means_shared_memory():
    hardware = office_box()
    assert hardware.gpu_shares_ram
    assert hardware.gpu_total_bytes == 16 * GIB
    assert hardware.gpu_dedicated_free_bytes == 4 * GIB


def test_free_gpu_memory_never_promises_ram_that_is_in_use():
    hardware = office_box(ram_available_gib=8)
    assert hardware.gpu_free_bytes == 4 * GIB + 8 * GIB - SHARED_RAM_HEADROOM_BYTES


def test_discrete_card_with_borrowable_ram_is_not_shared():
    card = GpuReading(GpuVendor.AMD, "RX 9060 XT", 16 * GIB, 15 * GIB, 16 * GIB, 16 * GIB)
    listing = "Available devices:\n  Vulkan0: AMD Radeon RX 9060 XT (16304 MiB, 15800 MiB free)\n"
    hardware = combine_hardware(card, parse_engine_devices(listing), 32 * GIB, 28 * GIB, 24)
    assert not hardware.gpu_shares_ram
    assert hardware.gpu_free_bytes == 15 * GIB


def test_discrete_card_is_picked_over_integrated_graphics_that_list_more_memory():
    listing = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (32000 MiB, 30000 MiB free)\n"
        "  Vulkan1: AMD Radeon RX 9060 XT (RADV GFX1200) (16304 MiB, 15800 MiB free)\n"
    )
    card = GpuReading(GpuVendor.AMD, "RX 9060 XT", 16 * GIB, 15 * GIB)
    hardware = combine_hardware(card, parse_engine_devices(listing), 64 * GIB, 60 * GIB, 24)
    assert hardware.gpu_device == "Vulkan1"
    assert not hardware.gpu_shares_ram


def test_borrowable_ram_is_read_from_the_driver(tmp_path: Path):
    write_card(tmp_path, "card0", "0x1002", "0x1900", 4 * GIB, 1 * GIB)
    (tmp_path / "card0" / "device" / "mem_info_gtt_total").write_text(f"{12 * GIB}\n")
    (tmp_path / "card0" / "device" / "mem_info_gtt_used").write_text(f"{2 * GIB}\n")
    reading = read_amd_gpu(tmp_path)
    assert (reading.borrowable_total_bytes, reading.borrowable_free_bytes) == (12 * GIB, 10 * GIB)


# ---------- planning ----------


def test_lookup_table_is_not_counted_as_output_weights():
    metadata = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 1}
    tensors = [
        TensorInfo("per_layer_token_embd.weight", 1000),
        TensorInfo("output.weight", 10),
        TensorInfo("token_embd.weight", 5),
    ]
    profile = profile_model(metadata, tensors)
    assert profile.lookup_table_bytes == 1000
    assert profile.output_bytes == 10
    assert profile.total_weight_bytes == 1015


@pytest.mark.parametrize("vram_gib", [0.5, 2, 4, 8])
def test_plain_load_of_qwen4_uses_the_gpu_and_leaves_ram_free(vram_gib):
    hardware = office_box(vram_gib)
    launch = plan_with_settings(qwen4(), hardware, PlanSettings())
    assert launch.strategy in (OffloadStrategy.FULL_GPU, OffloadStrategy.MOE_SPLIT)
    assert launch.memory_mode is MemoryMode.IN_MEMORY
    assert launch.estimated_on_disk_bytes == int(11.5 * GB)
    assert launch.blocked is None
    used = borrowed(launch, hardware) + launch.estimated_cpu_bytes
    assert used <= hardware.ram_available_bytes - SHARED_RAM_HEADROOM_BYTES


def test_shared_memory_command_keeps_the_file_mapped_and_caches_small():
    launch = plan_with_settings(qwen4(), office_box(), PlanSettings(extra_args="--parallel 2"))
    args = build_server_args("llama-server", Path("/m.gguf"), launch, "127.0.0.1", 8766)
    assert args[args.index("--load-mode") + 1] == "mmap"
    assert args[args.index("--lazy-mode") + 1] == "on"
    assert args[args.index("--cache-ram") + 1] == "512"
    assert args[-2:] == ["--parallel", "2"]  # the person's own flag still wins


def test_discrete_card_command_is_unchanged():
    card = HardwareProfile("GPU", 8 * GIB, 8 * GIB, 32 * GIB, 32 * GIB, 8)
    launch = plan_with_settings(qwen4(), card, PlanSettings())
    args = build_server_args("llama-server", Path("/m.gguf"), launch, "127.0.0.1", 8766)
    assert "--load-mode" not in args
    assert launch.estimated_on_disk_bytes == int(11.5 * GB)  # llama.cpp's own default


def test_small_lookup_table_on_a_discrete_card_counts_as_ram():
    card = HardwareProfile("GPU", 8 * GIB, 8 * GIB, 32 * GIB, 32 * GIB, 8)
    small = replace(qwen4(), lookup_table_bytes=2 * GIB)
    without = replace(qwen4(), lookup_table_bytes=0)
    with_table = plan_with_settings(small, card, PlanSettings())
    plain = plan_with_settings(without, card, PlanSettings())
    assert with_table.estimated_on_disk_bytes == 0
    assert with_table.estimated_cpu_bytes - plain.estimated_cpu_bytes == 2 * GIB


def test_little_free_ram_streams_and_is_not_blocked():
    launch = plan_with_settings(qwen4(), office_box(0.5, ram_available_gib=9), PlanSettings())
    assert launch.memory_mode is MemoryMode.STREAM_FROM_DISK
    assert launch.blocked is None


# ---------- manual settings ----------


def test_manual_split_reports_what_it_really_uses():
    settings = PlanSettings(n_gpu_layers=99, n_cpu_moe=12)
    launch = plan_with_settings(qwen4(), office_box(), settings)
    assert launch.strategy is OffloadStrategy.MOE_SPLIT
    assert launch.estimated_gpu_bytes > 28 * 330 * MIB
    assert launch.estimated_cpu_bytes >= 12 * 330 * MIB
    assert launch.blocked is None
    assert not any("Not even one layer" in note for note in launch.notes)


def test_manual_split_that_cannot_fit_is_blocked():
    settings = PlanSettings(n_gpu_layers=99, n_cpu_moe=0)
    launch = plan_with_settings(qwen4(), office_box(0.5, ram_available_gib=10), settings)
    assert "Linux would stop it" in launch.blocked


def test_turning_off_memory_mapping_counts_the_whole_file():
    launch = plan_with_settings(qwen4(), office_box(), PlanSettings(extra_args="--load-mode none"))
    assert launch.blocked


@pytest.mark.parametrize(
    ("args", "whole"),
    [
        ((), False),
        (("--load-mode", "mmap"), False),
        (("--load-mode", "none"), True),
        (("--load-mode=mlock",), True),
        (("--no-mmap",), True),
    ],
)
def test_loads_whole_file(args, whole):
    assert loads_whole_file(args) is whole


def test_blocked_plan_is_refused_before_the_engine_starts(client):  # noqa: F811
    test_client, services = client
    services.probe_hardware = lambda: office_box(0.5, ram_available_gib=1)
    entry_id = test_client.get("/api/library").json()[0]["id"]
    response = test_client.post("/api/engine/start", json={"model_id": entry_id, "n_gpu_layers": 9})
    assert response.status_code == 409
    assert "Linux would stop it" in response.json()["detail"]
    assert services.engine.started is None


# ---------- limits and speed ----------


def test_limits_count_shared_ram_once():
    gpu_limit, in_memory = fit_limits(office_box())
    assert gpu_limit <= in_memory < 24 * GIB  # 4 GB set aside + 24 GB RAM, less allowances


def test_speed_forecast_uses_ram_speed_and_skips_the_table():
    hardware = office_box()
    speeds = machine_profile(hardware).memory_speeds
    assert speeds.gpu_bytes_per_second == speeds.ram_bytes_per_second
    launch = plan_with_settings(qwen4(), hardware, PlanSettings())
    outlook = forecast(qwen4(), launch, hardware, "Qwen4-UD-IQ3_XXS.gguf", speeds)
    assert 9 < outlook.speed.tokens_per_second < 36  # phil measured 18


# ---------- when Linux does stop it ----------


def test_only_a_kill_is_explained_as_memory():
    assert "ran out of memory" in diagnose_exit(-signal.SIGKILL)
    assert diagnose_exit(1) is None
    assert diagnose_exit(None) is None


@pytest.fixture
def fake_systemd_run(tmp_path: Path, monkeypatch):
    """A systemd-run that notes it was used, then becomes the command, like the real one."""
    tool = tmp_path / "bin" / "systemd-run"
    tool.parent.mkdir()
    tool.write_text(
        f'#!/bin/bash\necho x >> {tmp_path}/scopes\nwhile [ "$1" != "--" ]; do shift; done\n'
        'shift\nexec "$@"\n'
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:/usr/bin:/bin")
    processes._scopes_work.cache_clear()
    yield tmp_path / "scopes"
    processes._scopes_work.cache_clear()


@linux_only
def test_killed_engine_runs_in_its_own_scope_and_says_why_it_stopped(
    tmp_path: Path, fake_systemd_run: Path
):
    server = tmp_path / "llama-server"
    server.write_text(FAKE_SERVER)
    server.chmod(0o755)
    engine = EngineController(str(server), "127.0.0.1", free_port(), tmp_path / "engine.log")
    engine.start(Path("m.gguf"), plan())
    pid = engine._process.pid
    deadline = time.monotonic() + 5
    while processes.command_line(pid)[:1] != ["llama-server"] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert processes.command_line(pid)[0] == "llama-server"  # same pid, so stop() still works
    assert fake_systemd_run.read_text().count("x") == 2  # the check, then the engine
    assert Path(f"/proc/{pid}/oom_score_adj").read_text().strip() == "800"

    processes.os.kill(pid, signal.SIGKILL)
    engine._process.wait(timeout=5)
    status = engine.status()
    assert status.state is EngineState.CRASHED
    assert "ran out of memory" in status.problem
    with pytest.raises(EngineError, match="ran out of memory"):
        engine.complete_chat([], [], 0.2)


def test_command_is_unchanged_without_systemd_scopes(monkeypatch):
    def refuse(command, **_kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(processes.subprocess, "run", refuse)
    processes._scopes_work.cache_clear()
    assert processes.in_own_scope(["true"]) == ["true"]
    processes._scopes_work.cache_clear()
