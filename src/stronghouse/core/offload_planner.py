"""Decide how to split a model between GPU memory and system RAM.

This is the heart of StronghouseAI. For Mixture-of-Experts (MoE) models only a
few experts run per token, so the big expert weights can sit in system RAM while
the small always-used parts (attention, norms, shared layers, KV cache) stay on
the GPU. llama.cpp exposes this as `--n-cpu-moe N`: keep the expert weights of
the first N blocks on the CPU. See docs/adr/0002-offload-planner.md.

The same plan works for CUDA (NVIDIA), Vulkan and ROCm (AMD): --n-cpu-moe and
--n-gpu-layers mean the same thing on every backend. Only the memory each backend
keeps for itself differs (see GPU_RESERVE_BY_BACKEND).

All numbers here are estimates. The real usage also depends on the llama.cpp
build, driver version and batch size, which is why the app offers a speed test
after planning instead of trusting the plan blindly.
"""

from __future__ import annotations

from dataclasses import replace

from stronghouse.core.models import (
    GpuBackend,
    HardwareProfile,
    KvCacheType,
    LaunchPlan,
    MemoryMode,
    ModelProfile,
    OffloadStrategy,
)

MIB = 1024 * 1024

# CUDA context, cuBLAS workspace and llama.cpp compute buffers. Measured values on
# consumer cards are roughly 400-900 MiB; we take the cautious end so a plan does
# not crash with out-of-memory on first load.
GPU_RESERVE_BYTES = 900 * MIB
# Vulkan drivers (RADV on AMD) and the ROCm/HIP runtime keep a little more for
# themselves and their compute buffers than CUDA does, so plan a bit more cautiously.
GPU_RESERVE_BY_BACKEND = {
    GpuBackend.CUDA: GPU_RESERVE_BYTES,
    GpuBackend.VULKAN: 1200 * MIB,
    GpuBackend.ROCM: 1100 * MIB,
    GpuBackend.CPU: 0,
}

# Built-in graphics: RAM a plan leaves for the desktop, a browser, the app and
# llama-server's own bookkeeping, because GPU memory comes out of the same RAM.
SHARED_RAM_HEADROOM_BYTES = 3 * 1024 * MIB
# Refuse to load when even this much RAM would not be left: Linux would kill something.
SHARED_RAM_MINIMUM_BYTES = 1024 * MIB
# llama.cpp leaves lookup tables above this size in the file by default (--lazy-mode auto).
# On built-in graphics the app asks for it at any size.
LAZY_TABLE_MIN_BYTES = 4 * 1024 * MIB

# Below this, chat becomes impractical, so we stop shrinking context and move
# whole layers off the GPU instead.
MIN_CONTEXT = 4096

# q8_0 stores 32 values in 34 bytes versus 64 bytes for f16.
_KV_SIZE_FACTOR = {KvCacheType.F16: 1.0, KvCacheType.Q8_0: 34 / 64}


def plan_offload(
    model: ModelProfile,
    hardware: HardwareProfile,
    requested_context: int,
    kv_cache_type: KvCacheType = KvCacheType.F16,
) -> LaunchPlan:
    """Return the fastest layout that should fit in this machine's memory.

    Preference order: everything on GPU, then MoE expert split, then whole
    layers split between GPU and CPU, then CPU only.

    Raises:
        ValueError: if requested_context is not positive.
    """
    if requested_context <= 0:
        raise ValueError(f"requested_context must be positive, got {requested_context}")

    on_disk = _on_disk_bytes(model, hardware)
    model = _loaded_part(model, on_disk)
    context = min(requested_context, model.context_length or requested_context)
    gpu_budget = hardware.gpu_free_bytes - gpu_reserve_bytes(hardware) if hardware.has_gpu else 0

    if gpu_budget <= 0:
        plan = _cpu_only(model, context, kv_cache_type, note=_no_gpu_note(hardware))
    else:
        plan = (
            _try_full_gpu(model, gpu_budget, context, kv_cache_type)
            or _try_moe_split(model, gpu_budget, context, kv_cache_type)
            or _partial_layers(model, gpu_budget, context, kv_cache_type)
        )
        if plan.strategy is not OffloadStrategy.CPU_ONLY and hardware.gpu_device:
            plan = replace(plan, device=hardware.gpu_device)
    return _finish(plan, hardware, on_disk)


def plan_by_hand(
    model: ModelProfile,
    hardware: HardwareProfile,
    auto: LaunchPlan,
    n_gpu_layers: int | None,
    n_cpu_moe: int | None,
) -> LaunchPlan:
    """The automatic plan with the person's own split, and its memory use worked out again."""
    layers = auto.n_gpu_layers if n_gpu_layers is None else n_gpu_layers
    experts = auto.n_cpu_moe if n_cpu_moe is None else min(n_cpu_moe, model.block_count)
    on_disk = _on_disk_bytes(model, hardware)
    gpu, cpu = _split_bytes(
        _loaded_part(model, on_disk), layers, experts, auto.context_size, auto.kv_cache_type
    )
    plan = LaunchPlan(
        strategy=_strategy_for(model, layers, experts),
        n_gpu_layers=layers,
        n_cpu_moe=experts,
        context_size=auto.context_size,
        kv_cache_type=auto.kv_cache_type,
        estimated_gpu_bytes=gpu,
        estimated_cpu_bytes=cpu,
        notes=["Manual override applied."],
        device=hardware.gpu_device if layers > 0 else None,
    )
    return _finish(plan, hardware, on_disk)


def ram_for_cpu_part(plan: LaunchPlan, hardware: HardwareProfile) -> int:
    """RAM left for the CPU side. Built-in graphics take their share out of it first."""
    if not hardware.gpu_shares_ram:
        return hardware.ram_available_bytes
    borrowed = _borrowed_ram(plan, hardware)
    return max(0, hardware.ram_available_bytes - SHARED_RAM_HEADROOM_BYTES - borrowed)


def out_of_memory_reason(
    plan: LaunchPlan, hardware: HardwareProfile, loads_whole_file: bool = False
) -> str | None:
    """Why this plan would run a shared-memory computer out of RAM, or None if it is safe.

    Weights on the CPU side stay in the memory-mapped file, so Linux can drop them when RAM
    runs short. GPU memory and the KV cache cannot be dropped, so those must fit.

    Args:
        loads_whole_file: the person's flags turn memory-mapping off, so every byte counts.
    """
    if not hardware.gpu_shares_ram:
        return None
    needed = _borrowed_ram(plan, hardware)
    if loads_whole_file:
        needed += plan.estimated_cpu_bytes + plan.estimated_on_disk_bytes
    allowed = hardware.ram_available_bytes - SHARED_RAM_MINIMUM_BYTES
    if needed <= allowed:
        return None
    return (
        f"This would need about {_gb(needed)} of RAM and only {_gb(max(0, allowed))} can be "
        "used safely, so Linux would stop it part-way. Close other programs, use a smaller "
        "context, or let the app choose the split (no --ngl, --n-cpu-moe or extra flags)."
    )


def _borrowed_ram(plan: LaunchPlan, hardware: HardwareProfile) -> int:
    """System RAM the GPU side of a plan takes on built-in graphics."""
    if plan.n_gpu_layers <= 0:
        return 0
    wanted = plan.estimated_gpu_bytes + gpu_reserve_bytes(hardware)
    return max(0, wanted - hardware.gpu_dedicated_free_bytes)


def _on_disk_bytes(model: ModelProfile, hardware: HardwareProfile) -> int:
    """Size of the lookup table if it will be read from the file, else 0."""
    lazy = hardware.gpu_shares_ram or model.lookup_table_bytes > LAZY_TABLE_MIN_BYTES
    return model.lookup_table_bytes if lazy else 0


def _loaded_part(model: ModelProfile, on_disk_bytes: int) -> ModelProfile:
    """The model without the on-disk table; a table that is loaded sits in RAM, like embeddings."""
    in_ram = model.lookup_table_bytes - on_disk_bytes
    return replace(
        model,
        lookup_table_bytes=0,
        token_embedding_bytes=model.token_embedding_bytes + in_ram,
    )


def _split_bytes(
    model: ModelProfile, n_gpu_layers: int, n_cpu_moe: int, context: int, kv: KvCacheType
) -> tuple[int, int]:
    """(GPU bytes, CPU bytes) for a split chosen by hand, as llama.cpp would place it."""
    kv_per_layer = kv_cache_bytes(model, context, kv) // max(model.block_count, 1)
    first_gpu_block = model.block_count - min(n_gpu_layers, model.block_count)
    gpu = model.output_bytes if n_gpu_layers > model.block_count else 0
    for block in range(first_gpu_block, model.block_count):
        gpu += model.dense_bytes_per_layer[block] + kv_per_layer
        if block >= n_cpu_moe:
            gpu += model.expert_bytes_per_layer[block]
    total = model.total_weight_bytes + kv_per_layer * model.block_count
    return gpu, total - gpu


def _strategy_for(model: ModelProfile, n_gpu_layers: int, n_cpu_moe: int) -> OffloadStrategy:
    if n_gpu_layers <= 0:
        return OffloadStrategy.CPU_ONLY
    if n_gpu_layers < model.block_count:
        return OffloadStrategy.PARTIAL_LAYERS
    if model.is_moe and n_cpu_moe > 0:
        return OffloadStrategy.MOE_SPLIT
    return OffloadStrategy.FULL_GPU


def _finish(plan: LaunchPlan, hardware: HardwareProfile, on_disk_bytes: int) -> LaunchPlan:
    """Add what depends on the whole machine: the on-disk table, shared RAM, streaming."""
    notes = list(plan.notes)
    if on_disk_bytes:
        notes.append(f"A {_gb(on_disk_bytes)} lookup table stays on the drive, not in memory.")
    if hardware.gpu_shares_ram:
        notes.append("Built-in graphics share memory with the system, so both count together.")
    plan = replace(
        plan,
        notes=notes,
        estimated_on_disk_bytes=on_disk_bytes,
        shared_memory=hardware.gpu_shares_ram,
    )
    return _with_ram_check(plan, hardware)


def _gb(size: int) -> str:
    return f"{size / 1024**3:.1f} GB"


def gpu_reserve_bytes(hardware: HardwareProfile) -> int:
    """GPU memory the backend keeps for itself, which a plan must leave free."""
    return GPU_RESERVE_BY_BACKEND[hardware.gpu_backend] if hardware.has_gpu else 0


def _no_gpu_note(hardware: HardwareProfile) -> str:
    if hardware.has_gpu_hardware and hardware.gpu_backend is GpuBackend.CPU:
        return (
            f"{hardware.gpu_name} is not used: this llama-server has no GPU support "
            "(install a Vulkan build, see README)."
        )
    return "No usable GPU memory found."


def kv_cache_bytes(model: ModelProfile, context: int, kv_cache_type: KvCacheType) -> int:
    """Estimated KV cache size for a given context length."""
    return int(model.kv_bytes_per_token_f16 * context * _KV_SIZE_FACTOR[kv_cache_type])


def _try_full_gpu(
    model: ModelProfile, budget: int, context: int, kv: KvCacheType
) -> LaunchPlan | None:
    gpu_bytes = model.total_weight_bytes - model.token_embedding_bytes
    gpu_bytes += kv_cache_bytes(model, context, kv)
    if gpu_bytes > budget:
        return None
    return LaunchPlan(
        strategy=OffloadStrategy.FULL_GPU,
        n_gpu_layers=model.block_count + 1,
        n_cpu_moe=0,
        context_size=context,
        kv_cache_type=kv,
        estimated_gpu_bytes=gpu_bytes,
        estimated_cpu_bytes=model.token_embedding_bytes,
        notes=["The whole model fits on the GPU."],
    )


def _try_moe_split(
    model: ModelProfile, budget: int, context: int, kv: KvCacheType
) -> LaunchPlan | None:
    if not model.is_moe:
        return None

    notes: list[str] = []
    always_on_gpu = model.total_dense_bytes + model.output_bytes
    while always_on_gpu + kv_cache_bytes(model, context, kv) > budget and context > MIN_CONTEXT:
        context = max(MIN_CONTEXT, context // 2)
        notes.append(f"Context reduced to {context} tokens so the shared layers fit on the GPU.")
    base = always_on_gpu + kv_cache_bytes(model, context, kv)
    if base > budget:
        return None

    # llama.cpp's --n-cpu-moe N moves the experts of the FIRST N blocks to the
    # CPU, so the GPU keeps experts from the last blocks. Fill from the end.
    remaining = budget - base
    experts_on_gpu = 0
    for layer_bytes in reversed(model.expert_bytes_per_layer):
        if layer_bytes > remaining:
            break
        remaining -= layer_bytes
        experts_on_gpu += 1

    n_cpu_moe = model.block_count - experts_on_gpu
    gpu_expert_bytes = sum(model.expert_bytes_per_layer[n_cpu_moe:])
    cpu_bytes = model.total_expert_bytes - gpu_expert_bytes + model.token_embedding_bytes
    notes.append(
        f"Experts of {n_cpu_moe} of {model.block_count} blocks run from system RAM; "
        f"attention and shared weights stay on the GPU."
    )
    if kv is KvCacheType.F16:
        notes.append("Tip: a q8_0 KV cache roughly halves cache memory with little quality loss.")
    return LaunchPlan(
        strategy=OffloadStrategy.MOE_SPLIT,
        n_gpu_layers=model.block_count + 1,
        n_cpu_moe=n_cpu_moe,
        context_size=context,
        kv_cache_type=kv,
        estimated_gpu_bytes=base + gpu_expert_bytes,
        estimated_cpu_bytes=cpu_bytes,
        notes=notes,
    )


def _partial_layers(model: ModelProfile, budget: int, context: int, kv: KvCacheType) -> LaunchPlan:
    # llama.cpp offloads the LAST n blocks to the GPU, so count from the end.
    kv_per_layer = kv_cache_bytes(model, context, kv) // max(model.block_count, 1)
    remaining = budget - model.output_bytes
    layers_on_gpu = 0
    gpu_bytes = model.output_bytes
    for dense, experts in zip(
        reversed(model.dense_bytes_per_layer), reversed(model.expert_bytes_per_layer), strict=True
    ):
        layer_bytes = dense + experts + kv_per_layer
        if layer_bytes > remaining:
            break
        remaining -= layer_bytes
        gpu_bytes += layer_bytes
        layers_on_gpu += 1

    if layers_on_gpu == 0:
        return _cpu_only(model, context, kv, note="Not even one layer fits on the GPU.")

    total = model.total_weight_bytes + kv_cache_bytes(model, context, kv)
    return LaunchPlan(
        strategy=OffloadStrategy.PARTIAL_LAYERS,
        n_gpu_layers=layers_on_gpu,
        n_cpu_moe=0,
        context_size=context,
        kv_cache_type=kv,
        estimated_gpu_bytes=gpu_bytes,
        estimated_cpu_bytes=total - gpu_bytes,
        notes=[f"{layers_on_gpu} of {model.block_count} blocks run on the GPU."],
    )


def _cpu_only(
    model: ModelProfile, context: int, kv: KvCacheType, note: str = "No usable GPU memory found."
) -> LaunchPlan:
    return LaunchPlan(
        strategy=OffloadStrategy.CPU_ONLY,
        n_gpu_layers=0,
        n_cpu_moe=0,
        context_size=context,
        kv_cache_type=kv,
        estimated_gpu_bytes=0,
        estimated_cpu_bytes=model.total_weight_bytes + kv_cache_bytes(model, context, kv),
        notes=[note + " Running on CPU only."],
    )


def _with_ram_check(plan: LaunchPlan, hardware: HardwareProfile) -> LaunchPlan:
    """Switch to streaming from disk when the CPU part is bigger than free RAM.

    llama.cpp memory-maps the model file, so weights that do not fit in RAM are read
    back from disk when needed. That is slow but works, which beats not running at
    all. See docs/adr/0011-big-models-on-small-machines.md.
    """
    if plan.estimated_cpu_bytes <= ram_for_cpu_part(plan, hardware):
        return plan
    note = (
        "Big model mode: the CPU part is larger than free RAM, so the rest streams "
        "from disk (memory-mapped). It works, but slowly; an NVMe drive helps a lot. "
        "Queue a job and walk away, or try a smaller quantization."
    )
    return replace(plan, memory_mode=MemoryMode.STREAM_FROM_DISK, notes=[*plan.notes, note])
