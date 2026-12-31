# 21. Built-in graphics that share system RAM

Date: 2026-12-31 · Status: accepted

## Context
phil's office box (Ryzen 7 8745HS, Radeon 780M, 24 GB visible RAM) kept running out of memory
with Qwen4-35B-A3B (26.8 GB, 11.5 GB of it an n-gram lookup table). From llama.cpp's source:
- Its Vulkan backend reports no memory-mapping support on integrated GPUs, so the default load
  mode copies the whole file into RAM. That also turns off lazy reading, so the lookup table
  is loaded too. This happens even with no layers on the GPU.
- The prompt cache may grow to 8 GB, and there are 4 slots with up to 32 checkpoints each.

shai made it worse: it saw only the VRAM set aside at boot, counted the table as GPU output
weights ("Not even one layer fits"), and did not update its estimate for manual splits.

Separately, systemd ends a whole terminal scope when Linux kills one process in it, with a
90 second grace period. An engine loaded again in the same terminal can be ended by the
previous crash.

## Decision
- A GPU is integrated when llama-server lists over 1.25x the VRAM the driver reports, because
  llama.cpp counts borrowed RAM only for integrated GPUs.
- GPU memory is then VRAM plus borrowable RAM (amdgpu GTT), limited to what is free minus 3 GB.
  The CPU side gets what remains.
- Lookup tables are profiled apart from other weights, and left on disk when llama.cpp does so.
- Such machines get `--load-mode mmap --lazy-mode on --no-repack` and small caches. The
  person's own flags still come last and win.
- Manual splits get fresh estimates. A load that would leave under 1 GB of RAM is refused with
  a reason. Only memory Linux cannot reclaim counts, so streaming a big model is still allowed.
- The engine and the background app each run in their own systemd scope where available, the
  engine is first in line when memory runs out, and a killed engine says why it stopped.

## Consequences
- Discrete GPUs keep the same command. Their plans change only for models with a lookup table
  and for manual splits, whose estimates are now right.
- One answer at a time on shared memory: other requests wait their turn.
- The speed forecast uses RAM speed for the GPU.
- Needs a llama.cpp with `--load-mode` and `--lazy-mode`; older builds get a clear error.
- Integrated GPUs with no amdgpu driver figures (Intel) are still treated as dedicated.
- The memory figures are estimates and were not measured on a 780M from here.
