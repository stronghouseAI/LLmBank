# 0019: The engine process lives and dies with the app

Date: 2026-11-30. Status: accepted.

## Context

On phil's Pop!_OS desktop (RX 9060 XT, Vulkan build of llama.cpp) every model
"crashed" on load. The engine log showed the real cause: `couldn't bind HTTP server
socket, 127.0.0.1 port 8766`. A llama-server from an earlier run was still alive,
holding the engine port and GPU memory. The app had no way to find it again: it only
knew the process it started itself, and that knowledge died with the app. Earlier the
app port (8765) was also stuck after `pkill -f stronghouse`, because a shutdown waited
forever for open connections such as a streaming chat.

## Decision

1. **Record the engine's pid** in `engine.pid` (data dir) while it runs.
2. **Stop leftovers** on app start and before every load
   (`EngineController.stop_leftovers`). A leftover is a llama-server that is in the pid
   file, holds the engine port, or was started with this app's `--host`/`--port`.
   Only processes whose program is llama-server are ever stopped.
3. **Tie the child to the app** with Linux `PR_SET_PDEATHSIG`: if the app dies in any
   way (crash, `kill -9`, closed terminal), the kernel sends llama-server SIGTERM.
   This signal follows the thread that started the child, so llama-server is always
   started from one long-lived thread in the controller.
4. **Fall back to a free port** if the engine port is still taken by another program.
5. **Explain crashes** (`core/engine_problems.py`): the end of the engine log is
   matched against known failures (port taken, out of GPU memory, Vulkan device lost,
   unknown flag, unknown architecture) and the Run page shows the reason.
6. **Check flags before launch** against `llama-server --help`, so a flag a new
   llama.cpp build dropped is a clear error instead of an instant crash. The check is
   skipped when the help output does not look like llama-server's.
7. **Bounded shutdown**: uvicorn gets `SHUTDOWN_GRACE_SECONDS` to close connections,
   and the app refuses to start on a taken port with a message naming the holder.

## Consequences

Reading `/proc` keeps this Linux only, which matches the supported platforms, and
needs no new dependency. A llama-server phil starts by hand on the engine port with
the app's own host is treated as a leftover and stopped; another port avoids that.
