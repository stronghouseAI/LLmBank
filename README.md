# StronghouseAI

Run big open-weight language models on ordinary hardware, and keep your own
offline archive of them, then when the pay-walls start to darken the AI doorway in the open weights, we be good.

LLm_Bank is a local model host like a local llm bank. Its main job is **Mixture-of-Experts
(MoE) offloading**: it reads a model file, checks your GPU and RAM, and works
out how to split the model so the always-used parts sit on the GPU and the
large expert weights run from system RAM. Its second job is **archiving**:
downloads are resumable, checksum-verified, and stored with their model card,
license and engine version so they still work years from now without internet.

Its third part is the **Agent shop**: create agents build and deploy, add skills and permissions blahh blahh pretty self explanatory.

Inference itself is done by [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server`, which StronghouseAI starts and controls.

## Features (v0.1)

- **Vault**: browse, search and tag the models on your disk; rescan any archive folder (e.g. an external drive).
- **Discover**: search GGUF models on Hugging Face and archive them. Filter by model size, type (chat, vision, embedding) and MoE, and sort by downloads, likes, trending or date. Every file is marked *fits in GPU*, *GPU + RAM* or *too big* for your computer. Split models (`-00001-of-0000N`) download all parts.
- **Run**: Auto-fit plans GPU/CPU placement (`--n-cpu-moe`, `--n-gpu-layers`, context, KV cache type), shows the exact command, loads the model and runs a speed test. Manual overrides are there for fine-tuning.
- **Big model mode**: models bigger than your RAM still run. The experts that do not fit stream from your disk (an NVMe drive helps), slowly but surely. Auto-fit shows the expected speed before you load (e.g. "about 0.6 tokens/s, so a 1000-token answer takes 28 minutes") and which quantization of the model would fit in RAM instead. See `docs/adr/0011-big-models-on-small-machines.md`.
- **Speed flags**: set threads, batch and micro-batch, or paste the llama-server command you already use in the terminal; your flags win over the app's.
- **Jobs**: queue prompts for a big model and walk away. Answers are written to Markdown files in `~/.local/share/stronghouse/jobs/` as they are generated, and a desktop notification tells you when each one is done.
- **Chat**: talk to the loaded model. Every reply has a **Copy** button, **Copy chat** puts the whole conversation on the clipboard, and **Export .txt** saves it as a text file (with the model name, date and any thinking). Chat text can be selected and copied by hand, even while a reply is still streaming. Turn on **Use internet** to let the model search the web, read pages and news feeds when it needs to: it asks you (Allow / Deny) before every single search or page, and nothing goes online while the switch is off. In the terminal the same thing is `shai chat --web` / `shai ask --web`, or `/web` inside a chat, with a y/n question before every search or page. `shai chat --files` / `shai ask --files` (or `/files` inside a chat) lets the model list folders and read files and PDFs on your computer, read only, with a y/n question before every folder or file. Models without native tool calling can still use these by writing the call as text (ADR 0016), and the terminal warns you if a model ignores its tools. A reply that gets stuck writing the same block over and over is stopped, and only one copy stays in the conversation.
- **Private mode**: one switch in the sidebar, or `shai private on` / `shai private off`. While it is on, chats are not saved, shai makes no internet requests (web tools, Discover and new downloads are off), new jobs and agent tasks are off because they are written to disk, and the logs do not record what you looked up. It stays on across restarts. It does not hide your IP address when it is off, change your browser's own history or sync, or cover llama.cpp's own page on port 8766, which keeps its chats in the browser. For the most private chat use `shai chat`: a question typed after `shai ask` stays in your shell history. See `docs/adr/0020-private-mode.md`.
- **OpenAI-compatible endpoint**: while a model is loaded, `http://127.0.0.1:8766/v1` works with Open WebUI and other tools.
- **Agents (Agent shop)**: build your own agents from the bottom up. Give each one a name, a job and instructions, any of the 17 skills it needs (files, books, web and news, PDFs, desktop, calculator and clock), a Temperature and a Max steps limit. Give them tasks using the loaded model. Every action on your computer (reading, writing, searching files, running commands, going online) waits for your **Allow once** or **Deny**. Pair an agent with a reviewer for a team of two. Every task ends with the files it really saved, checked on disk, and a warning if the agent says it saved a file that is not there (`docs/adr/0022-checked-file-saves.md`). Agents keep notes between tasks and can be exported and imported as `.agent.json` cards. See `docs/adr/0006-skill-library.md` and `0007-agents-built-from-skills.md`; the look is in `0010-studio-ui-and-error-contract.md`. PDF reading needs `poppler` and clipboard copy needs `wl-clipboard` (both one `pacman -S` away).
- **System**: GPU, RAM, CPU and engine version, plus the **GPU backend** (CUDA for NVIDIA, Vulkan or ROCm for AMD) and this machine's **model size limits**: how big a model runs fully on the GPU, how big runs from GPU + RAM, and that anything bigger still runs from disk. NVIDIA cards are read with `nvidia-smi`, AMD cards straight from the `amdgpu` driver, and `llama-server --list-devices` tells the app which backend your llama.cpp build has. See `docs/adr/0018-amd-gpus-and-machine-profiles.md`.
- **Logs**: the app, engine, jobs, agents and startup logs in one place. **Copy** or **Copy all logs** puts them on the clipboard ready to paste to Claude, with tokens and passwords hidden. `shai logs` does the same in the terminal, even when the app will not start. See `docs/adr/0012-log-window.md`.

## Terminal version, CLI for linux leaning peeps,(`shai`)

Everything also works from the terminal. The first command starts the app in the
background if it is not already running, so the web UI and the terminal share
the same loaded model. `uv run stronghouse` then just opens the browser to it.

```bash
shai vault ls                          # models on your disk
shai vault load qwen3-8b               # Auto-fit and load (by id or part of the name)
shai vault load deepseek --ctx 16384 --kv q8_0 --n-cpu-moe 10
shai chat "hi"                         # talk to it; --no-think for quick answers
shai ask "What is 17 times 23?"
shai ask --web "What changed in llama.cpp this week?"   # may go online, asks y/n each time
shai chat --web                        # or type /web inside chat to turn internet on/off
shai ask --files "What is in my Downloads folder?"      # may read your files, asks y/n each time
shai chat --files                      # or type /files inside chat to turn file reading on/off
shai discover qwen3 --max-gb 8 --moe   # Hugging Face search with filters
shai files Qwen/Qwen3-8B-GGUF          # which files fit your computer
shai get Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf
shai agentvault new                    # build an agent: a few yes/no questions pick its skills
shai agentvault new Newsie --skills "web_search,read_news_feed,write_file" --job "..."
shai agentvault ls / show Newsie       # your agents (shai agents is the short form)
shai agentvault add-skill Newsie read_pdf / remove-skill / edit / rm
shai agentvault export Newsie / import newsie.agent.json   # share or back up
shai agentvault run Newsie "UK headlines into ~/Documents/news.md"   # y/n for every action
shai agentvault new Librarian --skills "find_passages,read_file,summarize_file,write_file" --job "..."
shai agentvault run Librarian "Search ~/Documents/books: how do I block a port with iptables?"
shai vault plan glm-4.5-air            # speed estimate and the best quantization for you
shai job add "Write a full business plan for ..." --model glm   # queue it, walk away
shai job ls / shai job show 3          # check on jobs; answers are also saved as files
shai read bitcoin summary              # show a Markdown file nicely formatted; q quits
shai read serious cryptography --part 46   # the passage an agent cited
shai private on / off / shai private   # no saved chats, nothing online
shai status                            # engine, model, GPU and memory
shai logs --problems                   # warnings and errors from every log, ready to paste
shai unload / shai stop                # free the GPU / stop the background app
```

Run `shai --help` or `shai <command> --help` for every option. Inside the repo use
`uv run shai ...`; to have `shai` everywhere, install it once with
`uv tool install --editable .` from the repo folder.

### Ask your books

An agent with the book skills works on a folder of Markdown or text files, offline:

- **Find passages** ranks passages by the words of your question and gives the book and
  part of each, so an answer can say where it came from. It matches words, not
  meaning: if nothing useful comes back, try the words the book would use.
- **Read file** opens any numbered part of a long file, to read around a passage.
- **Summarize a whole book** reads the book from start to end with the loaded model, after
  one y/n for that book. It can take an hour or more; progress is shown and Ctrl+C stops it.

See `docs/adr/0023-reading-books.md`.

### Keep your books current

`shai bookcheck` looks for advice that is critically out of date: software that no longer
gets security fixes, and security advice that official pages now warn against. Your book
files are only read. What it finds goes into a notes file per book and a short report, each
point with a link and a date, and agents see those notes when they search or summarise a book.

```bash
shai bookcheck run             # check the next 5 books now, security books first
shai bookcheck report          # read what was new
shai bookcheck notes firewalls # everything noted about one book
shai bookcheck sites           # the only websites it may open
shai bookcheck weekly on       # let it run by itself once a week; off by default
```

The weekly check runs without asking y/n, unlike every agent, so its limits are in the code:
it can read the books folder, open a fixed list of addresses and write to
`~/.local/share/stronghouse/book-notes`, nothing else. It needs shai running with a model
loaded, waits until you have not used the model for 5 minutes, and catches up later if the
computer was off. Private mode stops it. See `docs/adr/0025-book-check.md`.

## Phone remote (`shai remote`)

Run StronghouseAI from your phone: a plain text screen showing whether a model is awake,
buttons to load, unload and speed-test models, and a real SSH terminal.

**On the server, once:**

```bash
sudo apt install openssh-server tmux     # Arch: sudo pacman -S openssh tmux
sudo systemctl enable --now ssh          # Arch: sshd
uv tool install --editable .             # so `shai` works inside the SSH session
```

Install [Tailscale](https://tailscale.com/download) on the server and the phone, signed
in to the same account. Then:

```bash
shai remote                              # prints the sign-in token; leave it running
tailscale serve --bg 8770                # prints your private https://... address
```

Open that address on the phone, paste the token, then use the browser menu's
**Add to Home screen**. Never use `tailscale funnel` for this: that would put it on the
public internet.

The **answer** button shows the latest `shai chat` / `shai ask` reply, to copy or download
as Markdown. The Terminal tab logs in over SSH (your usual password or key). If your phone keyboard
mangles what you type (a correct password is refused), use the **Type here, then Send** box. With `tmux` installed
the session survives a locked phone. `shai remote --new-token` signs every phone out
(restart the running remote afterwards).

To keep it running after reboots, save this as `~/.config/systemd/user/shai-remote.service`:

```ini
[Unit]
Description=StronghouseAI phone remote

[Service]
ExecStart=%h/.local/bin/shai remote
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now shai-remote
sudo loginctl enable-linger "$USER"
```

A service does not read `~/.bashrc`, so put any `STRONGHOUSE_` settings you use there
into the unit as `Environment=NAME=value` lines.

## Project notes

Give the model your own notes for one project at a time. Make a folder per project
under `~/.local/share/stronghouse/projects/`, put `.md` files in it, then:

```sh
shai projects                  # what is there
shai chat --project myshop     # or, inside a chat: /project myshop
```

While the notes fit in about half of the model's context they are all sent. Beyond that
they are cut at headings and the sections sharing words with your question are sent; the
chat shows which. The files are only read, and stay on your machine unless you also turn
on `/web`.

## Install (Arch / Omarchy, NVIDIA laptop)

```bash
# 1. The inference engine (CUDA build for NVIDIA GPUs). From the AUR, e.g.:
yay -S llama.cpp-cuda          # AMD card on Arch? use llama.cpp-vulkan instead
# 2. uv, the Python project tool
sudo pacman -S uv
# 3. StronghouseAI
git clone https://github.com/stronghouseAI/LLmBank.git && cd LLmBank
uv sync
uv run stronghouse             # opens http://127.0.0.1:8765 in your browser
```

NVIDIA cards are found with `nvidia-smi`. Without a GPU, StronghouseAI plans for CPU only.

## Install (Pop!_OS 24.04, AMD desktop)

This is the setup of phil's desktop: Radeon RX 9060 XT (16 GB), Ryzen 9 3900XT,
32 GB DDR4, Pop!_OS 24.04 with COSMIC, and a 1 TB SATA data drive mounted at
`/mnt/shai` that holds the code, llama.cpp and the vault. Change `/mnt/shai` to
your own drive. Use `git clone` rather than the GitHub ZIP, so `git pull` updates it.

llama.cpp talks to AMD cards through **Vulkan**, which uses the Mesa driver
Pop!_OS already ships, so no AMD driver is needed. ROCm is optional (step 5).

**1. Mount the data drive at boot.** In the **Disks** app pick the drive, then
*Edit Mount Options*: turn off *User Session Defaults*, tick *Mount at system
startup*, mount point `/mnt/shai`. Then make it yours: `sudo chown "$USER": /mnt/shai`.
Everything below lives on it, so it must be mounted before the app starts.

**2. Check the card.** RDNA4 cards (RX 9060 / 9070) need Linux 6.14+ and Mesa 25.0+.

```bash
sudo apt update && sudo apt full-upgrade
sudo apt install vulkan-tools
vulkaninfo --summary | grep deviceName   # "AMD Radeon RX 9060 XT (RADV GFX1200)"
```

**3. Build llama.cpp with Vulkan** (about 5 minutes on the 3900XT):

```bash
sudo apt install git curl build-essential cmake libvulkan-dev glslc spirv-headers libcurl4-openssl-dev
git clone https://github.com/ggml-org/llama.cpp /mnt/shai/llama.cpp
cd /mnt/shai/llama.cpp
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j "$(nproc)"
./build/bin/llama-server --list-devices  # "Vulkan0: AMD Radeon RX 9060 XT (RADV GFX1200) (16304 MiB, ...)"
```

To update it later: `cd /mnt/shai/llama.cpp && git pull && cmake --build build --config Release -j "$(nproc)"`.

**4. Install uv and StronghouseAI, with the vault on the data drive:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # then open a new terminal
git clone https://github.com/stronghouseAI/LLmBank.git /mnt/shai/LLmBank
cd /mnt/shai/LLmBank && uv sync

# Keep the app's data (vault, library index, logs, jobs) on the data drive.
# If ~/.local/share/stronghouse already exists, move it first: mv it to /mnt/shai/stronghouse.
mkdir -p /mnt/shai/stronghouse
ln -s /mnt/shai/stronghouse ~/.local/share/stronghouse

echo 'export STRONGHOUSE_LLAMA_SERVER=/mnt/shai/llama.cpp/build/bin/llama-server' >> ~/.bashrc
source ~/.bashrc
uv run stronghouse                                       # opens http://127.0.0.1:8765
```

Optional: `uv tool install --editable .` puts `shai` on your PATH everywhere.

The **System** page should now show:

- **GPU backend: Vulkan**, AMD Radeon RX 9060 XT
- **Vault drive: SATA SSD** (found by itself; the app follows the symlink)
- **Model size limits:** about 14 GB fully on the GPU, about 44 GB from GPU + RAM.
  Bigger models still run, streaming from the SATA drive at about 0.45 GB/s, so
  queue them as jobs and walk away.

`shai status` shows the same in the terminal. These numbers are worked out from
the hardware each time, so nothing needs setting by hand.

**5. ROCm instead of Vulkan (optional).** Vulkan is the easy default and is usually
as fast for generating text; ROCm can be faster at reading long prompts. RDNA4
needs ROCm 6.4.1 or newer; ROCm 7.2 in `/opt/rocm` works. Build a second copy
next to the Vulkan one:

```bash
sudo usermod -aG render,video "$USER"      # once, then log out and in
export PATH=/opt/rocm/bin:$PATH
cd /mnt/shai/llama.cpp
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -B build-rocm -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1200 -DCMAKE_BUILD_TYPE=Release
cmake --build build-rocm --config Release -j "$(nproc)"
./build-rocm/bin/llama-server --list-devices   # "ROCm0: AMD Radeon RX 9060 XT ..."
```

To try it, start the app with
`STRONGHOUSE_LLAMA_SERVER=/mnt/shai/llama.cpp/build-rocm/bin/llama-server uv run stronghouse`.
The app sees the ROCm build by itself. Run the speed test on the Run page with each
build and keep whichever is faster in `~/.bashrc`.

### Keeping models on more drives

The vault is one folder (`<data dir>/archive`, here `/mnt/shai/stronghouse/archive`),
and new downloads always go there. Models on other drives can join it:

- **Move the whole vault** to another drive: `export STRONGHOUSE_ARCHIVE_DIR=/mnt/ssd2/models`.
- **Link folders in** from other drives, then press **Rescan** (or `shai vault rescan`):

  ```bash
  ln -s /mnt/ssd2/models/unsloth /mnt/shai/stronghouse/archive/unsloth
  ```

Linked folders are followed. Keep the models you stream most on the fastest drive:
NVMe reads about four times faster than SATA. The speed forecast uses the vault
drive's kind; set `STRONGHOUSE_DISK_GBPS` if you measured your own. The app never
deletes model files.

## When a model will not load

The Run page shows why the engine stopped (port taken, out of GPU memory, a flag
this llama.cpp build does not know). The app stops llama-servers left over from
earlier runs by itself, on start and before every load. If the app itself says its
port is in use, it prints the process holding it and the command to stop it.

Built-in graphics (such as a Radeon 780M) share the system's RAM. shai counts both
together, leaves room for the desktop, and refuses a load that would run the computer
out of memory. A plain `shai load ID` picks the split; no extra flags are needed.

## Converting PDF books

`uv run tools/convert_book.py serious cryptography` converts one PDF from
`~/Documents/books` to Markdown in `~/Documents/books-converted`. It keeps powers
("2^256", not "2256"), marks code as code and leaves out page titles. The PDF and existing
Markdown are not changed. `--each "cracking codes" "doing math"` converts several, and
`--from` and `--to` pick other folders. Searches, the book check and `shai read` then use
the converted copy of a book instead of the old one; delete it to go back. See
`docs/adr/0025-convert-books-again.md` and `docs/adr/0026-one-copy-per-book.md`.

## Configuration

All settings are environment variables (defined in one place, `src/stronghouse/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `STRONGHOUSE_ARCHIVE_DIR` | `~/.local/share/stronghouse/archive` | Where models are stored. Point it at your external drive. |
| `STRONGHOUSE_DATA_DIR` | `~/.local/share/stronghouse` | Library index and logs (`app.log`, `engine.log`, `server.log`). |
| `STRONGHOUSE_LLAMA_SERVER` | `llama-server` | Path to the llama-server binary. |
| `STRONGHOUSE_PORT` / `STRONGHOUSE_ENGINE_PORT` | `8765` / `8766` | App and engine ports. |
| `STRONGHOUSE_EXTRA_ARGS` | unset | llama-server flags added to every launch, e.g. `-b 4096 -ub 1024`. |
| `STRONGHOUSE_GPU_BACKEND` | `auto` | `cuda`, `vulkan`, `rocm` or `cpu`. `auto` asks llama-server which one it was built with. |
| `STRONGHOUSE_GPU_GBPS` / `_RAM_GBPS` / `_DISK_GBPS` | picked per machine | Memory speeds for speed estimates. Unset, the GPU speed comes from the card (180 GB/s RTX 4060 Laptop, 250 GB/s RX 9060 XT), RAM is 40 GB/s, and the disk speed from the vault's drive (2 NVMe, 0.45 SATA SSD, 0.1 hard disk). |
| `STRONGHOUSE_JOBS_DIR` | `<data dir>/jobs` | Where job answers are saved. |
| `STRONGHOUSE_READ_DIRS` | `~/Desktop:~/Documents` | Folders `shai read` searches, separated by `:`. Job answers are always included. |
| `STRONGHOUSE_CONVERTED_BOOKS_DIR` | `~/Documents/books-converted` | Books converted again from PDF. They are read instead of older copies with the same title. |
| `STRONGHOUSE_BOOKS_DIR` | `~/Documents/ingest` | The Markdown books `shai bookcheck` reads. Subfolders starting with `_` are left out. |
| `STRONGHOUSE_BOOKCHECK_BOOKS` | `5` | Books per book check. |
| `STRONGHOUSE_NOTIFY` | `1` | Set to `0` to turn off desktop notifications for jobs. |
| `STRONGHOUSE_REMOTE_PORT` / `STRONGHOUSE_REMOTE_HOST` | `8770` / `127.0.0.1` | Where `shai remote` listens. |
| `STRONGHOUSE_REMOTE_SSH` / `STRONGHOUSE_REMOTE_SSH_PORT` | `localhost` / `22` | Where the remote's Terminal tab connects (`user@host`). |
| `STRONGHOUSE_PRIVATE` | `0` | Set to `1` to start in private mode every time. |
| `HF_TOKEN` | unset | Hugging Face token for gated models. Never logged. |

Example: `STRONGHOUSE_ARCHIVE_DIR=/run/media/$USER/models uv run stronghouse`

## Archive layout

```
<archive>/<owner>/<repo>/<file>.gguf
<archive>/<owner>/<repo>/README.md          model card
<archive>/<owner>/<repo>/stronghouse.json   source, sha256, license, engine version
```

The folder is the record; the SQLite index can be deleted and rebuilt with **Rescan**.
Already have models in another tool, or on another drive? Move or symlink them into
this layout and rescan (linked folders are followed, see *Keeping models on extra SSDs*).

## Development

```bash
uv sync                    # install, including dev tools
uv run pytest              # tests
uv run ruff check . && uv run ruff format .
uv run pre-commit install  # run the linters on every commit
```

Code layout (dependencies flow downward only):

```
src/stronghouse/
  api/        HTTP routes for the UI (thin)
  ui/static/  the web UI, plain HTML/CSS/JS
  services/   outside world: GGUF files, Hugging Face, llama-server, hardware
  storage/    SQLite index and archive folder layout
  core/       pure logic: offload planner, model profiling, launch args
  config.py   all settings
  app.py      wires everything together
tools/        helpers run by hand, not part of the app
```

Design decisions and their reasons are in [`docs/adr/`](docs/adr). The code
follows the project's *10 Rules for Code That Survives the Long Term* a Document used as frame work for good coding practice.
