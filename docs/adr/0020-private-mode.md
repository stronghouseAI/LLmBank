# 20. Private mode

Date: 2026-12-31 · Status: accepted

## Context
phil asked for anonymity as a feature of shai, after asking whether Google can see the page.
Chats were already kept in memory only, but some things did leave traces or the machine:
- `app.log` recorded the search words, addresses and file paths of approved chat tool calls,
  and `server.log` recorded request addresses, including Discover searches.
- Jobs and agent tasks save prompts and answers in SQLite and Markdown files.
- Web tools, Discover and downloads contact other computers, which see the IP address.
- The browser could send typed text to a cloud spell checker, or page text to a translator.

## Decision
- One switch for the whole app: sidebar, `shai private on|off`, or `STRONGHOUSE_PRIVATE=1`.
  It is remembered in a marker file, so a restart cannot quietly turn it off.
- The promise is short: **nothing saved, nothing sent online**. The server enforces it:
  web skills are refused in `SkillExecutor` (so a running agent is covered too), the hub and
  download routes answer 409, and starting or retrying a job or agent task answers 409.
- Refusing jobs and agents is simpler and safer than a second, unsaved version of each.
- While on, chat tool calls and web server access lines are not logged. Reading local files
  in `shai chat --files` still works, with the same y/n question.
- Always, private or not: text boxes turn off spell check and autocomplete, and the page asks
  not to be translated.

## Consequences
- It hides nothing about work already saved, and does not delete it. Downloads, jobs and tasks
  already started finish; an agent task already running can still run a command that goes
  online if the person approves it.
- Logs still say which model was loaded. Extra llama-server flags that log prompts
  (`--log-prompts-dir`, `--verbose`) are the person's own choice and still work.
- Out of reach, and said so in the app: browser history and sync, browser extensions,
  llama.cpp's own web page (its chats live in the browser), and shell history for `shai ask`.
- It does not hide the IP address when shai does go online. That would need a proxy or Tor
  and is a separate decision.
