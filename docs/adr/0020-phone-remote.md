# 20. A phone remote (`shai remote`)

Date: 2026-12-23. Status: accepted.

## Context

The owner wants to use StronghouseAI from a phone: see it at a glance, switch models,
and get a real SSH session to change things on the server. Only the terminal version
is used there, not the web UI.

Gateways considered: a Signal (or other chat) bot, a native phone app, a plain SSH
app, and a small web app over a private network.

## Decision

- A web app that can be added to the phone's home screen, served by `shai remote`.
- It is reached through Tailscale (`tailscale serve`), which gives HTTPS and keeps it
  off the public internet. The remote itself listens on 127.0.0.1 only.
- It is a separate process. The main app has no sign-in, so it is never exposed; the
  remote reaches it with the same client as `shai` and passes on a fixed set of actions.
- The Terminal tab runs `ssh` on the server, so SSH does its own authentication.
- Sign-in needs a random token; cross-site requests are refused by Origin.
- New runtime dependency: `websockets`, which uvicorn needs to carry the terminal.
- xterm.js 6.0.0 and its fit add-on are copied into `ui/remote/vendor` (MIT), so
  nothing is loaded from the internet.

A chat bot was rejected: it would put shell commands through a third-party service,
cannot show a real terminal, and Signal has no official bot interface.

## Consequences

- Anyone with the token and access to the tailnet can change models. A shell also
  needs the SSH password or key.
- If the server has an SSH key that logs in to itself with no passphrase, the token
  alone gives a shell.
