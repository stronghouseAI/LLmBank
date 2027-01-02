# 0022: Check file saves on disk instead of trusting the agent

Date: 2026-12-31. Status: accepted.

## Context

An agent running on a small model finished a task with "I've created a report on
your Desktop", but no file existed. The task was shown as done with that answer, so
the user could not tell a real save from an invented one.

## Decision

- `services/file_receipts.py` records how every `write_file` and `move_file` ended
  (saved, denied, failed) and looks at the disk when the task ends. Every task,
  including failed and cancelled ones, ends with the files really saved.
- `core/save_claims.py` finds sentences in the final answer that claim a save, such
  as "I've saved ... to /path". A claimed path must exist and have changed since the
  task started. If not, the task carries a warning that also gives the reason: the
  save was never tried, was denied, or failed.
- Before finishing, an agent with `write_file` is told once that the file is not
  there, so it can save it for real (still with the user's y/n) or correct itself.
  This is skipped after a denial, so the agent does not push against a "no".
- The reviewer in a team of two is given the checked list too.
- The result is stored with the task in a new nullable column, `quests.files`.

### Changed 2027-01-01: fewer false alarms

An agent explaining SSH keys quoted `ssh-keygen` output ("Your identification has been
saved in ..."). That was taken as a claim, cost a second full answer, and ended in a
warning. Now:

- Code blocks, block quotes and quoted phrases are not read as claims. A code block
  that only lists paths still is.
- The agent is asked to correct itself only if the task or its job asks for a file, or
  it tried to save one.
- If no file was asked for, "it has been saved" is ignored and only the agent's own
  words ("I saved ...") can lead to a warning.

## Consequences

- The file list is fact. Claim spotting is a set of English text rules, so an oddly
  worded claim can be missed, and an unusual sentence can cause a needless warning.
- Files made by `run_command` are listed only when the answer names their path. If
  a command ran and nothing was seen, the summary says commands are not tracked.
- Only the file's presence is checked, not whether its contents are right.
- A false claim costs one or two extra model replies.
