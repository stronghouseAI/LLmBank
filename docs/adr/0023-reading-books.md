# 0023: Let agents search, read and summarise whole books

Date: 2026-12-31. Status: accepted.

## Context

phil keeps about 180 technical books as Markdown and wants to ask questions across them
and get summaries, offline. Agents could only read the start of a file, `search_files`
returned file names and silently skipped files over 2 MB, and the model on his mini PC has
a context of 8,192 tokens, far less than one book.

## Decision

- `read_file` returns long files in numbered parts of at most 6,000 characters
  (`core/text_parts.py`). The same file always has the same parts, so a part number is a
  usable citation. Short files are returned whole, as before.
- New skill `find_passages` returns the five best passages with book and part.
  It scans the files on every search and scores fixed 800-character windows by
  how rare the matching words are (`core/passages.py`). Contents and index pages score
  lower, and one book gives at most two results.
- New skill `summarize_file` reads a whole file in sections with the loaded model, merges
  the notes until they fit, then writes one summary (`core/book_summary.py`). The app runs
  the loop, not the agent: an agent's step limit is far below a book's length, and a small
  model cannot be trusted to visit every part. The user approves once per book, because it
  is one action on one named file. Progress is logged and cancelling works between model
  replies.
- When a task outgrows the context, the runner blanks the oldest tool result and retries,
  instead of failing the task. The newest result is always kept.
- `search_files` now reads files up to 64 MB and says when it searched larger ones by name
  only.

## Alternatives

- **A saved index (SQLite FTS5) or embeddings.** Faster searches or matching by meaning, but
  an index has to be built, stored and kept up to date, and embeddings need a second model
  in memory. Scanning 158 MB of generated test books took 5 to 8 seconds on a 4-CPU cloud
  machine, small next to the model's own reply time. Worth revisiting if word matching
  proves too weak.
- **Asking before every section of a summary.** That is over a hundred questions per book.

## Consequences

- Search matches words, not meaning, so a question in other words than the book's can miss.
- Only `.md`, `.txt` and similar files are searched. PDFs are counted and reported.
- No chapter names: in phil's converted books, shell and Python comments ("# swap S[i]")
  look just like Markdown headings, and the first real run cited them as sections.
- Citations are part numbers, not printed page numbers, which the Markdown may not have.
- A summary of notes loses detail. If the model fails partway, the notes so far are lost.
- Blanked results mean an agent may need to read a part again, with another y/n.
