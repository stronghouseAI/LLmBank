# 0024: Read Markdown files in the terminal

Date: 2026-12-31. Status: accepted.

## Context

Agents save summaries as Markdown and phil keeps about 180 books as Markdown. Shown with
`cat`, both are full of symbols and unwrapped lines. The books were converted from PDF:
code is not marked as code, code comments look like headings, and page numbers sit in the
text. Their file names are long, with spaces and apostrophes.

## Decision

- `shai read WORDS` finds a file by words from its name in the Desktop and Documents
  folders (`STRONGHOUSE_READ_DIRS`) and the job answers. If several match, it asks which.
- It reads the file directly, without the background app, and pages it through `less`.
- The layout is our own code (`core/markdown_view.py`), with rules for converted books:
  a `# ...` line that starts in lower case, looks like code or touches a line of code is
  shown as code; short lines and lines that look like code are not joined; page
  numbers, running titles and words spilled out of a figure are dimmed.
- The same book saved in two folders (same name and contents) counts as one file.
- Files are never changed, and a wrong guess only affects looks. The only things not shown
  are Markdown symbols, code language labels and links to places other than the web.
- `--part N` uses the same parts as `find_passages`, so an agent's citation can be opened.
- Control characters are removed, so a file cannot send commands to the terminal.

## Alternatives

- **The `rich` library, `glow` or `bat`.** Good with tidy Markdown, but they trust the
  headings and join lines of unmarked code, which is what makes these books hard to read.
  They would also add dependencies or another program to install.
- **Cleaning up the book files.** It risks damaging the only copy on a wrong guess, and
  changes the part numbers agents cite. It could be added later, writing copies.

## Consequences

- Only common Markdown is handled. Nested tables, footnotes and HTML show as written.
- Powers that lost their superscript in the conversion ("2256" for 2^256) are shown as they
  are in the file. They cannot be told apart from real numbers, so guessing could make the
  text wrong. Only converting again from the original PDF can bring them back (ADR 0025).
- The guesses are tuned on short excerpts of the books, not the whole collection.
