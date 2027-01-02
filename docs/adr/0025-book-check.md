# 0025: A weekly check for out-of-date book advice

Date: 2027-01-01. Status: accepted.

## Context

phil's 180 or so technical books go back to Windows XP, PHP 5 and Ubuntu 10.04, and old
security advice can do harm. phil wants a weekly agent that flags what is critically out of
date, and chose to let it run without y/n, limited to reading the books, visiting approved
sites and writing to its own notes folder. Every other agent still asks each time. The
office box has a context of 8,192 tokens, one request at a time, and is not always on.
General web search was refused there, and the model adds facts from memory.

## Decision

- **Not an agent with tools.** `services/book_checker.py` decides which book is read, which
  address is opened and what is written. The model has no tools and answers one question
  about two texts. A web page has nothing to widen, because nothing it says picks an action.
- **Exact addresses, not sites.** `core/freshness_sources.py` lists every address.
  `ApprovedWeb` refuses any other, follows no redirects, sends no data, and is off in
  private mode. Adding one takes a pull request.
- **One writable folder.** `NotesFolder` takes plain file names only and replaces links
  instead of writing through them. The book files are only ever opened for reading.
- **Support dates without the model.** Versions named in a title, or mentioned often, are
  compared by code with endoflife.date.
- **Advice by quotes only.** For each subject the model picks one sentence from the book and
  one from the official page. shai keeps the point only if both are really there and on the
  subject. Notes hold those quotes, a fixed headline, the link and the date, and no sentence
  written by the model.
- **Weekly inside the app, off by default.** A check is due 7 days after the last one
  finished. It starts when a model is loaded and nobody has used it for 5 minutes, which
  llama-server's `/slots` tells for every client, its own web page included. It waits again
  if the person comes back. It never loads a model itself.
- Agents see the notes in `find_passages` and `summarize_file` results.

## Alternatives

- **A systemd timer.** It would catch up after the box was off, but would not know if a model
  is loaded or in use, and would start shai without the settings in `~/.bashrc`.
- **Letting an agent loose with web skills and no questions.** The limits would then rest on
  the prompt.
- **Editing the books.** The author's words and the corrections could not be told apart.

## Consequences

- It only finds what is on the list: 18 products and 8 subjects at first. "Nothing found"
  does not mean a book is current, and the notes file says so.
- Whether a passage really recommends the old way is still the model's judgement. The quotes
  let the person check it, and the report lists every answer, "still fine" included.
- Five books a week takes most of a year for the whole collection; `run --books N` is faster.
- A question sent while the check is mid-answer waits for that one answer to finish.
- Notes are matched by book title, so they survive a new conversion that keeps the title. A
  book whose file size changed is checked again.
- A subject whose page cannot be read is reported and keeps its earlier note.
