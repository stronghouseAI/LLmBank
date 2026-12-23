# 0021: Project notes by direct Markdown, no vector store

## Status
Accepted

## Context
The owner wants a model to answer from a small set of their own `.md` files, one
project at a time, on a machine whose memory the chat model already fills.

## Decision
A project is a folder of Markdown under the data directory. The terminal chat sends
all of it while it fits in half the context, otherwise the heading-sections that best
match the latest questions by rare-word overlap. No embeddings, index or new dependency.

## Consequences
Easy to inspect and edit, always current. Matching is by words, not meaning, so a
question worded unlike the notes can miss in a large project. Projects stay narrow by
design; embeddings can be added later if that limit bites. The web UI does not use it.
