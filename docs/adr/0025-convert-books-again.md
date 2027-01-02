# 0025: Convert PDF books to Markdown again, keeping powers

Date: 2027-01-01. Status: accepted, to be proven on one real book before converting more.

## Context

phil's Markdown books lost their raised numbers: "2^256 operations" became "2256
operations", which misleads the reader and any agent searching the books. The loss is in
the files, so it cannot be repaired from them. phil still has the PDFs.

## Decision

- `tools/convert_book.py` converts one book per run, into a separate folder. It never
  changes the PDF and refuses to write over a file unless told `--replace`.
- Powers and indexes are recognised by size and height and written as `2^256`, `2^(n-1)`
  and `P_1`, which people and models both read correctly.
- Fixed-width text becomes a code block, larger text a heading. Words inside a drawing
  are moved below its caption in one marked line, not deleted.
- Page numbers and titles repeated at page edges are left out, and counted in the report.
- The report shows some of the powers it found, so a person can check them by eye.
- It is a helper outside the app. Its one dependency, PyMuPDF, is pinned in the script and
  installed by `uv` in its own environment, so the app's dependencies do not change.

## Alternatives

- **Guessing the powers in the old files.** "2256" can also be a real number.
- **`pdftotext`.** Simple, but it drops the height and font, which is where powers are.
- **Converters based on AI models.** Slower and heavy for 180 books, and they can invent text.

## Consequences

- PyMuPDF is licensed under the AGPL. That is fine for a personal helper; check it before
  ever shipping this inside the app.
- Tables are not rebuilt, stacked fractions are flattened and scanned books are refused.
- New files have different part numbers, so older citations do not match them.
