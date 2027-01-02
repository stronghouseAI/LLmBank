# 0026: Read one copy of each book, the newly converted one

Date: 2027-01-01. Status: accepted.

## Context

Books converted again with `tools/convert_book.py` (ADR 0025) go to
`~/Documents/books-converted`, and the old Markdown stays in `~/Documents/ingest`. Agents
and the book check would read both, or keep reading the old text with its lost powers.

## Decision

- `services/converted_books.py` swaps any Markdown book for the converted copy with the same
  title (file name). `find_passages`, the book check and `shai read` all use it. Books
  without a converted copy are read as before, so people keep naming the same folder.
- Search results name the file they came from and say how many books were converted ones.
- The book check's notes match by title, so they carry over. The new file has another size,
  so the book is checked again and its part numbers are refreshed.
- Since the copy is used automatically, the converter does not save a book that has less
  than 85% of the words of its old Markdown.
- `summarize_file` and `read_file` open exactly the file they are given.

## Alternatives

- **Pointing everything at the new folder.** Books not converted yet would disappear.
- **Overwriting or moving the old files.** They are the person's, and the way back if a
  conversion turns out badly. Deleting a converted file brings the old one back.

## Consequences

- A converted book must keep its title. Two different books with one title count as one.
- Part numbers cited before a conversion do not fit the new copy.
