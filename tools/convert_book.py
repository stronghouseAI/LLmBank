# /// script
# requires-python = ">=3.12"
# dependencies = ["pymupdf==2.3", "stronghouse"]
#
# [tool.uv.sources]
# stronghouse = { path = "..", editable = true }
# ///
"""Convert one PDF book to Markdown, keeping powers (2^256) and marking code as code.

    uv run tools/convert_book.py serious cryptography

Finds the PDF by words from its name in ~/Documents/books and writes the Markdown to
~/Documents/books-converted. The PDF and any existing Markdown are never changed.
Everything runs on this computer. See docs/adr/0025-convert-books-again.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from book_layout import Book, Piece, rebuild

from stronghouse.services.markdown_files import matching, without_copies

SOURCE = Path("~/Documents/books")
OUTPUT = Path("~/Documents/books-converted")
SHOWN_POWERS = 8
MIN_CHARS_PER_PAGE = 100  # fewer than this and the PDF is probably scanned pictures


class ConvertError(RuntimeError):
    """The book could not be converted; the message is for the person."""


def find_pdf(folder: Path, query: str) -> Path:
    if not folder.is_dir():
        raise ConvertError(f"{folder} is not a folder. Name another one with --from.")
    pdfs = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".pdf" and p.is_file())
    found = without_copies(matching(pdfs, query))
    if len(found) == 1:
        return found[0]
    if not found:
        raise ConvertError(f'None of the {len(pdfs)} PDFs in {folder} has "{query}" in its name.')
    names = "\n".join(f"  {path.relative_to(folder)}" for path in found[:20])
    raise ConvertError(f"{len(found)} PDFs match. Add more words of the name:\n{names}")


def read_pages(path: Path) -> Iterator[list[list[Piece]]]:
    """Each page as lines of positioned text."""
    import pymupdf

    flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP
    try:
        document = pymupdf.open(path)
    except (RuntimeError, ValueError) as error:
        raise ConvertError(f"{path.name} could not be opened: {error}") from error
    with document:
        if document.needs_pass:
            raise ConvertError(f"{path.name} is locked with a password.")
        for page in document:
            blocks = page.get_text("dict", flags=flags)["blocks"]
            yield [
                [_piece(span, pymupdf) for span in line["spans"] if span["text"]]
                for block in blocks
                for line in block.get("lines", [])
                if line["dir"][0] > 0.9  # leave out text printed sideways
            ]


def _piece(span: dict, pymupdf) -> Piece:
    font = span["font"]
    return Piece(
        text=span["text"].replace("\u00a0", " "),
        size=span["size"],
        x0=span["bbox"][0],
        x1=span["bbox"][2],
        base=span["origin"][1],
        font=font.split("-")[0],
        mono=bool(span["flags"] & pymupdf.TEXT_FONT_MONOSPACED) or _named_mono(font),
        bold=bool(span["flags"] & pymupdf.TEXT_FONT_BOLD),
    )


def _named_mono(font: str) -> bool:
    return any(word in font.lower() for word in ("mono", "courier", "typewriter", "consol"))


def write_new(path: Path, text: str, replace: bool) -> None:
    """Write the book in one step, refusing to touch a file that is already there."""
    if path.exists() and not replace:
        raise ConvertError(f"{path} already exists. Add --replace to write it again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    unfinished.write_text(text, encoding="utf-8")
    os.replace(unfinished, path)


def report(path: Path, pages: int, book: Book) -> str:
    lines = [
        f"Saved: {path}",
        f"Pages: {pages}. Page titles and numbers left out: {book.page_titles}."
        f" Figures: {book.figures}.",
        f"Powers found: {len(book.powers)}",
    ]
    step = max(1, len(book.powers) // SHOWN_POWERS)
    lines += [f"  ... {example}" for example in book.powers[::step][:SHOWN_POWERS]]
    return "\n".join(lines)


def convert(query: str, source: Path, output: Path, replace: bool) -> str:
    pdf = find_pdf(source, query)
    target = output / f"{pdf.stem}.md"
    if target.exists() and not replace:
        raise ConvertError(f"{target} already exists. Add --replace to write it again.")
    print(f"Converting {pdf.name} ...", flush=True)
    pages = list(read_pages(pdf))
    book = rebuild(pages)
    if len(book.markdown) < MIN_CHARS_PER_PAGE * len(pages):
        raise ConvertError("This PDF has almost no text. It is probably scanned pictures.")
    write_new(target, book.markdown, replace)
    return report(target, len(pages), book)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert one PDF book to Markdown.")
    parser.add_argument("name", nargs="+", help="words from the PDF's name")
    parser.add_argument("--from", dest="source", type=Path, default=SOURCE, help="PDF folder")
    parser.add_argument("--to", type=Path, default=OUTPUT, help="folder for the Markdown")
    parser.add_argument("--replace", action="store_true", help="write over an earlier conversion")
    args = parser.parse_args()
    source, output = args.source.expanduser(), args.to.expanduser()
    try:
        print(convert(" ".join(args.name), source, output, args.replace))
    except (ConvertError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
