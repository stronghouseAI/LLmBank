"""tools/convert_book.py: rebuilding Markdown from the positioned text of a PDF."""

from pathlib import Path

import convert_book
import pytest
from book_layout import Piece, Row, line_text, rebuild

SIZE = 10.0


def words(text, base=0.0, x=50.0, size=SIZE, font="Body", mono=False) -> Piece:
    return Piece(text, size, x, x + len(text) * size * 0.5, base, font, mono)


def run(*parts: tuple[str, float]) -> list[Piece]:
    """Pieces set end to end; a lift of 4 is a power, -2 an index, 0 normal text."""
    pieces, x = [], 50.0
    for text, lift in parts:
        size = 7.0 if lift else SIZE
        pieces.append(words(text, base=100 - lift, x=x, size=size))
        x = pieces[-1].x1
    return pieces


def page(*texts: str, foot: str | None = None) -> list[list[Piece]]:
    lines = [[words(text, base=100 + 12 * i)] for i, text in enumerate(texts)]
    return lines + ([[words(foot, base=700)]] if foot else [])


# ---------- powers ----------


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ([("ideally take 2", 0), ("256", 4), (" operations", 0)], "ideally take 2^256 operations"),
        (
            [("2", 0), ("220", 4), (" × 2", 0), ("31", 4), (" = 2", 0), ("251", 4)],  # noqa: RUF001
            "2^220 × 2^31 = 2^251",  # noqa: RUF001
        ),
        ([("2", 0), ("n-1", 4), (" keys", 0)], "2^(n-1) keys"),
        ([("x", 0), ("2", 4), ("y", 0)], "x^(2)y"),
        ([("P", 0), ("1", -2), (" and P", 0), ("2", -2)], "P_1 and P_2"),
        ([("the 4", 0), ("th", 4), (" round", 0)], "the 4th round"),
        ([("1", 4), ("A note", 0)], "1 A note"),
    ],
)
def test_raised_and_lowered_text(parts, expected):
    assert line_text(Row(0, run(*parts))) == expected


def test_a_power_split_into_its_own_line_is_rejoined():
    first, power, rest = run(("take 2", 0), ("256", 4), (" operations", 0))
    book = rebuild([[[first], [power], [rest]]])
    assert book.markdown == "take 2^256 operations\n"
    assert book.powers == ["take 2^256 operations"]


# ---------- paragraphs ----------


def test_lines_join_and_hyphens_follow_the_rest_of_the_book():
    lines = page(
        "We use encryption in a misuse-resistant mode",
        "because encryp-",
        "tion that is not misuse-",
        "resistant can fail.",
    )
    assert rebuild([lines]).markdown == (
        "We use encryption in a misuse-resistant mode because encryption that is not "
        "misuse-resistant can fail.\n"
    )


def test_an_indented_line_starts_a_paragraph_and_pages_join():
    lines = page("One paragraph ends here.", "Another starts and goes on")
    lines[1] = [words("Another starts and goes on", base=112, x=65)]
    text = rebuild([lines, page("across the page.")]).markdown
    assert text == "One paragraph ends here.\n\nAnother starts and goes on across the page.\n"


def test_bullets_become_a_list():
    text = rebuild([page("• First point", "• Second point")]).markdown
    assert text == "- First point\n\n- Second point\n"


# ---------- code, headings, figures and page titles ----------


def test_code_keeps_indentation_and_its_comments_are_not_headings():
    code = ["for i in range(256):", "# swap S[i] and S[j]", "S[i], S[j] = S[j], S[i]"]
    lines = page("Here is some code to look at:")
    for index, (text, x) in enumerate(zip(code, (50, 70, 70), strict=True), start=1):
        lines.append([words(text, base=100 + 12 * index, x=x, mono=True)])
    assert rebuild([lines]).markdown.endswith(
        "```\nfor i in range(256):\n    # swap S[i] and S[j]\n    S[i], S[j] = S[j], S[i]\n```\n"
    )


def test_larger_text_is_a_heading_and_a_large_first_letter_is_not():
    lines = [
        [words("Stream Ciphers", base=50, size=24)],
        [words("S", base=110, size=40)],
        [words("ymmetric ciphers can be either block or stream ciphers.", base=100)],
    ]
    assert rebuild([lines]).markdown == (
        "# Stream Ciphers\n\nSymmetric ciphers can be either block or stream ciphers.\n"
    )


def figure_page() -> list[list[Piece]]:
    small = [words(text, 200 + 9 * i, 90, 7, "Labels") for i, text in enumerate(["Guess", "K"])]
    return [
        [words("Only part of the key is needed, as the drawing shows.", base=100)],
        [words("This smaller note is a whole sentence and has to stay in place.", 150, size=8)],
        *([label] for label in small),
        [words("Figure 5-13: The attack on Salsa20/8", base=230, font="Caption")],
        [words("In the actual attack we guess 220 bits.", base=250)],
    ]


def test_words_in_a_figure_leave_the_prose_but_are_kept():
    book = rebuild([figure_page()])
    blocks = book.markdown.strip().split("\n\n")
    assert blocks[1].startswith("This smaller note") and book.figures == 1
    assert blocks[2:] == [
        "Figure 5-13: The attack on Salsa20/8",
        "*[Words in the figure: Guess · K]*",
        "In the actual attack we guess 220 bits.",
    ]


def test_a_sentence_about_a_figure_is_not_a_caption():
    text = rebuild([page("The attack shown in", "Figure 5-3 works on four rounds.")]).markdown
    assert text == "The attack shown in Figure 5-3 works on four rounds.\n"


def test_page_titles_and_numbers_are_left_out_but_text_is_not():
    pages = [page(f"Text number {n} of", "the book.", foot=f"Stream Ciphers {n}") for n in "789"]
    pages.append(page("Last text.", foot="A line that appears only once"))
    book = rebuild(pages)
    assert "Stream Ciphers" not in book.markdown and book.page_titles == 3
    assert "A line that appears only once" in book.markdown


# ---------- files ----------


def test_finds_one_pdf_and_explains_otherwise(tmp_path: Path):
    for name in ("Serious Cryptography.pdf", "Serious Python.PDF", "notes.md"):
        (tmp_path / name).write_text(name)
    assert convert_book.find_pdf(tmp_path, "serious crypto").name == "Serious Cryptography.pdf"
    with pytest.raises(convert_book.ConvertError, match="2 PDFs match"):
        convert_book.find_pdf(tmp_path, "serious")
    with pytest.raises(convert_book.ConvertError, match="None of the 2 PDFs"):
        convert_book.find_pdf(tmp_path, "notes")


def test_never_overwrites_unless_asked(tmp_path: Path, monkeypatch):
    (tmp_path / "Book.pdf").write_text("pdf")
    out = tmp_path / "out"
    monkeypatch.setattr(convert_book, "read_pages", lambda _path: [page("New text. " * 20)])
    assert "Saved:" in convert_book.convert("book", tmp_path, out, False, tmp_path / "old")
    (out / "Book.md").write_text("mine")
    with pytest.raises(convert_book.ConvertError, match="already exists"):
        convert_book.convert("book", tmp_path, out, False, tmp_path / "old")
    assert (out / "Book.md").read_text() == "mine"
    convert_book.convert("book", tmp_path, out, True, tmp_path / "old")
    assert "New text." in (out / "Book.md").read_text()
    assert (tmp_path / "Book.pdf").read_text() == "pdf"


def test_scanned_books_are_reported(tmp_path: Path, monkeypatch):
    (tmp_path / "Scan.pdf").write_text("pdf")
    monkeypatch.setattr(convert_book, "read_pages", lambda _path: [page("x")] * 5)
    with pytest.raises(convert_book.ConvertError, match="scanned"):
        convert_book.convert("scan", tmp_path, tmp_path / "out", False, tmp_path / "old")
    assert not (tmp_path / "out").exists()


def test_a_book_that_lost_words_is_not_saved(tmp_path: Path, monkeypatch):
    (tmp_path / "Book.pdf").write_text("pdf")
    old = tmp_path / "old"
    old.mkdir()
    (old / "Book.md").write_text("word " * 100)
    monkeypatch.setattr(convert_book, "read_pages", lambda _path: [page("word " * 60)])
    with pytest.raises(convert_book.ConvertError, match="only 60% of the words"):
        convert_book.convert("book", tmp_path, tmp_path / "out", False, old)
    monkeypatch.setattr(convert_book, "read_pages", lambda _path: [page("word " * 97)])
    assert "97%" in convert_book.convert("book", tmp_path, tmp_path / "out", False, old)


def test_each_goes_on_after_a_failure(tmp_path: Path, monkeypatch, capsys):
    (tmp_path / "Good.pdf").write_text("pdf")
    monkeypatch.setenv("STRONGHOUSE_BOOKS_DIR", str(tmp_path / "old"))
    monkeypatch.setattr(convert_book, "read_pages", lambda _path: [page("New text. " * 20)])
    out = tmp_path / "out"
    argv = ["x", "--each", "missing", "good", "--from", str(tmp_path), "--to", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    assert convert_book.main() == 1
    printed = capsys.readouterr().out
    assert "Converted 1 of 2 books." in printed and "Not converted: missing" in printed
    assert (out / "Good.md").exists()
