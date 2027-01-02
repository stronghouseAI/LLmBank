"""`shai read`: finding Markdown files by name and laying them out for the terminal."""

import time
from pathlib import Path

import pytest

from stronghouse.cli import commands, prompting, reader
from stronghouse.config import load_settings
from stronghouse.core.markdown_inline import Span, line_width, parse_inline
from stronghouse.core.markdown_view import layout


def shown(text: str, width: int = 80) -> list[str]:
    return ["".join(span.text for span in line).rstrip() for line in layout(text, width)]


def styles_of(text: str, words: str) -> tuple[str, ...]:
    return next(s.styles for line in layout(text, 80) for s in line if words in s.text)


# ---------- layout ----------


def test_symbols_become_styles():
    assert parse_inline("a **b** *c* `d`") == [
        Span("a "), Span("b", ("bold",)), Span(" "), Span("c", ("italic",)), Span(" "),
        Span("d", ("cyan",)),
    ]  # fmt: skip


@pytest.mark.parametrize(
    "text", ["__init__ and __name__", "f(*args, **kwargs)", "2*3*4", "a * b * c", "snake_case_name"]
)
def test_code_in_prose_keeps_its_symbols(text):
    assert "".join(span.text for span in parse_inline(text)) == text


def test_links_images_and_entities():
    text = "".join(
        s.text for s in parse_inline("[site](https://a.b) [x](#y) ![Fig 1](i.png) &amp;")
    )
    assert text == "site (https://a.b) x [image: Fig 1] &"


def test_long_lines_wrap_and_list_items_hang():
    lines = shown("- " + "word " * 40, 40)
    assert len(lines) > 3 and all(len(line) <= 40 for line in lines)
    assert lines[0].startswith("• word") and lines[1].startswith("  word")


def test_nested_and_numbered_and_task_lists():
    assert shown("- a\n  - b\n1. c\n- [x] d") == ["• a", "  • b", "1. c", "☑ d"]


def test_fenced_code_is_left_alone():
    assert shown("```python\n# note\nx = '**a**'\n```\ntext") == [
        "    # note", "    x = '**a**'", "text",
    ]  # fmt: skip


def test_a_stray_fence_does_not_swallow_the_rest():
    assert shown("```\n**after**")[-1] == "after"


def test_tables_fit_the_width():
    table = "| Name | What |\n|---|---|\n| a | " + "long words " * 20 + "|\n| b | ✅ |"
    lines = layout(table, 50)
    assert len({line_width(line) for line in lines}) == 1 and line_width(lines[0]) <= 50


BOOK = """# Serious Cryptography

# Nonce Reuse
The most common failure seen with stream ciphers is an amateur mistake: it occurs when a
nonce is reused more than once with the same key, unless a misuse-
resistant cipher is used.
100
# decrypt using the encrypt function
ctr = Counter.new(128, initial_value=nonce)
aes = AES.new(k, AES.MODE_CTR, counter=ctr)
# Print the result
print(p)
"""


def test_book_comments_are_not_headings():
    for comment in ("# decrypt using the encrypt function", "# Print the result"):
        assert styles_of(BOOK, comment) == ("cyan",)
    assert styles_of(BOOK, "Nonce Reuse") == ("bold", "brass")


def test_book_lines_join_but_code_lines_do_not():
    lines = shown(BOOK, 200)
    assert any("amateur mistake: it occurs when a nonce is reused" in line for line in lines)
    assert any("misuse-resistant cipher" in line for line in lines)
    assert "    aes = AES.new(k, AES.MODE_CTR, counter=ctr)" in lines
    assert "100" in lines


def test_unmarked_code_keeps_its_indentation():
    code = [
        "for i in range(256):",
        "    j = (j + S[i]) % 256",
        "    # swap S[i] and S[j]",
        "    S[i], S[j] = S[j], S[i]",
        'print "done %d times" % i',
        "# start over",
        "i = 0",
    ]
    assert shown("Text first.\n" + "\n".join(code))[1:] == ["    " + line for line in code]


@pytest.mark.parametrize("piece", ["**a ", "[", "a(", "_a ", "*a ", "![", "` `` ``` "])
def test_stray_symbols_stay_fast(piece):
    started = time.monotonic()
    layout(piece * 5000, 80)
    assert time.monotonic() - started < 5


def test_no_words_are_lost():
    text = "".join("".join(line) for line in shown(BOOK))
    for word in BOOK.replace("misuse-\n", "misuse-").split():
        assert word == "#" or word in text


def test_control_characters_cannot_reach_the_terminal():
    text = "a\x1b]0;title\x07 `\x1b[2J` &#27;[2J\x9b2J\n\n```\n\x1b[2J\n```"
    assert not any(char in "".join(shown(text)) for char in "\x1b\x07\x9b")


# As pasted by phil from a real converted book; line ends are a reconstruction.
REAL_PAGE = """After four rounds, differences look random to a human observer, and they are
also almost random statistically as well, as shown here:
d93bed6d a267bf47 760c2f9f 4a41d54b
0e03d792 7340e010 119e6aa00 e90186af
If the key can be recovered by performing any fewer than 2256 operations, the cipher
Stream Ciphers 99

100 Chapter 5
bias if you have the correct guess of the partial key; hence, the bias serves as it.
4 rounds
Bias here
Guess
part of K
Figure 5-13: The principle of the attack on Salsa20/8
In the actual attack on Salsa20/8, in order to determine the correct guess, we need
to guess 220 bits of the key.
"""


def test_real_page_marks_and_figure_words_are_dimmed():
    for words in ("Stream Ciphers 99", "100 Chapter 5", "Bias here", "part of K"):
        assert styles_of(REAL_PAGE, words) == ("dim",)


def test_real_page_keeps_hex_rows_and_captions_apart():
    lines = shown(REAL_PAGE, 200)
    assert "    d93bed6d a267bf47 760c2f9f 4a41d54b" in lines
    assert "Figure 5-13: The principle of the attack on Salsa20/8" in lines


def test_lost_exponents_are_not_guessed():
    assert "fewer than 2256 operations" in " ".join(shown(REAL_PAGE))


def test_short_lines_without_a_figure_are_normal_text():
    assert styles_of("Roses are red\nViolets are blue\nSugar is sweet", "Violets") == ()


# ---------- the command ----------


@pytest.fixture
def shai_read(tmp_path: Path, capsys, monkeypatch):
    books = tmp_path / "books"
    books.mkdir()
    (books / "A Bug Hunter\u2019s Diary.md").write_text("# Diary\n\n**Day one**")
    (books / "Linux Basics for Hackers.md").write_text("kali")
    (books / "Linux Basics.md").write_text("basics")
    (books / "Long.md").write_text("first line\n" + "x" * 5000 + "\n" + "second " * 500)
    env = {"STRONGHOUSE_DATA_DIR": str(tmp_path), "STRONGHOUSE_READ_DIRS": str(books)}
    settings = load_settings(env)

    def run(*argv: str, answer: str = "") -> tuple[int, str]:
        monkeypatch.setattr(prompting, "prompt_user", lambda _prompt: answer)
        code = commands.run(["read", *argv], settings)  # no api: it must not need the app
        output = capsys.readouterr()
        return code, output.out + output.err

    return run, books


def test_opens_by_words_of_the_name(shai_read):
    run, books = shai_read
    before = {path: path.read_bytes() for path in books.iterdir()}
    code, out = run("bug", "hunters")
    assert code == 0 and "Day one" in out and "**" not in out
    assert {path: path.read_bytes() for path in books.iterdir()} == before


def test_exact_name_wins_and_several_matches_ask(shai_read):
    run, _ = shai_read
    assert "basics" in run("linux basics")[1]
    code, out = run("linux", answer="1")
    assert code == 0 and "Linux Basics for Hackers" in out
    assert run("linux", answer="9")[0] == 1
    assert run(answer="")[0] == 0  # Enter cancels


def test_the_same_book_in_two_folders_is_not_asked_about(shai_read):
    run, books = shai_read
    (books / "copy").mkdir()
    copy = books / "copy" / "Long.md"
    copy.write_bytes((books / "Long.md").read_bytes())
    code, out = run("long")
    assert code == 0 and "first line" in out
    copy.write_text("a different edition")
    code, out = run("long", answer="")
    assert code == 0 and " 2  Long" in out


def test_opens_a_path_with_the_apostrophe_typed_plainly(shai_read):
    run, books = shai_read
    assert "Day one" in run(f"{books}/A Bug Hunter's Diary.md")[1]


def test_missing_files_and_binary_files_explain_themselves(shai_read):
    run, books = shai_read
    code, out = run("cooking")
    assert code == 1 and "cooking" in out and "Looked in" in out
    (books / "Broken.md").write_bytes(b"\0\1")
    code, out = run("broken")
    assert code == 1 and "not a text file" in out


def test_part_matches_the_agents_numbering(shai_read):
    run, _ = shai_read
    code, out = run("long", "--part", "2")
    assert code == 0 and "part 2 of 2" in out and "first line" not in out
    code, out = run("long", "--part", "3")
    assert code == 1 and "parts 1 to 2" in out


def test_long_text_goes_through_less_in_a_terminal(monkeypatch, tmp_path):
    fake = tmp_path / "less"
    fake.write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/args\ncat > {tmp_path}/shown\n')
    fake.chmod(0o755)
    monkeypatch.setattr(reader.shutil, "which", lambda _name: str(fake))
    monkeypatch.setattr(reader.sys.stdout, "isatty", lambda: True, raising=False)
    reader._show("héllo\n")
    assert (tmp_path / "shown").read_text() == "héllo\n"
    assert "-R" in (tmp_path / "args").read_text()
