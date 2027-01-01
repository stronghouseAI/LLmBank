"""`shai read`: show a Markdown file nicely formatted in the terminal.

Reads the file directly, so it works without the background app or a loaded model.
The file is never changed. See docs/adr/0024-markdown-reader.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from stronghouse.cli import prompting
from stronghouse.cli.render import paint
from stronghouse.config import Settings
from stronghouse.core.log_view import shorten_home
from stronghouse.core.markdown_inline import Line
from stronghouse.core.markdown_view import layout
from stronghouse.core.text_parts import part_starts, part_text
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.markdown_files import markdown_files, matching, without_copies
from stronghouse.services.skills.common import SkillError
from stronghouse.services.skills.files import READ_PART_CHARS
from stronghouse.services.skills.text_files import existing_file, is_text, read_text

MAX_WIDTH = 90  # longer lines are hard to follow, however wide the window is
MAX_CHOICES = 20
_LESS_PROMPT = "space next page, b back, /word searches, q quits ?pB(%pB\\%)."


class ReadError(RuntimeError):
    """The file could not be shown; the message is for the person."""


def add_read_command(commands: argparse._SubParsersAction) -> None:
    read = commands.add_parser("read", help="show a Markdown file nicely formatted")
    read.add_argument("name", nargs="*", help="words from the file name, or a path")
    read.add_argument("--part", type=int, metavar="N", help="only part N, as agents cite books")


def read(args: argparse.Namespace, settings: Settings) -> None:
    """Find the file, lay it out and page it.

    Raises:
        ReadError: if nothing matches or the file cannot be read as text.
    """
    try:
        path = _find(" ".join(args.name).strip(), settings)
        if path is None:
            return
        if not is_text(path):
            raise ReadError(f"{path.name} is not a text file.")
        text = read_text(path)
    except (OSError, SkillError) as error:
        raise ReadError(str(error)) from error
    note = ""
    if args.part is not None:
        text, note = _one_part(text, args.part)
    width = min(shutil.get_terminal_size().columns, MAX_WIDTH)
    header = paint(_short(path) + note, "dim")
    _show("\n".join([header, "", *map(_painted, layout(text, width))]) + "\n")


def _find(query: str, settings: Settings) -> Path | None:
    """The one file meant, asking if several match; None if the person picks none."""
    typed = Path(query).expanduser()
    if query and ("/" in query or typed.is_file()):
        return existing_file(typed)
    folders = [*settings.read_dirs, settings.jobs_output_dir]
    places = ", ".join(_short(folder) for folder in folders)
    found = markdown_files(folders)
    found = ConvertedBooks(settings.converted_books_dir).prefer(found)
    matches = without_copies(matching(found, query) if query else found)
    if not matches:
        wanted = f'has "{query}" in its name' if query else "was found"
        raise ReadError(f"No Markdown file {wanted}. Looked in: {places}. A full path works too.")
    return matches[0] if query and len(matches) == 1 else _choose(matches)


def _choose(files: list[Path]) -> Path | None:
    shown = files[:MAX_CHOICES]
    for number, path in enumerate(shown, start=1):
        print(f"{number:>3}  {paint(path.stem, 'bold')}  {paint(_short(path.parent), 'dim')}")
    if len(files) > len(shown):
        hidden = len(files) - len(shown)
        print(paint(f"     and {hidden} older. Narrow it down: shai read WORDS", "dim"))
    try:
        answer = prompting.prompt_user(paint("Which one? (number, Enter to cancel) ", "yellow"))
    except EOFError:
        return None
    answer = answer.strip()
    if not answer:
        return None
    if not answer.isdecimal() or not 1 <= int(answer) <= len(shown):
        raise ReadError(f"Pick a number from 1 to {len(shown)}.")
    return shown[int(answer) - 1]


def _one_part(text: str, number: int) -> tuple[str, str]:
    starts = part_starts(text, READ_PART_CHARS)
    if not 1 <= number <= len(starts):
        raise ReadError(f"This file has parts 1 to {len(starts)}.")
    return part_text(text, starts, number), f"  (part {number} of {len(starts)})"


def _short(path: Path) -> str:
    return shorten_home(str(path), str(Path.home()))


def _painted(line: Line) -> str:
    return "".join(paint(span.text, *span.styles) for span in line).rstrip()


def _show(text: str) -> None:
    """Page through `less` in a terminal; print when piped or without `less`."""
    less = shutil.which("less") if sys.stdout.isatty() else None
    if less is None:
        print(text, end="")
        return
    # -R keeps colours, -F skips paging when it all fits. LESSHISTFILE=- keeps searches
    # typed inside a book out of ~/.lesshst.
    pager = subprocess.Popen(
        [less, "-R", "-F", f"-Ps{_LESS_PROMPT}"],
        stdin=subprocess.PIPE,
        env={**os.environ, "LESSHISTFILE": "-", "LESSCHARSET": "utf-8"},
    )
    try:
        assert pager.stdin is not None
        with pager.stdin as pipe:
            pipe.write(text.encode("utf-8", errors="replace"))
    except (BrokenPipeError, KeyboardInterrupt):
        pass  # the person quit before the end
    while True:
        try:
            pager.wait()
            return
        except KeyboardInterrupt:
            pass  # Ctrl+C belongs to less; leaving now would garble the terminal
