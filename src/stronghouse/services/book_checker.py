"""The weekly check for out-of-date advice in a person's Markdown books.

Runs without asking y/n, so it has no tools at all: this code decides which book is
read, which approved address is opened and which note is written. The model only answers
one question about two texts, and its answer is checked. See docs/adr/0025-book-check.md.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

from stronghouse.core import book_points
from stronghouse.core.book_points import CheckedBook, Judgement, Point
from stronghouse.core.book_queue import BookRecord, is_due, pick_books
from stronghouse.core.freshness_sources import PRODUCTS, TOPICS, Product, Topic
from stronghouse.core.lifecycle import end_of_support, parse_releases, versions_used
from stronghouse.core.passages import PassageRanker, passage_from
from stronghouse.core.privacy import PRIVATE_ON
from stronghouse.core.text_parts import part_at, part_starts
from stronghouse.services.approved_web import ApprovedWeb, SourceUnavailable
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.engine import (
    ContextFullError,
    EngineActivity,
    EngineError,
    EngineState,
    EngineStatus,
)
from stronghouse.services.idle_watch import IdleWatch
from stronghouse.services.notes_folder import NotesError, NotesFolder
from stronghouse.services.skills.common import SkillError
from stronghouse.services.skills.files import READ_PART_CHARS
from stronghouse.services.skills.text_files import read_text, walk_files

log = logging.getLogger(__name__)

BOOK_SUFFIXES = {".md", ".markdown"}
# The model must have been left alone this long before the check uses it.
QUIET_SECONDS = 300.0
TICK_SECONDS = 60.0
BUSY_POLL_SECONDS = 5.0
RETRY_SECONDS = 3600.0  # after a weekly check that could not finish
MAX_VERSION_POINTS = 4  # per book, so a survey of many systems stays readable
BOOK_PASSAGES = 2
PAGE_PASSAGES = 3


class CheckEngine(Protocol):
    def status(self) -> EngineStatus: ...
    def activity(self) -> EngineActivity: ...
    def write_text(self, prompt: str, max_tokens: int) -> str: ...


class CheckError(ValueError):
    """The check cannot start; the message is for the person."""


class _Stopped(Exception):
    """The run must end now; the message says why."""


@dataclass(frozen=True)
class CheckStatus:
    running: bool = False
    message: str = "No check has run since the app started."


class BookChecker:
    def __init__(
        self,
        books_dir: Path,
        notes: NotesFolder,
        engine: CheckEngine,
        open_web: Callable[[], ApprovedWeb],
        is_private: Callable[[], bool],
        notify: Callable[[str, str], None],
        books_per_run: int,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        clock: Callable[[], float] = time.monotonic,
        busy_poll_seconds: float = BUSY_POLL_SECONDS,
        converted: ConvertedBooks | None = None,
    ) -> None:
        self._books_dir = books_dir
        self._notes = notes
        self._engine = engine
        self._open_web = open_web
        self._is_private = is_private
        self._notify = notify
        self._books_per_run = books_per_run
        self._now = now
        self._clock = clock
        self._busy_poll = busy_poll_seconds
        self._converted = converted or ConvertedBooks()
        self._watch = IdleWatch(engine, clock)
        self._retry_at = clock()
        self._lock = threading.Lock()
        self._requested: int | None = None
        self._cancelled = threading.Event()
        self._closing = threading.Event()
        self._wake = threading.Event()
        self._status = CheckStatus()
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> CheckStatus:
        return self._status

    @property
    def notes(self) -> NotesFolder:
        return self._notes

    @property
    def books_dir(self) -> Path:
        return self._books_dir

    # ----- control -----

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._closing.clear()
            self._thread = threading.Thread(target=self._loop, name="book-check", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Stop the worker: the app is closing."""
        self._closing.set()
        self._wake.set()

    def request(self, count: int | None = None) -> None:
        """Start a check now, for the person who asked.

        Raises:
            CheckError: if one is running, no model is ready, or there are no books.
        """
        if self._engine.status().state is not EngineState.READY:
            raise CheckError("The book check needs a loaded model. Load one with: shai load MODEL")
        if not self._books():
            raise CheckError(f"No Markdown books in {self._books_dir}.")
        with self._lock:
            if self._status.running or self._requested is not None:
                raise CheckError("A book check is already running.")
            self._requested = count or self._books_per_run
            self._status = CheckStatus(True, "Starting.")
        self._cancelled.clear()
        self._wake.set()

    def cancel(self) -> bool:
        """Ask a running check to stop. False if none is running."""
        self._cancelled.set()
        return self._status.running

    # ----- worker -----

    def _loop(self) -> None:
        while not self._closing.is_set():
            try:
                self.tick()
            except Exception as error:  # the worker must survive any one bad run
                log.exception("book check error")
                self._retry_at = self._clock() + RETRY_SECONDS
                self._status = CheckStatus(False, f"The last check failed: {error}")
            self._wake.wait(TICK_SECONDS)
            self._wake.clear()

    def tick(self) -> None:
        """Run the check if the person asked for one, or the weekly one if it is time."""
        with self._lock:
            requested, self._requested = self._requested, None
        if requested is not None:
            self._watch.assume_free()
            self._run(requested)
        elif self._weekly_can_start():
            self._cancelled.clear()
            self._run(self._books_per_run)

    def _weekly_can_start(self) -> bool:
        state = self._notes.load()
        return (
            state.weekly
            and is_due(state.last_finished, self._now())
            and self._clock() >= self._retry_at
            and not self._is_private()
            and self._engine.status().state is EngineState.READY
            and self._watch.idle_seconds() >= QUIET_SECONDS
            and bool(self._books())
        )

    def _run(self, count: int) -> None:
        self._status = CheckStatus(True, "Choosing books.")
        done: list[CheckedBook] = []
        stopped: str | None = None
        try:
            self._check_books(count, done)
            self._notes.save_finished(self._now().isoformat(timespec="seconds"))
        except _Stopped as stop:
            stopped = str(stop)
        except (EngineError, httpx.HTTPError) as error:
            stopped = f"the model stopped answering ({error})"
        except (NotesError, OSError) as error:
            stopped = str(error)
        if stopped:
            self._retry_at = self._clock() + RETRY_SECONDS
        self._finish(done, stopped)

    def _finish(self, done: list[CheckedBook], stopped: str | None) -> None:
        new = sum(len(book.new) for book in done)
        summary = book_points.summary_line(len(done), new)
        if stopped:
            summary += f" Stopped early: {stopped}"
        if done and not self._is_private():
            date = self._today()
            self._notes.write_report(date, book_points.render_report(done, date, stopped))
            self._notify("StronghouseAI book check", f"{summary}\nRead it: shai bookcheck report")
        log.info("book check finished", extra={"books": len(done), "new_points": new})
        self._status = CheckStatus(False, summary)

    def _check_books(self, count: int, done: list[CheckedBook]) -> None:
        books = self._books()
        sizes = {title: path.stat().st_size for title, path in books.items()}
        titles = pick_books(sizes, self._notes.load().books, count)
        web = self._open_web()
        for number, title in enumerate(titles, start=1):
            self._status = CheckStatus(True, f"Book {number} of {len(titles)}: {title}")
            self._stop_if_needed()
            try:
                text = read_text(books[title])
            except (OSError, SkillError) as error:
                # Recorded as checked, or one unreadable file would block the queue.
                checked = CheckedBook(title, self._notes.points(title), [], [str(error)])
            else:
                checked = self._check_book(title, text, web)
            if web.nothing_reached:
                raise _Stopped("none of the approved sites could be reached")
            self._stop_if_needed()
            self._save(checked, sizes[title])
            done.append(checked)

    def _save(self, book: CheckedBook, size: int) -> None:
        stamp = self._now().isoformat(timespec="seconds")
        self._notes.write_notes(
            book.title, book_points.render_notes(book.title, book.points, self._today())
        )
        self._notes.save_book(book.title, BookRecord(stamp, size, book.points))

    # ----- one book -----

    def _check_book(self, title: str, text: str, web: ApprovedWeb) -> CheckedBook:
        known = {point.key: point for point in self._notes.points(title)}
        found: list[Point] = []
        problems: list[str] = []
        judged: list[Judgement] = []
        for product in PRODUCTS:
            self._stop_if_needed()
            try:
                point = self._version_point(title, text, product, web)
            except (SourceUnavailable, ValueError) as error:
                problems.append(f"{product.label} versions: {error}")
                # What was known stays; it was not shown to be wrong.
                found += [p for key, p in known.items() if key.startswith(f"{product.slug} ")]
                continue
            if point and len(found) < MAX_VERSION_POINTS:
                found.append(point)
        for topic in TOPICS:
            self._stop_if_needed()
            try:
                point = self._topic_point(title, text, topic, web, judged)
            except (SourceUnavailable, ContextFullError, _Unclear) as error:
                problems.append(f"{topic.headline}: {error}")
                point = known.get(topic.key)
            if point:
                found.append(point)
        points = [
            replace(point, found=known[point.key].found) if point.key in known else point
            for point in found
        ]
        return CheckedBook(
            title, points, [p for p in points if p.key not in known], problems, judged
        )

    def _version_point(
        self, title: str, text: str, product: Product, web: ApprovedWeb
    ) -> Point | None:
        uses = versions_used(product, title, text)
        if not uses:
            return None
        ended = end_of_support(product, uses, parse_releases(web.fetch(product.address)))
        if ended is None:
            return None
        name = f"{product.label} {ended.use.version}"
        part = part_at(part_starts(text, READ_PART_CHARS), ended.use.first_offset)
        mentions = f"{ended.use.mentions} mention{'' if ended.use.mentions == 1 else 's'}"
        return Point(
            key=f"{product.slug} {ended.use.version}",
            headline=f"{name} is no longer supported",
            book_says=f"{mentions} of {name}, the first in this part."
            if ended.use.mentions
            else f"{name} is in the title.",
            part=part,
            now=ended.now,
            page=product.page,
            found=self._today(),
            checked=self._today(),
        )

    def _topic_point(
        self, title: str, text: str, topic: Topic, web: ApprovedWeb, judged: list[Judgement]
    ) -> Point | None:
        passages = [p for p in _best(text, topic.book_query, BOOK_PASSAGES)
                    if topic.book_pattern.search(p)]  # fmt: skip
        if not passages:
            return None
        page = [p for p in _best(web.fetch(topic.address), topic.source_query, PAGE_PASSAGES)
                if topic.source_pattern.search(p)]  # fmt: skip
        if not page:
            raise SourceUnavailable("the page no longer covers this subject")
        book_text, page_text = "\n\n".join(passages), "\n\n".join(page)
        self._wait_for_turn()
        answer = self._engine.write_text(
            book_points.question(title, topic, book_text, page_text), book_points.ANSWER_TOKENS
        )
        self._watch.ignore_own_use()
        verdict = book_points.read_verdict(answer, topic, book_text, page_text)
        if verdict.problem:
            raise _Unclear(verdict.problem)
        starts = part_starts(text, READ_PART_CHARS)
        first = max(book_points.find_quote(text, passages[0]), 0)
        judged.append(Judgement(topic.headline, part_at(starts, first), verdict.outdated))
        if not verdict.outdated:
            return None
        offset = max(book_points.find_quote(text, verdict.book_quote), 0)
        return Point(
            key=topic.key,
            headline=topic.headline,
            book_says=f'"{verdict.book_quote}"',
            part=part_at(starts, offset),
            now=f'"{verdict.page_quote}"',
            page=topic.page,
            found=self._today(),
            checked=self._today(),
        )

    # ----- keeping out of the way -----

    def _wait_for_turn(self) -> None:
        """Wait while someone else uses the model, and a while after."""
        message = self._status.message
        while self._watch.idle_seconds() < QUIET_SECONDS:
            self._status = CheckStatus(True, f"{message} (waiting: you are using the model)")
            self._stop_if_needed()
            self._cancelled.wait(self._busy_poll)
        self._status = CheckStatus(True, message)
        self._stop_if_needed()

    def _stop_if_needed(self) -> None:
        if self._is_private():
            raise _Stopped(PRIVATE_ON)
        if self._closing.is_set():
            raise _Stopped("the app closed")
        if self._cancelled.is_set():
            raise _Stopped("you stopped it")
        if self._engine.status().state is not EngineState.READY:
            raise _Stopped("the model was unloaded")

    def _books(self) -> dict[str, Path]:
        """Title to file. Folders starting with "_", such as _set-aside, are left out."""
        if not self._books_dir.is_dir():
            return {}
        found = []
        for path in walk_files(self._books_dir):
            folders = path.relative_to(self._books_dir).parts[:-1]
            if path.suffix.lower() in BOOK_SUFFIXES and not any(f.startswith("_") for f in folders):
                found.append(path)
        books: dict[str, Path] = {}
        for path in self._converted.prefer(found):
            books.setdefault(path.stem, path)
        return books

    def _today(self) -> str:
        return self._now().date().isoformat()


class _Unclear(Exception):
    """The model's answer did not pass the checks, so nothing was noted."""


def _best(text: str, query: str, limit: int) -> list[str]:
    ranker = PassageRanker(query)
    ranker.add("text", "", text)
    return [passage_from(text, ranked).text for ranked in ranker.best(limit)]
