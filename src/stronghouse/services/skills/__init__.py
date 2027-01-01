"""Carry out agent skills. The quest runner calls this only after the user approved
the exact action, except for skills marked needs_approval=False in the catalog.

Results are truncated so one big file or page cannot flood a small model's context.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import httpx

from stronghouse.core.privacy import OFFLINE_REASON
from stronghouse.core.skill_catalog import SKILLS, SkillCategory
from stronghouse.services.converted_books import ConvertedBooks
from stronghouse.services.skills import books, files, utility
from stronghouse.services.skills.common import SkillError, resolve_path, run_program, truncate
from stronghouse.services.skills.desktop import DesktopSkills, run_command
from stronghouse.services.skills.web import WebSkills

__all__ = ["APP_HEADERS", "WEB_TIMEOUT", "SkillError", "SkillExecutor", "resolve_path"]

WEB_TIMEOUT = httpx.Timeout(20.0)
# The app names itself honestly first; WebSkills retries with browser headers only
# when a site refuses (see ADR 0006).
APP_HEADERS = {"User-Agent": "StronghouseAI/0.1", "Accept": "*/*"}


class SkillExecutor:
    def __init__(
        self,
        add_note: Callable[[int, str], None],
        http: httpx.Client | None = None,
        run: Callable[..., str] = run_program,
        is_offline: Callable[[], bool] = lambda: False,
        write_text: books.TextWriter | None = None,
        book_points: books.PointLookup = lambda _title: [],
        converted: ConvertedBooks | None = None,
    ) -> None:
        self._add_note = add_note
        self._is_offline = is_offline
        web = WebSkills(
            http or httpx.Client(timeout=WEB_TIMEOUT, follow_redirects=True, headers=APP_HEADERS)
        )
        desktop = DesktopSkills(run)
        self._summarizer = books.BookSummarizer(write_text, book_points)
        self._handlers: dict[str, Callable[[dict], str]] = {
            "read_file": files.read_file,
            "list_folder": files.list_folder,
            "search_files": files.search_files,
            "find_passages": partial(
                books.find_passages, book_points=book_points, converted=converted
            ),
            "write_file": files.write_file,
            "move_file": files.move_file,
            "fetch_web_page": web.fetch_web_page,
            "read_news_feed": web.read_news_feed,
            "web_search": web.web_search,
            "read_pdf": desktop.read_pdf,
            "open_with_app": desktop.open_with_app,
            "copy_to_clipboard": desktop.copy_to_clipboard,
            "run_command": run_command,
            "calculator": utility.calculator,
            "current_datetime": utility.current_datetime,
        }
        missing = set(SKILLS) - set(self._handlers) - {"take_note", "summarize_file"}
        if missing:  # a catalog entry without code would only fail mid-quest
            raise RuntimeError(f"Skills without a handler: {sorted(missing)}")

    def execute(
        self,
        agent_id: int,
        skill: str,
        arguments: dict,
        on_progress: books.Progress = lambda _done, _total: None,
    ) -> str:
        """Run one skill and return its text result.

        on_progress is called during long skills; an exception it raises stops the skill.

        Raises:
            SkillError: for bad arguments, a failed action, or a web skill in private mode.
        """
        if skill == "take_note":
            return self._take_note(agent_id, arguments)
        if skill == "summarize_file":
            handler = partial(self._summarizer.summarize_file, on_progress=on_progress)
        else:
            handler = self._handlers.get(skill)
        if handler is None:
            raise SkillError(f"Unknown skill: {skill}")
        if SKILLS[skill].category is SkillCategory.WEB and self._is_offline():
            raise SkillError(OFFLINE_REASON)
        try:
            return truncate(handler(arguments))
        except KeyError as error:
            raise SkillError(f"Missing argument: {error.args[0]}") from error
        except OSError as error:
            raise SkillError(str(error)) from error

    def _take_note(self, agent_id: int, args: dict) -> str:
        note = str(args.get("note", "")).strip()
        if not note:
            raise SkillError("The note is empty.")
        self._add_note(agent_id, note)
        return "Noted."
