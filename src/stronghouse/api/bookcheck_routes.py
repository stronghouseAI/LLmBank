"""HTTP API for the book check: start, stop, weekly switch, report and notes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from stronghouse.api.private_routes import require_online, require_saving
from stronghouse.services.book_checker import BookChecker, CheckError
from stronghouse.services.notes_folder import CheckState, NotesError

router = APIRouter(prefix="/api/bookcheck")
MAX_BOOKS_PER_RUN = 200


class RunBody(BaseModel):
    books: int | None = Field(None, ge=1, le=MAX_BOOKS_PER_RUN)


class WeeklyBody(BaseModel):
    on: bool


@router.get("")
def show(request: Request) -> dict:
    checker = _checker(request)
    state = _state(checker)
    report = checker.notes.latest_report()
    return {
        "running": checker.status.running,
        "message": checker.status.message,
        "weekly": state.weekly,
        "last_finished": state.last_finished,
        "books_checked": len(state.books),
        "books_dir": str(checker.books_dir),
        "notes_dir": str(checker.notes.path),
        "report": str(report) if report else None,
    }


@router.get("/notes")
def list_notes(request: Request) -> list[dict]:
    checker = _checker(request)
    return [
        {
            "title": title,
            "points": len(record.points),
            "path": str(checker.notes.notes_path(title)),
        }
        for title, record in sorted(_state(checker).books.items())
    ]


@router.post("/run")
def run(body: RunBody, request: Request) -> dict:
    require_online(request)
    require_saving(request, "Book checks")
    try:
        _checker(request).request(body.books)
    except CheckError as error:
        raise HTTPException(409, str(error)) from error
    return show(request)


@router.post("/stop")
def stop(request: Request) -> dict:
    if not _checker(request).cancel():
        raise HTTPException(409, "No book check is running.")
    return show(request)


@router.put("/weekly")
def set_weekly(body: WeeklyBody, request: Request) -> dict:
    checker = _checker(request)
    try:
        checker.notes.save_weekly(body.on)
    except (NotesError, OSError) as error:
        raise HTTPException(500, str(error)) from error
    return show(request)


def _checker(request: Request) -> BookChecker:
    checker = request.app.state.services.book_checks
    if checker is None:
        raise HTTPException(503, "The book check is not available.")
    return checker


def _state(checker: BookChecker) -> CheckState:
    try:
        return checker.notes.load()
    except NotesError as error:
        raise HTTPException(500, str(error)) from error
