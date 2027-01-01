"""`shai bookcheck`: find out-of-date advice in your books, now or once a week."""

from __future__ import annotations

import argparse

from stronghouse.cli.client import ApiClient, ApiError
from stronghouse.cli.reader import ReadError, read
from stronghouse.cli.render import paint
from stronghouse.config import load_settings
from stronghouse.core.freshness_sources import approved_sites


def add_bookcheck_commands(commands: argparse._SubParsersAction) -> None:
    check = commands.add_parser("bookcheck", help="find out-of-date advice in your books")
    check.set_defaults(handler=show)
    actions = check.add_subparsers(dest="action")
    run = actions.add_parser("run", help="check the next few books now")
    run.add_argument("--books", type=int, metavar="N", help="how many (default 5)")
    run.set_defaults(handler=run_now)
    weekly = actions.add_parser("weekly", help="let it run by itself once a week")
    weekly.add_argument("state", choices=["on", "off"])
    weekly.set_defaults(handler=set_weekly)
    actions.add_parser("stop", help="stop a running check").set_defaults(handler=stop)
    actions.add_parser("report", help="read the latest report").set_defaults(handler=report)
    notes = actions.add_parser("notes", help="read the notes on one book")
    notes.add_argument("name", nargs="+", help="words from the book's title")
    notes.set_defaults(handler=show_notes)
    actions.add_parser("sites", help="the only websites it may open").set_defaults(handler=sites)


def show(api: ApiClient, _args: argparse.Namespace) -> None:
    status = api.get("/bookcheck")
    weekly = paint("on", "green") if status["weekly"] else "off"
    print(f"Weekly check: {weekly}")
    print(f"{'Running' if status['running'] else 'Last run'}: {status['message']}")
    if status["last_finished"]:
        print(f"Last finished: {status['last_finished'][:16].replace('T', ' ')}")
    print(f"Books: {status['books_dir']} ({status['books_checked']} checked so far)")
    print(f"Notes: {status['notes_dir']}")


def run_now(api: ApiClient, args: argparse.Namespace) -> None:
    api.post("/bookcheck/run", {"books": args.books} if args.books is not None else {})
    print("Started in the background. Your books are only read, never changed.")
    print("Progress: shai bookcheck    When it is done: shai bookcheck report")


def set_weekly(api: ApiClient, args: argparse.Namespace) -> None:
    api.put("/bookcheck/weekly", {"on": args.state == "on"})
    if args.state == "off":
        print("The weekly book check is off.")
        return
    print(paint("The weekly book check is on.", "green"))
    print(
        "It runs without asking, when a check is due, a model is loaded and you have not used\n"
        "it for 5 minutes. It can only read your books, open the sites in `shai bookcheck\n"
        "sites` and write to its own notes folder. Turn it off with: shai bookcheck weekly off"
    )


def stop(api: ApiClient, _args: argparse.Namespace) -> None:
    api.post("/bookcheck/stop")
    print("Stopping. Books already checked keep their notes.")


def report(api: ApiClient, _args: argparse.Namespace) -> None:
    path = api.get("/bookcheck")["report"]
    if path is None:
        raise ApiError("There is no report yet. Start a check with: shai bookcheck run")
    _read_file(path)


def show_notes(api: ApiClient, args: argparse.Namespace) -> None:
    words = [word.casefold() for word in args.name]
    books = [
        b for b in api.get("/bookcheck/notes") if all(w in b["title"].casefold() for w in words)
    ]
    if not books:
        raise ApiError("No checked book has those words in its title.")
    if len(books) > 1:
        print("Several books match. Add a word:")
        for book in books:
            print(f"  {book['title']} ({book['points']} out-of-date)")
        return
    _read_file(books[0]["path"])


def sites(_api: ApiClient, _args: argparse.Namespace) -> None:
    for site, used_for in approved_sites():
        print(f"{paint(site, 'bold')}\n  {used_for}")


def _read_file(path: str) -> None:
    try:
        read(argparse.Namespace(name=[path], part=None), load_settings())
    except ReadError as error:
        raise ApiError(str(error)) from error
