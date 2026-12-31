"""`machboost bot` commands."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Optional, Sequence, TextIO
from urllib.parse import quote, urlencode

from .bot_files import FILE_CHANGE_PREFIX, FILES_SERVER_ID
from .bots import ACTIVE_STATES, FILE_MODES, WEB_MODES, BotBudget
from .client import MachBoostAPIError, MachBoostClient, ensure_server
from .schedule_text import UNIT_SECONDS, WEEKDAYS, describe_schedule, local_timezone

RUN_POLL_SECONDS = 1.0
CHAT_POLL_SECONDS = 0.25
CHAT_HELP = "Type a message. /clear forgets the conversation, /exit leaves."
AWAKE_NOTICE = "Bots run while MachBoost is running and this computer is awake."

MEMORY_SOURCES = {
    "heard": "you said",
    "typed": "you added",
    "noted": "noted by the bot in a run",
    "earlier": "older note",
}

Command = Callable[[MachBoostClient, argparse.Namespace, TextIO], int]


def add_bot_commands(
    subcommands: Any, add_connection_arguments: Callable[[argparse.ArgumentParser], None]
) -> None:
    bot = subcommands.add_parser(
        "bot", help="Run local bots on a schedule.", description=AWAKE_NOTICE
    )
    commands = bot.add_subparsers(dest="bot_command", required=True)

    def command(name: str, action: Command, help_text: str) -> argparse.ArgumentParser:
        parser = commands.add_parser(name, help=help_text)
        parser.set_defaults(bot_action=action)
        add_connection_arguments(parser)
        return parser

    command("list", _list, "List bots.").add_argument("--json", action="store_true")

    add = command("add", _add, "Create a bot. It can only save notes unless you grant more.")
    add.add_argument("name")
    add.add_argument("--model", required=True)
    source = add.add_mutually_exclusive_group(required=True)
    source.add_argument("--instructions", help="What the bot should do on each run.")
    source.add_argument("--instructions-file", type=Path, help="Read instructions from a file.")
    timing = add.add_mutually_exclusive_group()
    timing.add_argument("--every", type=interval_seconds, metavar="30m", help="Repeat interval.")
    timing.add_argument("--daily", metavar="08:30", help="Run at this local time.")
    add.add_argument("--days", type=weekday_numbers, metavar="mon,tue", help="Days for --daily.")
    add.add_argument("--timezone", help="Time zone for --daily, such as Europe/Madrid.")
    add.add_argument("--folder", type=Path, help="Let the bot read files in this folder.")
    add.add_argument(
        "--ask",
        action="append",
        default=[],
        metavar="CONNECTOR/TOOL",
        help="Grant a connector tool that asks you before every call; repeat as needed.",
    )
    add.add_argument(
        "--allow-read",
        action="append",
        default=[],
        metavar="CONNECTOR/TOOL",
        help="Grant a read-only connector tool that runs without asking; repeat as needed.",
    )
    add.add_argument("--max-steps", type=int, help=f"Default {BotBudget().max_steps}.")
    _add_access_options(add)

    change = command("set", _set, "Change a bot's teammates, web access, pictures, or notifications.")
    change.add_argument("bot", help="Bot name or ID.")
    _add_access_options(change)
    change.add_argument("--no-teammates", action="store_true", help="Remove every teammate.")

    chat = command("chat", _chat, "Talk with a bot.")
    chat.add_argument("bot", nargs="?", help="Bot name or ID; your main bot if left out.")

    lead = command(
        "lead", _lead, "Create or choose the main bot, which creates and runs other bots for you."
    )
    lead.add_argument("bot", nargs="?", help="Make this bot the main one.")
    lead.add_argument("--model", help="Create the built-in main bot with this model.")
    lead.add_argument("--clear", action="store_true", help="Have no main bot.")
    changes = command("changes", _changes, "List what the main bot did to other bots.")
    changes.add_argument("--json", action="store_true")
    edits = command("edits", _edits, "List files a bot changed, with every change.")
    edits.add_argument("bot", help="Bot name or ID.")
    edits.add_argument("--json", action="store_true")
    command("undo", _undo, "Undo an edit to a file, or one of the main bot's changes.").add_argument(
        "change_id"
    )

    pages = command("pages", _pages, "List pages that bots made.")
    pages.add_argument("bot", nargs="?", help="Bot name or ID.")
    pages.add_argument("--json", action="store_true")
    page = command("page", _page, "Export, share, or delete one page.")
    page.add_argument("page_id")
    action = page.add_mutually_exclusive_group(required=True)
    action.add_argument("--export", type=Path, metavar="FILE", help="Save as one HTML file.")
    action.add_argument(
        "--share",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Turn a read-only link on or off. It works for people who can reach this server.",
    )
    action.add_argument("--delete", action="store_true")

    memory = command("memory", _memory, "Show, search, or change what a bot remembers.")
    memory.add_argument("bot", help="Bot name or ID.")
    change_one = memory.add_mutually_exclusive_group()
    change_one.add_argument("--search", metavar="WORDS", help="Only what has all these words.")
    change_one.add_argument("--add", metavar="TEXT", help="Remember this.")
    change_one.add_argument("--edit", nargs=2, metavar=("ID", "TEXT"), help="Change the wording.")
    change_one.add_argument("--keep", metavar="ID", help="Let the bot use a note it made.")
    change_one.add_argument("--share", metavar="ID", help="Let every bot use this one.")
    change_one.add_argument("--unshare", metavar="ID", help="Keep this one to this bot again.")
    change_one.add_argument("--delete", metavar="ID", help="Forget this one.")
    change_one.add_argument("--forget-everything", action="store_true")
    memory.add_argument("--json", action="store_true")

    images = command("images", _images, "List pictures that bots made.")
    images.add_argument("bot", nargs="?", help="Bot name or ID.")
    images.add_argument("--json", action="store_true")
    image = command("image", _image, "Save or delete one picture.")
    image.add_argument("image_id")
    action = image.add_mutually_exclusive_group(required=True)
    action.add_argument("--save", type=Path, metavar="FILE", help="Save as a PNG file.")
    action.add_argument("--delete", action="store_true")

    show = command("show", _show, "Show a bot's configuration, memory, and recent runs.")
    show.add_argument("bot", help="Bot name or ID.")
    show.add_argument("--json", action="store_true")
    run = command("run", _run, "Run a bot now.")
    run.add_argument("bot", help="Bot name or ID.")
    run.add_argument("--wait", action="store_true", help="Wait for the result and print it.")
    runs = command("runs", _runs, "List recent runs.")
    runs.add_argument("bot", nargs="?", help="Bot name or ID.")
    runs.add_argument("--limit", type=int, default=20)
    runs.add_argument("--json", action="store_true")
    logs = command("logs", _logs, "Show every step of one run.")
    logs.add_argument("run_id")
    logs.add_argument("--json", action="store_true")
    command("stop", _stop, "Stop a run.").add_argument("run_id")

    command("approvals", _approvals, "List tool calls waiting for you.").add_argument(
        "--json", action="store_true"
    )
    approve = command("approve", _approve, "Review and approve one tool call.")
    approve.add_argument("approval_id")
    approve.add_argument("--yes", action="store_true", help="Approve without confirmation.")
    command("deny", _deny, "Deny one tool call.").add_argument("approval_id")

    command("tools", _tools, "List connector tools that can be granted.").add_argument(
        "--json", action="store_true"
    )
    command("enable", _enable, "Turn a bot's schedule on.").add_argument("bot")
    command("disable", _disable, "Turn a bot's schedule off.").add_argument("bot")
    command("pause", _pause, "Stop all bot work until resumed.")
    command("resume", _resume, "Let paused bots continue.")
    command("remove", _remove, "Delete a bot with its runs and memory.").add_argument("bot")
    settings = command("settings", _settings, "Show or change bot settings.")
    settings.add_argument("changes", nargs="*", metavar="NAME=VALUE")


def _add_access_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--teammate",
        action="append",
        default=[],
        metavar="BOT",
        help="Let the bot ask this bot for help; repeat as needed.",
    )
    parser.add_argument(
        "--web",
        choices=WEB_MODES,
        help="Searching the web and reading public pages: off (default), ask each time, "
        "known (ask only about addresses nobody gave it), or allow.",
    )
    parser.add_argument(
        "--files",
        choices=FILE_MODES,
        help="What it may do in the folder: read (default), edit, or run commands and edit. It asks "
        "you before every edit and command.",
    )
    parser.add_argument(
        "--files-without-asking",
        action="store_true",
        help="Let it edit and run in the folder without asking. Commands stay in the sandbox.",
    )
    parser.add_argument(
        "--notify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Announce finished runs. Approvals are always announced.",
    )
    parser.add_argument(
        "--images",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Let the bot make pictures. Needs an image model; see `machboost image`.",
    )
    parser.add_argument(
        "--memory",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Remember what you tell the bot (default), or do not.",
    )


def run_bot(
    args: argparse.Namespace,
    *,
    output_stream: Optional[TextIO] = None,
    error_stream: Optional[TextIO] = None,
) -> int:
    output_stream = output_stream or sys.stdout
    error_stream = error_stream or sys.stderr
    try:
        client, _ = ensure_server(args.endpoint, timeout=args.timeout)
        return args.bot_action(client, args, output_stream)
    except KeyboardInterrupt:
        return 130
    except (MachBoostAPIError, OSError, RuntimeError, ValueError) as exc:
        print(f"machboost bot error: {printable(str(exc))}", file=error_stream)
        return 2


def interval_seconds(value: str) -> int:
    match = re.fullmatch(r"([1-9][0-9]*)([mhd])", value.strip().lower())
    if match is None:
        raise argparse.ArgumentTypeError("use a number and a unit, such as 30m, 2h, or 1d")
    return int(match.group(1)) * UNIT_SECONDS[match.group(2)]


def weekday_numbers(value: str) -> list[int]:
    names = [name.strip().lower()[:3] for name in value.split(",")]
    if any(name not in WEEKDAYS for name in names):
        raise argparse.ArgumentTypeError(f"use a comma-separated list of {', '.join(WEEKDAYS)}")
    return sorted({WEEKDAYS.index(name) for name in names})


def printable(text: str) -> str:
    """Bots repeat text from files and the web, which must not control the terminal."""
    return "".join(
        character if character.isprintable() or character in "\n\t" else "\N{REPLACEMENT CHARACTER}"
        for character in text
    )


def _print_json(value: Any, output: TextIO) -> int:
    print(json.dumps(value, indent=2), file=output)
    return 0


def _time(value: Optional[float]) -> str:
    return "-" if value is None else datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _find(client: MachBoostClient, reference: str) -> dict[str, Any]:
    bots = client.get("/api/bots")["bots"]
    for bot in bots:
        if reference == bot["id"] or reference.casefold() == bot["name"].casefold():
            return bot
    raise ValueError(f"no bot is named {reference!r}")


def _status(bot: dict[str, Any]) -> str:
    latest = bot["status"]["last_run"]
    if latest and latest["state"] in ACTIVE_STATES:
        return str(latest["state"])
    return "enabled" if bot["enabled"] else "disabled"


def _list(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    overview = client.get("/api/bots")
    if args.json:
        return _print_json(overview, output)
    if not overview["bots"]:
        print("no bots yet; create one with `machboost bot add`", file=output)
        return 0
    print(f"{'NAME':<24} {'STATUS':<17} {'NEXT RUN':<17} SCHEDULE", file=output)
    for bot in overview["bots"]:
        print(
            f"{printable(bot['name']):<24} {_status(bot):<17} "
            f"{_time(bot['status']['next_run_at']):<17} {describe_schedule(bot['schedule'])}",
            file=output,
        )
        if bot["status"]["disabled_reason"]:
            print(f"  {printable(bot['status']['disabled_reason'])}", file=output)
    if overview["pending_approvals"]:
        print(
            f"{overview['pending_approvals']} waiting for you: machboost bot approvals", file=output
        )
    if overview["paused"]:
        print("all bots are paused: machboost bot resume", file=output)
    elif not overview["running"]:
        print("another MachBoost server is running these bots", file=output)
    print(AWAKE_NOTICE, file=output)
    return 0


def _grants(
    client: MachBoostClient, ask: Sequence[str], allow_read: Sequence[str]
) -> list[dict[str, Any]]:
    if not ask and not allow_read:
        return []
    listed = client.post("/api/bots/tools", {})
    grants = []
    for reference, effect, mode in (
        *((item, "write", "ask") for item in ask),
        *((item, "read", "allow") for item in allow_read),
    ):
        server, _, name = reference.partition("/")
        tool = next(
            (
                item
                for item in listed["tools"]
                if item["tool"] == name
                and server.casefold()
                in (item["server_id"].casefold(), item["server_name"].casefold())
            ),
            None,
        )
        if tool is None:
            problems = "; ".join(listed["errors"].values())
            raise ValueError(
                f"no connector tool matches {reference!r}" + (f" ({problems})" if problems else "")
            )
        grants.append(
            {
                "server_id": tool["server_id"],
                "tool": name,
                "effect": effect,
                "mode": mode,
                "fingerprint": tool["fingerprint"],
            }
        )
    return grants


def _access(client: MachBoostClient, args: argparse.Namespace) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if args.teammate:
        changes["teammates"] = [_find(client, reference)["id"] for reference in args.teammate]
    if args.web is not None:
        changes["web"] = args.web
    if args.files is not None:
        changes |= {"files": args.files, "files_ask": not args.files_without_asking}
    elif args.files_without_asking:
        changes["files_ask"] = False
    if args.notify is not None:
        changes["notify"] = args.notify
    if args.images is not None:
        changes["images"] = args.images
    if args.memory is not None:
        changes["memory"] = args.memory
    return changes


def _print_warnings(saved: dict[str, Any], output: TextIO) -> None:
    for warning in saved.get("warnings") or ():
        print(f"warning: {printable(warning)}", file=output)


def _set(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if args.teammate and args.no_teammates:
        raise ValueError("use either --teammate or --no-teammates")
    changes = _access(client, args)
    if args.no_teammates:
        changes["teammates"] = []
    if not changes:
        raise ValueError("choose something to change, such as --web ask")
    saved = client.post("/api/bots", {"id": _find(client, args.bot)["id"], **changes})
    print(f"updated {printable(saved['bot']['name'])}", file=output)
    _print_warnings(saved, output)
    return 0


def _add(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if args.daily is None and (args.days or args.timezone):
        raise ValueError("--days and --timezone need --daily")
    schedule: dict[str, Any] = {"kind": "manual"}
    if args.every is not None:
        schedule = {"kind": "interval", "every_seconds": args.every}
    elif args.daily is not None:
        schedule = {
            "kind": "daily",
            "at": args.daily,
            "timezone": args.timezone or local_timezone(),
        }
        if args.days:
            schedule["weekdays"] = args.days
    instructions = args.instructions
    if args.instructions_file is not None:
        instructions = args.instructions_file.expanduser().read_text(encoding="utf-8")
    payload: dict[str, Any] = {
        "name": args.name,
        "model": args.model,
        "instructions": instructions,
        "schedule": schedule,
        "grants": _grants(client, args.ask, args.allow_read),
        **_access(client, args),
    }
    if args.folder is not None:
        payload["file_root"] = str(args.folder.expanduser().resolve())
    if args.max_steps is not None:
        payload["budget"] = {"max_steps": args.max_steps}
    saved = client.post("/api/bots", payload)
    bot = saved["bot"]
    print(f"created {printable(bot['name'])} ({bot['id']})", file=output)
    _print_warnings(saved, output)
    if payload.get("file_root") and args.allow_read:
        print(
            "note: this bot can read files and call a connector without asking, so text it "
            "reads could make it send file contents to that connector",
            file=output,
        )
    print(AWAKE_NOTICE, file=output)
    return 0


def _show(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    bot = _find(client, args.bot)
    names = {item["id"]: item["name"] for item in client.get("/api/bots")["bots"]}
    query = urlencode({"bot_id": bot["id"]})
    notes = client.get(f"/api/bots/notes?{query}")["notes"]
    runs = client.get(f"/api/bots/runs?{query}&limit=5")["runs"]
    if args.json:
        return _print_json({"bot": bot, "notes": notes, "runs": runs}, output)
    lines = [
        f"{bot['name']} ({bot['id']})",
        f"status:   {_status(bot)}",
        f"model:    {bot['model']}",
        f"schedule: {describe_schedule(bot['schedule'])}",
        f"next run: {_time(bot['status']['next_run_at'])}",
        f"folder:   {bot['file_root'] or 'none'}"
        + (f" ({bot['files']}{', asks' if bot['files_ask'] else ''})" if bot.get("files", "read") != "read" else ""),
        f"web:      {bot['web']}",
        f"teammates: {', '.join(names.get(item, item) for item in bot['teammates']) or 'none'}",
        *(
            f"tool:     {grant['tool']} ({grant['effect']}, {grant['mode']})"
            for grant in bot["grants"]
        ),
        "",
        bot["instructions"],
    ]
    if notes:
        lines += ["", "remembers:", *(f"  - {note['content']}" for note in notes)]
    print(printable("\n".join(lines)), file=output)
    _print_warnings(bot, output)
    if runs:
        print("", file=output)
        _print_runs(runs, output)
    return 0


def _memory(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    bot = _find(client, args.bot)
    path = "/api/bots/memory"
    if args.add is not None:
        saved = client.post(path, {"bot_id": bot["id"], "content": args.add})["memory"]
        print(f"remembered {saved['id']}", file=output)
    elif args.edit is not None:
        client.post(path, {"memory_id": args.edit[0], "content": args.edit[1]})
        print("changed", file=output)
    elif args.keep is not None:
        client.post(path, {"memory_id": args.keep, "keep": True})
        print("the bot can use it now", file=output)
    elif args.share is not None or args.unshare is not None:
        shared = args.share is not None
        client.post(path, {"memory_id": args.share or args.unshare, "shared": shared})
        print("every bot can use it now" if shared else "only this bot can use it now", file=output)
    elif args.delete is not None:
        client.post(f"{path}/delete", {"memory_id": args.delete})
        print("forgotten", file=output)
    elif args.forget_everything:
        count = client.post(f"{path}/forget", {"bot_id": bot["id"]})["forgotten"]
        print(f"forgot {count} memories; the conversation is still there", file=output)
    else:
        return _print_memories(client, bot, args, output)
    return 0


def _print_memories(
    client: MachBoostClient, bot: dict[str, Any], args: argparse.Namespace, output: TextIO
) -> int:
    body = client.get(f"/api/bots/memory?{urlencode({'bot_id': bot['id']})}")
    wanted = (args.search or "").casefold().split()
    memories = [
        item for item in body["memories"]
        if all(word in f"{item['content']} {item['words']}".casefold() for word in wanted)
    ]
    if args.json:
        return _print_json({"memories": memories, "waiting": body["waiting"]}, output)
    for item in memories:
        marks = "".join(
            f"  ({mark})"
            for mark, shown in (
                (f"changed on {_time(item['replaced_at'])}", not item["current"]),
                ("shared with every bot", item["shared"]),
                ("not used until you --keep it", item["held"]),
            )
            if shown
        )
        print(f"{item['id']}  {_time(item['said_at'])}  {MEMORY_SOURCES[item['source']]}{marks}\n"
              f"  {printable(item['content'])}", file=output)
    if not memories:
        print("nothing found" if wanted else "nothing remembered yet", file=output)
    if body["waiting"]:
        print(f"{body['waiting']} recent lines are still to be sorted", file=output)
    if not bot.get("memory", True):
        print("memory is off, so none of this is used: machboost bot set BOT --memory", file=output)
    return 0


def _print_runs(runs: Sequence[dict[str, Any]], output: TextIO) -> None:
    print(f"{'STARTED':<17} {'STATE':<17} {'TOKENS':<7} RUN", file=output)
    for run in runs:
        print(
            f"{_time(run['started_at']):<17} {run['state']:<17} {run['tokens']:<7} {run['id']}",
            file=output,
        )
        if run["error"]:
            print(f"  {printable(run['error'])}", file=output)


def _run(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    run = client.post("/api/bots/run", {"bot_id": _find(client, args.bot)["id"]})["run"]
    print(f"queued {run['id']}", file=output, flush=True)
    if not args.wait:
        return 0
    while run["state"] in ("queued", "running", "waiting_bot"):
        time.sleep(RUN_POLL_SECONDS)
        run = client.get(f"/api/bots/runs/{run['id']}")["run"]
    if run["state"] == "waiting_approval":
        print("waiting for you: machboost bot approvals", file=output)
        return 0
    print(printable(run["result"] or run["error"] or run["state"]), file=output)
    return 0 if run["state"] == "succeeded" else 1


def _lead(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if sum((args.bot is not None, args.model is not None, args.clear)) > 1:
        raise ValueError("use only one of a bot, --model, and --clear")
    if args.clear:
        client.post("/api/bots/lead", {"bot_id": None})
        print("there is no main bot now", file=output)
        return 0
    if args.bot is not None:
        payload = {"bot_id": _find(client, args.bot)["id"]}
    elif args.model is not None:
        payload = {"model": args.model}
    else:
        bot = _main_bot(client)
        print(f"{printable(bot['name'])} ({bot['id']})", file=output)
        return 0
    bot = client.post("/api/bots/lead", payload)["bot"]
    print(f"{printable(bot['name'])} is your main bot: machboost bot chat", file=output)
    return 0


def _main_bot(client: MachBoostClient) -> dict[str, Any]:
    bot = next((item for item in client.get("/api/bots")["bots"] if item.get("lead")), None)
    if bot is None:
        raise ValueError("there is no main bot yet; create it with machboost bot lead --model NAME")
    return bot


def _changes(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    changes = client.get("/api/bots/changes")["changes"]
    if args.json:
        return _print_json(changes, output)
    for change in changes:
        undone = "  (undone)" if change["undone_at"] else ""
        print(
            f"{_time(change['created_at'])}  {change['action']:<8} "
            f"{printable(change['bot_name'])}  {change['id']}{undone}",
            file=output,
        )
    if not changes:
        print("the main bot has changed nothing", file=output)
    return 0


def _edits(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    query = urlencode({"bot_id": _find(client, args.bot)["id"]})
    changes = client.get(f"/api/bots/file-changes?{query}")["changes"]
    if args.json:
        return _print_json(changes, output)
    for change in changes:
        undone = "  (undone)" if change["undone_at"] else ""
        print(f"{_time(change['created_at'])}  {change['id']}{undone}", file=output)
        print("\n".join(printable(line) for line in change["patch"].splitlines()) + "\n", file=output)
    if not changes:
        print("this bot has changed no files", file=output)
    return 0


def _undo(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if args.change_id.startswith(FILE_CHANGE_PREFIX):
        change = client.post("/api/bots/file-changes/undo", {"change_id": args.change_id})["change"]
        print(f"undone: {printable(change['path'])}", file=output)
        return 0
    change = client.post("/api/bots/changes/undo", {"change_id": args.change_id})["change"]
    print(f"undone: {change['action']} {printable(change['bot_name'])}", file=output)
    return 0


def _images(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    query = f"?{urlencode({'bot_id': _find(client, args.bot)['id']})}" if args.bot else ""
    images = client.get(f"/api/bots/images{query}")["images"]
    if args.json:
        return _print_json(images, output)
    for image in images:
        print(
            f"{image['id']}  {_time(image['created_at'])}  {image['width']}x{image['height']}  "
            f"{printable(image['prompt'][:80])}",
            file=output,
        )
    if not images:
        print("no pictures yet", file=output)
    return 0


def _image(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if args.delete:
        client.post("/api/bots/images/delete", {"image_id": args.image_id})
        print("deleted the picture", file=output)
        return 0
    png = client.get(f"/api/bots/images/{quote(args.image_id, safe='')}")["png"]
    # Never replace a file someone may still need.
    with args.save.expanduser().open("xb") as file:
        file.write(base64.b64decode(png))
    print(f"saved {args.save}", file=output)
    return 0


def _pages(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    query = f"?{urlencode({'bot_id': _find(client, args.bot)['id']})}" if args.bot else ""
    pages = client.get(f"/api/bots/pages{query}")["pages"]
    if args.json:
        return _print_json(pages, output)
    for page in pages:
        link = f"  {client.endpoint}{page['share_path']}" if page["share_path"] else ""
        print(f"{page['id']}  {_time(page['updated_at'])}  {printable(page['title'])}{link}",
              file=output)
    if not pages:
        print("no pages yet; ask a bot to make one", file=output)
    return 0


def _page(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    if args.export is not None:
        document = client.get(f"/api/bots/pages/{args.page_id}")["document"]
        # Never replace a file someone may still need.
        with args.export.expanduser().open("x", encoding="utf-8") as file:
            file.write(document)
        print(f"saved {args.export}", file=output)
    elif args.delete:
        client.post("/api/bots/pages/delete", {"page_id": args.page_id})
        print("deleted the page and its link", file=output)
    else:
        page = client.post(
            "/api/bots/pages/share", {"page_id": args.page_id, "shared": args.share}
        )["page"]
        if page["share_path"]:
            print(f"{client.endpoint}{page['share_path']}", file=output)
            print(
                "Anyone with this link who can reach this server can read the page.", file=output
            )
        else:
            print("the link no longer works", file=output)
    return 0


def _chat(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    bot = _find(client, args.bot) if args.bot else _main_bot(client)
    overview = client.get("/api/bots")
    if overview["paused"]:
        print("all bots are paused, so replies wait for `machboost bot resume`", file=output)
    elif not overview["running"]:
        print("bots are not running on this server, so replies may not arrive", file=output)
    print(CHAT_HELP, file=output)
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:
            print("", file=output)
            return 0
        if not text:
            continue
        if text in {"/exit", "/bye", "/quit"}:
            return 0
        if text == "/clear":
            client.post("/api/bots/messages/clear", {"bot_id": bot["id"]})
            print(
                "conversation cleared; what the bot remembers about you stays, see "
                "`machboost bot memory`",
                file=output,
            )
            continue
        try:
            sent = client.post("/api/bots/message", {"bot_id": bot["id"], "content": text})
            run = _answer(client, bot["id"], sent["message"], output)
        except MachBoostAPIError as exc:
            print(printable(f"error: {exc}"), file=output)
            continue
        reply = run["result"] or f"[{run['error'] or run['state']}]"
        print(printable(f"{bot['name']}> {reply}"), file=output)


def _answer(
    client: MachBoostClient, bot_id: str, message: dict[str, Any], output: TextIO
) -> dict[str, Any]:
    """Wait for the run that answers a message, asking about approvals on the way."""
    run_id = message["run_id"]
    skipped: set[str] = set()
    try:
        while run_id is None:
            time.sleep(CHAT_POLL_SECONDS)
            query = urlencode({"bot_id": bot_id})
            stored = client.get(f"/api/bots/messages?{query}")["messages"]
            found = next((item for item in stored if item["id"] == message["id"]), None)
            if found is None:
                raise MachBoostAPIError("the message was cleared before it was answered")
            run_id = found["run_id"]
        while True:
            run = client.get(f"/api/bots/runs/{run_id}")["run"]
            if run["state"] not in ACTIVE_STATES:
                return run
            if run["state"] in ("waiting_approval", "waiting_bot"):
                _offer_approvals(client, run_id, skipped, output)
            time.sleep(CHAT_POLL_SECONDS)
    except KeyboardInterrupt:
        if run_id is None:
            return {"result": None, "error": "still waiting; the reply will be saved"}
        client.post("/api/bots/cancel", {"run_id": run_id})
        return {"result": None, "error": "stopped"}


def _offer_approvals(
    client: MachBoostClient, run_id: str, skipped: set[str], output: TextIO
) -> None:
    for approval in client.get("/api/bots/approvals")["approvals"]:
        if approval["id"] in skipped or not _belongs(client, approval["run_id"], run_id):
            continue
        _print_approval(approval, output)
        answer = input("Allow this call once? [y/n, Enter to decide later] ").strip().lower()
        if answer in {"y", "yes"}:
            _resolve(client, approval, "approve", output)
        elif answer in {"n", "no"}:
            _resolve(client, approval, "deny", output)
        else:
            skipped.add(approval["id"])
            print("still waiting; press Ctrl-C to stop the reply", file=output)


def _belongs(client: MachBoostClient, run_id: Optional[str], root: str) -> bool:
    """Whether a run is part of the work started by root, perhaps by a teammate."""
    while run_id is not None and run_id != root:
        run_id = client.get(f"/api/bots/runs/{run_id}")["run"]["parent_run_id"]
    return run_id == root


def _runs(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    query = {"limit": args.limit}
    if args.bot:
        query["bot_id"] = _find(client, args.bot)["id"]
    runs = client.get(f"/api/bots/runs?{urlencode(query)}")["runs"]
    if args.json:
        return _print_json(runs, output)
    if not runs:
        print("no runs yet", file=output)
        return 0
    _print_runs(runs, output)
    return 0


def _logs(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    detail = client.get(f"/api/bots/runs/{args.run_id}")
    if args.json:
        return _print_json(detail, output)
    for step in detail["steps"]:
        message = step["message"]
        label = message.get("name") or message["role"]
        state = "" if step["state"] == "done" else f" [{step['state']}]"
        print(printable(f"{label}{state}> {message['content']}".rstrip()), file=output)
        for call in message.get("tool_calls") or ():
            function = call["function"]
            print(
                printable(f"  calls {function['name']} {json.dumps(function['arguments'])}"),
                file=output,
            )
    run = detail["run"]
    print(printable(f"{run['state']}{': ' + run['error'] if run['error'] else ''}"), file=output)
    return 0


def _stop(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    cancelled = client.post("/api/bots/cancel", {"run_id": args.run_id})["cancelled"]
    print("stopping run" if cancelled else "run had already finished", file=output)
    return 0


def _print_approval(approval: dict[str, Any], output: TextIO) -> None:
    call = approval["call"]
    if call["server_id"] == FILES_SERVER_ID:
        # A change is only readable line by line.
        shown = [f"{approval['id']}", *(f"{key}: {value}" for key, value in call["arguments"].items())]
        for line in "\n".join(shown).splitlines():
            print(printable(line), file=output)
        print(f"  expires:   {_time(approval['expires_at'])}", file=output)
        return
    print(
        printable(
            f"{approval['id']}\n  tool:      {call['tool']} on {call['server_id']}\n"
            f"  arguments: {json.dumps(call['arguments'])}"
        ),
        file=output,
    )
    print(f"  expires:   {_time(approval['expires_at'])}", file=output)


def _approvals(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    approvals = client.get("/api/bots/approvals")["approvals"]
    if args.json:
        return _print_json(approvals, output)
    if not approvals:
        print("nothing is waiting for you", file=output)
    for approval in approvals:
        _print_approval(approval, output)
    return 0


def _resolve(
    client: MachBoostClient, approval: dict[str, Any], decision: str, output: TextIO
) -> int:
    client.post(
        "/api/bots/approvals/resolve",
        {
            "approval_id": approval["id"],
            "call_hash": approval["call_hash"],
            "decision": decision,
        },
    )
    print("approved" if decision == "approve" else "denied", file=output)
    return 0


def _pending(client: MachBoostClient, approval_id: str) -> dict[str, Any]:
    for approval in client.get("/api/bots/approvals")["approvals"]:
        if approval["id"] == approval_id:
            return approval
    raise ValueError(f"no pending approval has ID {approval_id!r}")


def _approve(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    approval = _pending(client, args.approval_id)
    _print_approval(approval, output)
    if not args.yes and input("Allow this call once? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("not approved; it is still waiting", file=output)
        return 1
    return _resolve(client, approval, "approve", output)


def _deny(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    return _resolve(client, _pending(client, args.approval_id), "deny", output)


def _tools(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    listed = client.post("/api/bots/tools", {})
    if args.json:
        return _print_json(listed, output)
    if not listed["tools"]:
        print("no connector tools are available; add one with `machboost mcp add`", file=output)
    for tool in listed["tools"]:
        description = str(tool["description"] or "").strip().split("\n")[0]
        print(printable(f"{tool['server_name']}/{tool['tool']}  {description}"), file=output)
    for error in listed["errors"].values():
        print(f"unavailable: {printable(error)}", file=output)
    return 0


def _set_enabled(
    client: MachBoostClient, args: argparse.Namespace, output: TextIO, enabled: bool
) -> int:
    client.post("/api/bots", {"id": _find(client, args.bot)["id"], "enabled": enabled})
    print("enabled" if enabled else "disabled", file=output)
    return 0


def _enable(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    return _set_enabled(client, args, output, True)


def _disable(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    return _set_enabled(client, args, output, False)


def _pause(client: MachBoostClient, _args: argparse.Namespace, output: TextIO) -> int:
    client.post("/api/bots/pause", {"paused": True})
    print("all bots paused", file=output)
    return 0


def _resume(client: MachBoostClient, _args: argparse.Namespace, output: TextIO) -> int:
    client.post("/api/bots/pause", {"paused": False})
    print("bots resumed", file=output)
    return 0


def _remove(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    bot = _find(client, args.bot)
    client.post("/api/bots/delete", {"bot_id": bot["id"]})
    print(f"removed {printable(bot['name'])}", file=output)
    return 0


def _settings(client: MachBoostClient, args: argparse.Namespace, output: TextIO) -> int:
    settings = client.get("/api/bots")["settings"]
    if args.changes:
        changes: dict[str, Any] = {}
        for change in args.changes:
            name, separator, value = change.partition("=")
            if not separator:
                raise ValueError(f"expected NAME=VALUE, got {change!r}")
            changes[name] = value if isinstance(settings.get(name), str) else json.loads(value)
        settings = client.post("/api/bots/settings", changes)["settings"]
    for name, value in settings.items():
        print(f"{name}={value}", file=output)
    return 0
