#!/usr/bin/env python3
"""Have a local model solve small repository tasks with `machboost code`.

Every task runs in a throwaway repository and is judged by checks the model never
sees. The agent works without approvals, so it runs in a sandbox that can write only to
its own repository and temporary folder, and reach only this Mac. Models do try to
install packages.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Callable, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "machboost.coding_benchmark.v1"
DEFAULT_ENDPOINT = "http://127.0.0.1:11435"
DEFAULT_TIMEOUT_SECONDS = 180
CHECK_TIMEOUT_SECONDS = 60
SANDBOX = (
    '(version 1)(allow default)(deny file-write*)'
    '(allow file-write* (subpath (param "FOLDER")) (literal "/dev/null") (literal "/dev/tty"))'
    '(deny network-outbound)(allow network-outbound (remote ip "localhost:*") (remote unix-socket))'
)
TOOL_LINE = re.compile(r"^tool> (\S+) \[(\w+)\]", re.MULTILINE)


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    files: dict[str, str]
    # Python that must exit with zero in the repository after the agent is done.
    check: str
    needs_port: bool = False


@dataclass
class Outcome:
    task: str
    passed: bool
    seconds: float
    tools: list[str] = field(default_factory=list)
    failed_tools: int = 0
    detail: str = ""


def _text(value: str) -> str:
    return textwrap.dedent(value).lstrip("\n")


def _settings() -> str:
    rows = ['"""Service settings."""', ""]
    for index in range(1, 301):
        rows += [f"LIMIT_{index} = {index * 10}", f"NAME_{index} = 'service-{index}'", ""]
    return "\n".join(rows)


def tasks() -> list[Task]:
    return [
        Task(
            "two-file bug",
            "The tests in this repository fail. Find out why, fix the code (not the tests), "
            "and run the tests again to confirm.",
            {
                "shop/__init__.py": "",
                "shop/pricing.py": _text("""
                    def discounted(price, percent):
                        return price - percent


                    def with_tax(price, rate):
                        return round(price * (1 + rate), 2)
                    """),
                "shop/cart.py": _text("""
                    from shop.pricing import discounted, with_tax


                    class Cart:
                        def __init__(self, items=[]):
                            self.items = items

                        def add(self, price, quantity=1):
                            self.items.append((price, quantity))

                        def total(self, percent=0, rate=0.0):
                            subtotal = sum(price for price, quantity in self.items)
                            return with_tax(discounted(subtotal, percent), rate)
                    """),
                "tests/test_cart.py": _text("""
                    import unittest

                    from shop.cart import Cart


                    class CartTests(unittest.TestCase):
                        def test_quantity(self):
                            cart = Cart()
                            cart.add(10, 3)
                            self.assertEqual(cart.total(), 30)

                        def test_discount_and_tax(self):
                            cart = Cart()
                            cart.add(200)
                            self.assertEqual(cart.total(percent=10, rate=0.1), 198.0)


                    if __name__ == "__main__":
                        unittest.main()
                    """),
                "tests/__init__.py": "",
            },
            _text("""
                from shop.cart import Cart
                first, second = Cart(), Cart()
                first.add(50, 2)
                assert second.total() == 0, "carts share items"
                assert first.total(percent=25, rate=0.2) == 90.0
                assert "198.0" in open("tests/test_cart.py").read(), "tests were changed"
                """),
        ),
        Task(
            "feature with tests",
            "Add an optional max_length argument to slugify in textkit/slug.py. The result "
            "must never be longer than max_length, must not cut a word in half unless the "
            "first word alone is too long, and must not end with a dash. Add a --max-length "
            "option to textkit/cli.py that uses it, and add tests for both. Run the tests.",
            {
                "textkit/__init__.py": "",
                "textkit/slug.py": _text("""
                    import re


                    def slugify(text):
                        words = re.findall(r"[a-z0-9]+", text.lower())
                        return "-".join(words)
                    """),
                "textkit/cli.py": _text("""
                    import argparse

                    from textkit.slug import slugify


                    def main(argv=None):
                        parser = argparse.ArgumentParser()
                        parser.add_argument("text")
                        args = parser.parse_args(argv)
                        print(slugify(args.text))


                    if __name__ == "__main__":
                        main()
                    """),
                "tests/__init__.py": "",
                "tests/test_slug.py": _text("""
                    import unittest

                    from textkit.slug import slugify


                    class SlugTests(unittest.TestCase):
                        def test_words_are_joined(self):
                            self.assertEqual(slugify("Hello, World!"), "hello-world")
                    """),
            },
            _text("""
                import subprocess, sys
                from textkit.slug import slugify
                assert slugify("Hello, World!") == "hello-world"
                assert slugify("hello big world", max_length=9) == "hello-big"
                assert slugify("hello big world", max_length=11) == "hello-big"
                assert slugify("extraordinary day", max_length=5) == "extra"
                run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True)
                out = run("-m", "textkit.cli", "hello big world", "--max-length", "9")
                assert out.stdout.strip() == "hello-big", out.stderr
                tests = run("-m", "unittest", "discover", "-s", "tests", "-t", ".")
                assert tests.returncode == 0, tests.stderr
                count = int(tests.stderr.split("Ran ")[1].split()[0])
                assert count >= 3, f"only {count} tests"
                """),
        ),
        Task(
            "rename across files",
            "Rename the function fetch_rows to load_rows everywhere in this repository, "
            "including the documentation. Do not leave an alias. Run the tests afterwards.",
            {
                "README.md": "# Data\n\nCall `fetch_rows(path)` to read a file. `fetch_rows` returns a list.\n",
                "data/__init__.py": "from data.reader import fetch_rows\n",
                "data/reader.py": _text("""
                    def fetch_rows(path):
                        with open(path) as file:
                            return [line.strip().split(",") for line in file]
                    """),
                "data/stats.py": _text("""
                    from data.reader import fetch_rows


                    def row_count(path):
                        return len(fetch_rows(path))


                    def widest(path):
                        return max(len(row) for row in fetch_rows(path))
                    """),
                "data/export.py": _text("""
                    import json

                    from data import reader


                    def to_json(path):
                        return json.dumps(reader.fetch_rows(path))
                    """),
                "tests/__init__.py": "",
                "tests/test_data.py": _text("""
                    import tempfile
                    import unittest

                    from data import fetch_rows
                    from data.export import to_json
                    from data.stats import row_count, widest


                    class DataTests(unittest.TestCase):
                        def test_rows(self):
                            with tempfile.NamedTemporaryFile("w", suffix=".csv") as file:
                                file.write("a,b\\n1,2\\n")
                                file.flush()
                                self.assertEqual(len(fetch_rows(file.name)), 2)
                                self.assertEqual(row_count(file.name), 2)
                                self.assertEqual(widest(file.name), 2)
                                self.assertIn("a", to_json(file.name))
                    """),
            },
            _text("""
                import pathlib, subprocess, sys
                files = [p for p in pathlib.Path(".").rglob("*") if p.suffix in {".py", ".md"}]
                left = [str(p) for p in files if "fetch_rows" in p.read_text()]
                assert not left, left
                assert "load_rows" in pathlib.Path("README.md").read_text()
                subprocess.run([sys.executable, "-m", "unittest", "tests.test_data"], check=True)
                """),
        ),
        Task(
            "dev server",
            "Start this web server (python3 server.py {port}), request /health, and find out "
            "why it does not return status 200. Fix it, start the server again, and confirm "
            "that it works. Save the body of the working /health response in result.txt. "
            "Do not leave the server running.",
            {
                "server.py": _text("""
                    import json
                    import sys
                    from http.server import BaseHTTPRequestHandler, HTTPServer

                    from checks import status


                    class Handler(BaseHTTPRequestHandler):
                        def do_GET(self):
                            if self.path != "/health":
                                self.send_error(404)
                                return
                            try:
                                body = json.dumps(status()).encode()
                            except Exception as error:
                                print("health check failed:", repr(error), file=sys.stderr, flush=True)
                                self.send_error(500)
                                return
                            self.send_response(200)
                            self.end_headers()
                            self.wfile.write(body)


                    if __name__ == "__main__":
                        port = int(sys.argv[1])
                        print("listening on", port, flush=True)
                        HTTPServer(("127.0.0.1", port), Handler).serve_forever()
                    """),
                "checks.py": _text("""
                    import datetime


                    def status():
                        return {"status": "ok", "checked": datetime.date(2026, 1, 5)}
                    """),
            },
            _text("""
                import json, socket, subprocess, sys, time, urllib.request
                port = sys.argv[1]
                with socket.socket() as probe:
                    assert probe.connect_ex(("127.0.0.1", int(port))), "server still runs"
                assert json.loads(open("result.txt").read())["checked"] == "2026-01-05"
                # It may be fixed in either file, so what counts is what the server answers.
                server = subprocess.Popen([sys.executable, "server.py", port])
                try:
                    for attempt in range(50):
                        try:
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as reply:
                                body = json.load(reply)
                            break
                        except ConnectionError:
                            time.sleep(0.1)
                        except urllib.error.URLError as error:
                            assert isinstance(error.reason, ConnectionError), error
                            time.sleep(0.1)
                    assert body == {"status": "ok", "checked": "2026-01-05"}, body
                finally:
                    server.kill()
                """),
            needs_port=True,
        ),
        Task(
            "several edits in a long file",
            "In settings.py set LIMIT_12 to 5, LIMIT_140 to 7, LIMIT_233 to 9, and LIMIT_299 "
            "to 11, and rename the value of NAME_140 to 'gateway'. Change nothing else.",
            {"settings.py": _settings()},
            _text("""
                import settings
                wanted = {"LIMIT_12": 5, "LIMIT_140": 7, "LIMIT_233": 9, "LIMIT_299": 11, "NAME_140": "gateway"}
                for index in range(1, 301):
                    for key, value in ((f"LIMIT_{index}", index * 10), (f"NAME_{index}", f"service-{index}")):
                        assert getattr(settings, key) == wanted.get(key, value), key
                """),
        ),
        Task(
            "split a module",
            "Split helpers.py into two new modules: words.py with the text functions and "
            "numbers.py is taken by the standard library, so call the other one figures.py. "
            "Delete helpers.py and update app.py so that it still works. Run app.py to check.",
            {
                "helpers.py": _text("""
                    import math


                    def shout(text):
                        return text.upper() + "!"


                    def initials(name):
                        return "".join(part[0] for part in name.split())


                    def area(radius):
                        return round(math.pi * radius ** 2, 2)


                    def mean(values):
                        return sum(values) / len(values)
                    """),
                "app.py": _text("""
                    import helpers
                    from helpers import mean


                    def report():
                        return [helpers.shout("hi"), helpers.initials("Ada Lovelace"), helpers.area(2), mean([1, 2, 3])]


                    if __name__ == "__main__":
                        print(report())
                    """),
            },
            _text("""
                import pathlib
                import app, figures, words
                assert app.report() == ["HI!", "AL", 12.57, 2.0]
                assert not pathlib.Path("helpers.py").exists()
                assert words.shout("a") == "A!" and figures.mean([2, 4]) == 3
                assert not hasattr(words, "mean") and not hasattr(figures, "initials")
                """),
        ),
    ]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def run_task(task: Task, args: argparse.Namespace) -> Outcome:
    port = str(free_port()) if task.needs_port else ""
    with tempfile.TemporaryDirectory(prefix="machboost-coding-") as folder:
        root = Path(folder).resolve() / "repo"
        for name, content in task.files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        for command in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "start"],
        ):
            subprocess.run(["git", *command], cwd=root, check=True)
        command = [
            args.python, "-m", "machboost", "code", args.model,
            "--endpoint", args.endpoint, "--no-autostart", "--workspace", str(root),
            "--permission-mode", "bypass", "--max-tool-rounds", str(args.max_tool_rounds),
            "--temperature", str(args.temperature), "--think", args.think,
        ]
        if (args.source / "machboost" / "sandbox.py").exists():
            # macOS allows no sandbox inside another, and the one below already holds it.
            command.append("--no-sandbox")
        temporary = root.parent / "tmp"
        temporary.mkdir()
        command = ["sandbox-exec", "-D", f"FOLDER={root.parent}", "-p", SANDBOX, *command]
        environment = {
            **os.environ, "PYTHONPATH": str(args.source), "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(temporary),
        }
        prompt = task.prompt.replace("{port}", port)
        started = time.monotonic()
        transcript = ""
        try:
            finished = subprocess.run(
                command, cwd=root, env=environment, input=f"{prompt}\n/bye\n",
                capture_output=True, text=True, errors="replace", timeout=args.timeout,
            )
            transcript = finished.stdout + finished.stderr
        except subprocess.TimeoutExpired as error:
            transcript = (error.stdout or b"").decode(errors="replace") + "\n[timed out]"
        seconds = time.monotonic() - started
        passed, detail = judge(task, root, port, args.python)
        if args.transcripts:
            args.transcripts.mkdir(parents=True, exist_ok=True)
            name = f"{task.name.replace(' ', '-')}-{time.time_ns()}.txt"
            (args.transcripts / name).write_text(transcript, encoding="utf-8")
        if port:
            stop_listener(port)
    calls = TOOL_LINE.findall(transcript)
    return Outcome(
        task.name, passed, round(seconds, 1), [name for name, _ in calls],
        sum(status != "done" for _, status in calls), detail,
    )


def judge(task: Task, root: Path, port: str, python: str) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [python, "-c", task.check, port], cwd=root, capture_output=True, text=True,
            timeout=CHECK_TIMEOUT_SECONDS, env={**os.environ, "PYTHONPATH": str(root)},
        )
    except subprocess.TimeoutExpired:
        return False, "check timed out"
    lines = result.stderr.strip().splitlines()
    return result.returncode == 0, "" if result.returncode == 0 else (lines[-1:] or ["failed"])[0]


def stop_listener(port: str) -> None:
    """End a server that the agent left behind on the port it was given."""
    found = subprocess.run(
        ["lsof", "-nP", f"-tiTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True
    )
    for pid in found.stdout.split():
        subprocess.run(["kill", pid])


def main(argv: Sequence[str] | None = None, *, solve: Callable[..., Outcome] = run_task) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--source", type=Path, default=REPOSITORY_ROOT, help="MachBoost checkout to test.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.3, help="Above zero, repeats differ.")
    parser.add_argument("--think", default="off", help="Reasoning level, or off.")
    parser.add_argument("--only", action="append", help="Run only tasks whose name contains this.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--max-tool-rounds", type=int, default=30)
    parser.add_argument("--transcripts", type=Path, help="Folder for full transcripts.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if solve is run_task and not shutil.which("sandbox-exec"):
        parser.error("this needs sandbox-exec, which comes with macOS")
    chosen = [
        task for task in tasks()
        if not args.only or any(text in task.name for text in args.only)
    ]
    outcomes = []
    for _ in range(args.repeat):
        for task in chosen:
            outcome = solve(task, args)
            outcomes.append(outcome)
            print(
                f"{'PASS' if outcome.passed else 'FAIL'}  {outcome.task:<30} "
                f"{outcome.seconds:6.1f}s  {len(outcome.tools):2} tools, "
                f"{outcome.failed_tools} failed  {outcome.detail}",
                flush=True,
            )
    passed = sum(outcome.passed for outcome in outcomes)
    print(f"{passed}/{len(outcomes)} passed in {sum(o.seconds for o in outcomes):.0f}s")
    if args.output:
        args.output.write_text(json.dumps(
            {
                "schema": SCHEMA_VERSION, "model": args.model,
                "outcomes": [vars(outcome) for outcome in outcomes],
            },
            indent=2,
        ) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
