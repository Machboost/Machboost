import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from machboost.coding_process import MAX_BUFFERED_CHARS, ProcessRunner

SOURCE = Path(__file__).resolve().parents[1]
WAIT_SECONDS = 10


def is_running(pid):
    result = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(result.stdout.strip()) and not result.stdout.startswith("Z")


def wait_until(condition):
    deadline = time.monotonic() + WAIT_SECONDS
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


class ProcessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runner = ProcessRunner(self.root)
        self.addCleanup(self.runner.close)

    def pid(self, name="pid"):
        path = self.root / name
        self.assertTrue(wait_until(lambda: path.exists() and path.read_text().strip()))
        return int(path.read_text())

    def test_output_arrives_while_the_command_runs(self):
        seen = []
        result = self.runner.run(
            "echo one; sleep 0.3; echo two >&2; exit 3", timeout=WAIT_SECONDS,
            on_output=lambda text: seen.append((text, time.monotonic())),
        )
        self.assertEqual((result.output, result.exit_code), ("one\ntwo\n", 3))
        self.assertGreater(seen[-1][1] - seen[0][1], 0.2)

    def test_a_server_left_with_an_ampersand_is_tracked_and_does_not_block(self):
        started = time.monotonic()
        result = self.runner.run("sleep 60 & echo $! > pid; echo up", timeout=WAIT_SECONDS)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual((result.output, result.process_id), ("up\n", "bg1"))
        pid = self.pid()
        self.runner.stop("bg1")
        self.assertFalse(is_running(pid))

    def test_a_command_that_ignores_a_polite_stop_still_ends(self):
        self.runner.run("trap '' TERM; echo $$ > pid; while true; do sleep 0.1; done", timeout=1, background=True)
        self.runner.stop("bg1")
        self.assertFalse(is_running(self.pid()))

    def test_a_background_command_that_fails_at_once_reports_it(self):
        result = self.runner.run("echo broken; exit 4", timeout=1, background=True)
        self.assertEqual((result.output, result.exit_code, result.process_id), ("broken\n", 4, None))

    def test_cancelling_and_timing_out_stop_the_whole_group(self):
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        for name, values in (("a", {"timeout": 30, "cancel": cancel}), ("b", {"timeout": 0.5})):
            with self.subTest(name=name):
                result = self.runner.run(f"sleep 60 & echo $! > {name}; echo part; wait", **values)
                self.assertEqual(result.output, "part\n")
                self.assertTrue(result.cancelled or result.timed_out)
                self.assertFalse(is_running(self.pid(name)))

    def test_long_output_keeps_both_ends(self):
        result = self.runner.run("echo first; yes | head -c 900000; echo last", timeout=WAIT_SECONDS)
        self.assertTrue(result.output.startswith("first"))
        self.assertTrue(result.output.endswith("last\n"))
        self.assertLess(len(result.output), MAX_BUFFERED_CHARS + 100)

    def test_closing_stops_everything_and_starts_nothing_new(self):
        self.runner.run("echo $$ > pid; sleep 60", timeout=1, background=True)
        pid = self.pid()
        self.runner.close()
        self.assertTrue(wait_until(lambda: not is_running(pid)))
        with self.assertRaises(RuntimeError):
            self.runner.run("true", timeout=1)

    def test_nothing_outlives_a_crash(self):
        script = (
            "import sys, time; from machboost.coding_process import ProcessRunner\n"
            f"runner = ProcessRunner({str(self.root)!r})\n"
            "runner.run('sleep 60 & echo $! > pid; sleep 60', timeout=1, background=True)\n"
            "print('up', flush=True); time.sleep(60)\n"
        )
        program = subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(SOURCE)},
        )
        program.stdout.readline()
        pid = self.pid()
        self.assertTrue(is_running(pid))
        program.kill()
        program.wait()
        program.stdout.close()
        self.assertTrue(wait_until(lambda: not is_running(pid)))


if __name__ == "__main__":
    unittest.main()
