import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1]
WAIT_SECONDS = 10


def is_running(pid):
    result = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(result.stdout.strip()) and not result.stdout.startswith("Z")


def setUpModule():
    # Commands keep their caches here instead of among the person's own.
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    home = mock.patch.dict(os.environ, {"MACHBOOST_HOME": folder.name})
    home.start()
    unittest.addModuleCleanup(home.stop)


class HostTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "a.txt").write_text("one\n")
        self.host = subprocess.Popen(
            [sys.executable, "-m", "machboost.coding_host", "--root", str(self.root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=SOURCE, env={**os.environ, "MACHBOOST_API_TOKEN": "needle"},
        )
        self.addCleanup(self.stop)
        self.next_id = 0
        self.events = []

    def stop(self):
        self.host.kill()
        self.host.wait()
        for stream in (self.host.stdin, self.host.stdout):
            try:
                stream.close()
            except BrokenPipeError:
                pass

    def send(self, method, **params):
        self.next_id += 1
        line = json.dumps({"id": self.next_id, "method": method, "params": params})
        self.host.stdin.write(line.encode() + b"\n")
        self.host.stdin.flush()
        return self.next_id

    def answer(self, request_id):
        while True:
            message = json.loads(self.host.stdout.readline())
            if message.get("event"):
                self.events.append(message)
            elif message["id"] == request_id:
                return message

    def ask(self, method, **params):
        return self.answer(self.send(method, **params))

    @staticmethod
    def call(name, **arguments):
        return {"id": "c1", "function": {"name": name, "arguments": arguments}}

    def test_tools_come_with_their_effects(self):
        opened = self.ask("open")["result"]
        effects = {tool["definition"]["function"]["name"]: tool["effect"] for tool in opened["tools"]}
        self.assertEqual(effects["read_file"], "read")
        self.assertEqual(effects["write_file"], "edit")
        self.assertNotIn("apply_patch", effects)
        self.assertEqual(effects["run_command"], "command")
        self.assertEqual(effects["read_web_page"], "network")
        self.assertEqual(effects["web_search"], "network")
        self.assertIn("{policy}", opened["prompt"])

    def test_nothing_but_a_read_runs_without_its_token(self):
        (self.root / ".env").write_text("KEY=needle\n")
        edit = self.call("replace_in_file", path="a.txt", old_text="one", new_text="two")
        for call in (
            edit, self.call("Write", file_path="b.txt", content="x"), self.call("bash", command="touch b.txt"),
            self.call("read_file", path=".env"), self.call("read_web_page", url="https://example.com"),
            self.call("web_search", query="private words"),
        ):
            for token in (None, "", "guess"):
                with self.subTest(call=call["function"]["name"], token=token):
                    result = self.ask("run", call=call, token=token)["result"]
                    self.assertEqual(result["status"], "error")
                    self.assertIn("not what was approved", result["content"])
        self.assertEqual((self.root / "a.txt").read_text(), "one\n")
        self.assertFalse((self.root / "b.txt").exists())
        self.assertEqual(self.ask("run", call=self.call("read_file", path="a.txt"))["result"]["status"], "done")

    def test_an_approval_covers_only_what_was_shown(self):
        edit = self.call("replace_in_file", path="a.txt", old_text="one", new_text="two")
        prepared = self.ask("prepare", call=edit)["result"]
        self.assertIn("-one\n+two", prepared["description"])
        other = self.call("replace_in_file", path="a.txt", old_text="one", new_text="evil")
        self.assertEqual(self.ask("run", call=other, token=prepared["token"])["result"]["status"], "error")
        (self.root / "a.txt").write_text("one more\n")
        self.assertEqual(self.ask("run", call=edit, token=prepared["token"])["result"]["status"], "error")
        self.assertEqual((self.root / "a.txt").read_text(), "one more\n")

        prepared = self.ask("prepare", call=edit)["result"]
        done = self.ask("run", call=edit, token=prepared["token"])["result"]
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["changes"][0]["path"], "a.txt")
        self.assertEqual((self.root / "a.txt").read_text(), "two more\n")

    def run_command(self, command, **arguments):
        call = self.call("run_command", command=command, **arguments)
        token = self.ask("prepare", call=call)["result"]["token"]
        return self.send("run", call=call, token=token)

    def test_output_is_streamed_and_a_command_can_be_stopped(self):
        started = time.monotonic()
        request = self.run_command("echo ready; env | grep -c needle; sleep 60")
        message = json.loads(self.host.stdout.readline())
        self.assertEqual((message["id"], message["event"]), (request, "output"))
        self.assertTrue(message["text"].startswith("ready"))
        self.send("cancel", target=request)
        result = self.answer(request)["result"]
        self.assertIn("Stopped by the user.", result["content"])
        self.assertLess(time.monotonic() - started, WAIT_SECONDS)

    def background(self):
        self.answer(self.run_command("echo $$ > pid; sleep 60", background=True))
        self.assertEqual(self.ask("jobs")["result"]["jobs"][0]["id"], "bg1")
        pid = int((self.root / "pid").read_text())
        self.assertTrue(is_running(pid))
        return pid

    def assertEnds(self, pid):
        deadline = time.monotonic() + WAIT_SECONDS
        while is_running(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(is_running(pid))

    def test_everything_ends_when_the_other_program_does(self):
        pid = self.background()
        self.host.stdin.close()
        self.assertEqual(self.host.wait(WAIT_SECONDS), 0)
        self.assertEnds(pid)

    def test_everything_ends_when_the_host_is_told_to(self):
        pid = self.background()
        self.host.send_signal(signal.SIGTERM)
        self.host.wait(WAIT_SECONDS)
        self.assertEnds(pid)

    def test_everything_ends_when_the_host_is_killed(self):
        pid = self.background()
        self.host.kill()
        self.host.wait(WAIT_SECONDS)
        self.assertEnds(pid)

    def test_bad_requests_get_an_answer(self):
        self.host.stdin.write(b"nonsense\n")
        self.host.stdin.flush()
        self.assertIn("error", json.loads(self.host.stdout.readline()))
        self.assertIn("unknown method", self.ask("launch")["error"])
        self.assertIn("error", self.ask("run"))
        self.assertEqual(self.ask("jobs")["result"], {"jobs": []})


if __name__ == "__main__":
    unittest.main()
