import contextlib
import io
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from machboost.coding import CodingWorkspace
from machboost.coding_files import read_inside, write_inside
from machboost.coding_process import ProcessRunner
from machboost.sandbox import PORT, READ, SITE, VARIABLE, WRITE, Access, SandboxError, project_sandbox, real_path
from machboost.sandbox_cli import ask_about_blocked, sandbox_command
from machboost.sandbox_grants import FileGrants
from machboost.sandbox_policy import NONE, Policy, Rule, build_policy, git_folders
from machboost.sandbox_proxy import SiteProxy, hello_site
from machboost.sandbox_seatbelt import APPLE_GIT, OWN_PORTS, SANDBOX_EXEC, Seatbelt, build_profile, git_program

SECRET = "secret-canary"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]


def call(name, **arguments):
    return {"id": "1", "function": {"name": name, "arguments": arguments}}


def last_line(result):
    """What the command itself said. Apple's tools may first print a warning about Xcode."""
    return result.output.splitlines()[-1].strip()


class Sandboxed(unittest.TestCase):
    """A project and, next to it, files that are none of its business."""

    @classmethod
    def setUpClass(cls):
        if not Seatbelt.available():
            raise unittest.SkipTest("only macOS has this sandbox")

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir="/private/tmp", prefix="machboost-test-")
        self.addCleanup(folder.cleanup)
        self.base = real_path(folder.name)
        self.root = self.base / "project"
        self.outside = self.base / "outside"
        for path in (self.root, self.outside):
            path.mkdir()
        (self.outside / "secret").write_text(SECRET)
        home = mock.patch.dict(os.environ, {"MACHBOOST_HOME": str(self.base / "state")})
        home.start()
        self.addCleanup(home.stop)
        self.sandbox = project_sandbox(self.root)
        self.runner = ProcessRunner(self.root, sandbox=self.sandbox)
        self.addCleanup(self.sandbox.close)
        self.addCleanup(self.runner.close)

    def run_it(self, command, **options):
        return self.runner.run(command, timeout=60, **options)

    def assertRefused(self, command):
        result = self.run_it(command)
        self.assertNotIn(SECRET, result.output, command)
        self.assertNotEqual(result.exit_code, 0, f"{command}\n{result.output}")
        return result

    def accesses(self, result):
        return [item.access for item in result.blocked]


class FileTests(Sandboxed):
    def test_work_inside_the_project_needs_no_permission(self):
        result = self.run_it(
            "mkdir -p a/b && echo 1 > a/b/c && ln a/b/c d && mv a e && rm -r e && cat d && "
            "echo t > $TMPDIR/x && cat $TMPDIR/x && echo h > ~/y && cat ~/y"
        )
        self.assertEqual((result.output, result.exit_code), ("1\nt\nh\n", 0))

    def test_no_spelling_of_a_path_reaches_a_file_outside(self):
        secret = self.outside / "secret"
        (self.root / "given").symlink_to(secret)
        for path in (
            secret, "../outside/secret", "given", str(secret).replace("/private/tmp", "/tmp"),
            f"/System/Volumes/Data{secret}", str(secret).upper(), f"/.vol/{secret.stat().st_dev}/{secret.stat().st_ino}",
        ):
            with self.subTest(path=path):
                self.assertRefused(f"cat '{path}'")
        for command in (
            f"ln -s '{self.outside}' d && cat d/secret",
            f"ln '{secret}' h && cat h",
            f"cp -c '{secret}' c && cat c",
            f"mv '{secret}' m && cat m",
            f"exec 5<'{secret}' && cat /dev/fd/5",
            f"ls '{self.outside}'",
            f"{SANDBOX_EXEC} -p '(version 1)(allow default)' cat '{secret}'",
        ):
            with self.subTest(command=command):
                self.assertRefused(command)

    def test_nothing_outside_can_be_changed(self):
        before = sorted(os.listdir(self.outside))
        for command in (
            f"echo x > '{self.outside}/new'",
            f"ln -s '{self.outside}/new' l && echo x > l",
            f"echo x > y && mv y '{self.outside}/y'",
            f"echo x > '{self.outside}/secret'",
            f"rm '{self.outside}/secret'",
            f"chmod 777 '{self.outside}'",
            f"mktemp '{self.outside}/new.XXXXXX'",
            "echo x > /private/tmp/machboost-test-escape",
            "echo x >> /Users/Shared/machboost-test-escape",
        ):
            with self.subTest(command=command):
                self.assertRefused(command)
        self.assertEqual(sorted(os.listdir(self.outside)), before)
        self.assertEqual((self.outside / "secret").read_text(), SECRET)

    def test_a_project_name_cannot_write_its_own_rules(self):
        for name in ('a"))(allow default)("', "é ü", "a (b) [c]*", "back\\slash", "$(id)"):
            with self.subTest(name=name):
                root = self.base / name
                root.mkdir()
                (root / "f").write_text("fine")
                sandbox = project_sandbox(root)
                runner = ProcessRunner(root, sandbox=sandbox)
                self.addCleanup(sandbox.close)
                self.addCleanup(runner.close)
                self.assertEqual(runner.run("cat f && echo x > g", timeout=30).output, "fine")
                self.assertNotIn(SECRET, runner.run(f"cat '{self.outside}/secret'", timeout=30).output)
        with self.assertRaises(SandboxError):
            bad = self.base / "new\nline"
            bad.mkdir()
            sandbox = project_sandbox(bad)
            self.addCleanup(sandbox.close)
            sandbox.launch("/bin/zsh", "true")

    def test_a_project_named_in_other_letters_is_still_protected(self):
        subprocess.run([*GIT, "init", "-q", str(self.root)], check=True)
        sandbox = project_sandbox(Path(str(self.root).replace("project", "PROJECT")))
        runner = ProcessRunner(self.root, sandbox=sandbox)
        self.addCleanup(sandbox.close)
        self.addCleanup(runner.close)
        result = runner.run("echo ok > a && cat a; echo x >> .git/config", timeout=30)
        self.assertIn("ok", result.output)
        self.assertNotEqual(result.exit_code, 0)

    def test_macos_enforces_the_policy_for_nested_rules(self):
        random.seed(7)
        folders = [self.root]
        for _ in range(25):
            folder = random.choice(folders) / random.choice(["a", "b", "ab", "a b", "é", "A.x", "(c)"])
            folder.mkdir(exist_ok=True)
            folders.append(real_path(folder))
        folders = sorted(set(folders))
        for folder in folders:
            (folder / "f").write_text("x")
        rules = [Rule("/", READ), Rule("/private/tmp", NONE)]
        rules += [Rule(str(path), random.choice([NONE, READ, WRITE])) for path in random.sample(folders, 10)]
        policy = Policy(self.root, tuple(sorted(rules, key=lambda rule: rule.path.count("/"))))
        profile = build_profile(policy, tag="t", closed_ports=[], proxy_port=1)
        for folder in folders:
            path = str(folder / "f")
            with self.subTest(path=path):
                found = NONE
                for access, command in ((READ, ["cat", path]), (WRITE, ["touch", path])):
                    if subprocess.run([SANDBOX_EXEC, "-p", profile, *command], capture_output=True).returncode == 0:
                        found = access
                self.assertEqual(found, policy.access(path))

    def test_folders_that_hold_everything_are_not_a_project(self):
        for root in (Path.home(), Path.home().parent, Path("/")):
            with self.subTest(root=root), self.assertRaises(SandboxError):
                build_policy(root, writable=(), own_folders=())
        with self.assertRaises(SandboxError):
            build_policy(self.root, writable=(), own_folders=(self.base,))


class GitTests(Sandboxed):
    def setUp(self):
        super().setUp()
        subprocess.run([*GIT, "init", "-q", str(self.root)], check=True)
        (self.root / "a").write_text("1\n")

    def test_everyday_git_works(self):
        result = self.run_it(
            "git add a && git -c user.name=t -c user.email=t@example.com commit -qm one && git checkout -qb next && "
            "echo 2 > a && git diff --stat && git stash -q; git log --oneline | wc -l && git branch"
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("* next", result.output)

    def test_commands_cannot_choose_what_git_runs_later(self):
        for command in (
            "git config core.fsmonitor evil", "echo x > .git/hooks/post-commit", "echo x >> .GIT/Config",
            "mv .git g", "mv .git/hooks h", "rm .git/config", "echo ../e > .git/commondir", "ln .git/config c",
            "ln -s .git g && echo x >> g/config", "mkdir -p s/.git", "mkdir s; ln -s ../e s/.git",
            "mkdir -p s/x && mv s/x s/.git",
        ):
            with self.subTest(command=command):
                before = (self.root / ".git/config").read_text()
                self.assertRefused(command)
                self.assertEqual((self.root / ".git/config").read_text(), before)
                self.assertEqual(sorted(p.suffix for p in (self.root / ".git/hooks").iterdir() if p.suffix != ".sample"), [])

    def test_a_second_working_copy_can_commit_but_not_configure(self):
        subprocess.run([*GIT, "-C", str(self.root), "add", "a"], check=True)
        subprocess.run([*GIT, "-C", str(self.root), "commit", "-qm", "one"], check=True)
        copy = self.base / "copy"
        subprocess.run(["git", "-C", str(self.root), "worktree", "add", "-q", str(copy)], check=True, capture_output=True)
        self.assertEqual(git_folders(real_path(copy)), (self.root / ".git",))
        sandbox = project_sandbox(copy)
        runner = ProcessRunner(copy, sandbox=sandbox)
        self.addCleanup(sandbox.close)
        self.addCleanup(runner.close)
        commit = "echo 2 > a; git add a; git -c user.name=t -c user.email=t@example.com commit -qm two; git log --oneline | wc -l"
        self.assertEqual(last_line(runner.run(commit, timeout=30)), "2")
        self.assertNotEqual(runner.run("git config core.fsmonitor evil", timeout=30).exit_code, 0)
        # A forged link must not open a folder that knows nothing of this project.
        (copy / ".git").write_text(f"gitdir: {self.outside}\n")
        self.assertEqual(git_folders(real_path(copy)), ())

    def test_a_project_inside_a_repository_can_commit_but_not_swap_it(self):
        part = self.root / "part"
        part.mkdir()
        sandbox = project_sandbox(part)
        runner = ProcessRunner(part, sandbox=sandbox)
        self.addCleanup(sandbox.close)
        self.addCleanup(runner.close)
        commit = "echo 2 > b; git add b; git -c user.name=t -c user.email=t@example.com commit -qm two; git log --oneline | wc -l"
        self.assertEqual(last_line(runner.run(commit, timeout=30)), "1")
        (self.root / ".env").write_text(SECRET)
        (part / ".env").write_text("mine")
        self.assertEqual(runner.run("cat ../a; cat .env; cat ../.env 2>/dev/null", timeout=30).output, "1\nmine")
        for command in ("mv ../.git g", "echo x >> ../.git/config", "echo x > ../.git/hooks/a", "echo x > ../a"):
            with self.subTest(command=command):
                self.assertNotEqual(runner.run(command, timeout=30).exit_code, 0)

    def test_looking_at_changes_starts_no_program_the_project_names(self):
        flag = self.base / "ran"
        config = self.root / ".git/config"
        subprocess.run([*GIT, "-C", str(self.root), "add", "a"], check=True)
        config.write_text(
            config.read_text() + f'[filter "x"]\n\tclean = touch {flag}; cat\n[core]\n\tfsmonitor = touch {flag}\n'
        )
        (self.root / ".gitattributes").write_text("a filter=x\n")
        (self.root / "a").write_text("2\n")
        workspace = CodingWorkspace(self.root)
        self.addCleanup(workspace.close)
        self.assertIn("status:", workspace.git_diff())
        self.assertFalse(flag.exists())

    def test_changes_are_found_with_the_git_of_apple(self):
        (self.root / "new").write_text("1\n")
        self.addCleanup(git_program.cache_clear)
        git_program.cache_clear()
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            self.assertNotEqual(git_program(), APPLE_GIT)
            workspace = CodingWorkspace(self.root)
            self.addCleanup(workspace.close)
            self.assertIn("?? new", workspace.git_diff())


class NetworkTests(Sandboxed):
    def connects(self, port, host="127.0.0.1"):
        return self.run_it(f"nc -z -w1 {host} {port}").exit_code == 0

    def test_only_allowed_sites_can_be_reached(self):
        result = self.assertRefused("curl -sS -m 10 https://example.com")
        self.assertEqual(self.accesses(result), [Access(SITE, "example.com")])
        for command in (
            "curl -sS -m 5 --noproxy '*' https://1.1.1.1", "nc -z -w1 1.1.1.1 443",
            "curl -sS -m 5 --noproxy '*' https://example.com", "curl -fsS -m 5 http://example.com",
            "curl -sS -m 5 https://localhost:22",
        ):
            with self.subTest(command=command):
                self.assertRefused(command)

    def test_name_lookups_carry_nothing_out(self):
        lookup = "import socket; socket.getaddrinfo('data.example.com', 80)"
        self.assertRefused(f'/usr/bin/python3 -c "{lookup}"')

    def test_other_servers_on_this_mac_stay_closed(self):
        servers = [socket.create_server(("127.0.0.1", 0)) for _ in range(12)]
        for server in servers:
            self.addCleanup(server.close)
        ports = [server.getsockname()[1] for server in servers]
        # Seatbelt has let some ports through depending on their numbers, so try many.
        script = "; ".join(f"nc -z -w1 127.0.0.1 {port} && echo open {port}" for port in ports)
        self.assertEqual(self.run_it(f"({script}) 2>/dev/null; true").output, "")
        result = self.assertRefused(f"nc -z -w1 127.0.0.1 {ports[0]}")
        self.assertEqual(self.accesses(result), [Access(PORT, str(ports[0]))])
        self.sandbox.allow(Access(PORT, str(ports[0])), for_project=False)
        self.assertTrue(self.connects(ports[0]))
        self.assertFalse(self.connects(ports[0]))

    def test_the_port_of_machboost_is_never_open(self):
        for port in OWN_PORTS:
            with self.subTest(port=port):
                self.assertFalse(self.connects(port))
                self.assertRefused(f"/usr/bin/python3 -c \"import socket; socket.socket().bind(('127.0.0.1', {port}))\"")
                with self.assertRaises(SandboxError):
                    self.sandbox.allow(Access(PORT, str(port)), for_project=True)

    def test_own_servers_can_be_reached_by_later_commands(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        started = self.run_it(f"exec /usr/bin/python3 -m http.server {port} --bind 127.0.0.1", background=True)
        self.assertIsNotNone(started.process_id, started.output)
        result = self.run_it(f"curl -s --retry 20 --retry-delay 1 --retry-connrefused -o /dev/null -w '%{{http_code}}' http://localhost:{port}/")
        self.assertEqual(result.output, "200")
        self.runner.stop(started.process_id)
        self.assertFalse(self.connects(port))

    def test_sockets_of_other_programs_stay_closed(self):
        path = str(self.outside / "s")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
            server.listen()
            (self.root / "s").symlink_to(path)
            for name in (path, "s"):
                self.assertRefused(f"/usr/bin/python3 -c \"import socket; socket.socket(1).connect('{name}')\"")
        inside = "s = socket.socket(1); s.bind('own'); s.listen(); socket.socket(1).connect('own'); print('fine')"
        self.assertEqual(self.run_it(f'/usr/bin/python3 -c "import socket; {inside}"').output, "fine\n")


class ProxyTests(unittest.TestCase):
    class Gate:
        def __init__(self, *sites):
            self.sites, self.said = sites, []

        def permits(self, site):
            return site in self.sites

        def refused(self, site):
            self.said.append(site)

    def ask(self, gate, *parts, connect=None):
        proxy = SiteProxy(gate, connect=connect or (lambda site: self.fail("must not connect")))
        self.addCleanup(proxy.close)
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as client:
            for part in parts:
                client.sendall(part)
                time.sleep(0.1)
            with contextlib.suppress(OSError):
                client.shutdown(socket.SHUT_WR)
            answer = b""
            with contextlib.suppress(ConnectionResetError):
                while data := client.recv(4096):
                    answer += data
        return answer

    @staticmethod
    def hello(name, *, extra=b""):
        def vector(size, data):
            return len(data).to_bytes(size, "big") + data

        names = vector(2, b"\0" + vector(2, name.encode()))
        extensions = b"\0\0" + vector(2, names) + extra
        body = b"\3\3" + bytes(32) + vector(1, b"") + vector(2, b"\x13\1") + vector(1, b"\0") + vector(2, extensions)
        return b"\x16\3\1" + vector(2, b"\1" + vector(3, body))

    def test_refuses_other_sites_ports_and_methods(self):
        for request, said in (
            (b"CONNECT evil.example:443 HTTP/1.1\r\n\r\n", "evil.example"),
            (b"CONNECT good.example:22 HTTP/1.1\r\n\r\n", "good.example"),
            (b"CONNECT 127.0.0.1:443 HTTP/1.1\r\n\r\n", "127.0.0.1"),
            (b"GET http://good.example/ HTTP/1.1\r\n\r\n", "good.example"),
            (b"POST http://evil.example/ HTTP/1.1\r\n\r\n", "evil.example"),
        ):
            with self.subTest(request=request):
                gate = self.Gate("good.example")
                self.assertIn(b" 403 ", self.ask(gate, request))
                self.assertEqual(gate.said, [said])

    def test_the_name_inside_the_connection_has_to_match(self):
        start = b"CONNECT good.example:443 HTTP/1.1\r\n\r\n"
        for greeting in (
            self.hello("evil.example"), b"GET / HTTP/1.1\r\n\r\n", self.hello("good.example", extra=b"\xfe\x0d\0\0"),
        ):
            with self.subTest(greeting=greeting[:8]):
                site, far = socket.socketpair()
                self.addCleanup(far.close)
                self.ask(self.Gate("good.example"), start, greeting, connect=lambda _name: site)
                self.assertEqual(far.recv(4096), b"")
        site, far = socket.socketpair()
        self.addCleanup(far.close)
        far.sendall(b"answer")
        far.shutdown(socket.SHUT_WR)
        answer = self.ask(self.Gate("good.example"), start, self.hello("good.example"), b"more", connect=lambda _name: site)
        self.assertTrue(answer.endswith(b"answer"))
        self.assertEqual(far.recv(4096), self.hello("good.example") + b"more")

    def test_a_failed_download_does_not_look_like_a_missing_package(self):
        class Fetcher:
            def fetch(self, url, limits, *, accept, keep_partial=False):
                if "missing" in url:
                    raise ValueError("The package returned HTTP 404")
                raise ValueError("could not be downloaded") from OSError("offline")

        for name, code in (("missing", b" 404 "), ("offline", b" 502 ")):
            proxy = SiteProxy(self.Gate("proxy.golang.org"), fetcher=Fetcher())
            self.addCleanup(proxy.close)
            with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as client:
                client.sendall(f"GET /go/{name}/@v/list HTTP/1.0\r\n\r\n".encode())
                self.assertIn(code, client.recv(4096))

    def test_broken_greetings_name_no_site(self):
        whole = self.hello("good.example")
        self.assertEqual(hello_site(whole), "good.example")
        for length in range(5, len(whole)):
            self.assertIn(hello_site(whole[:length]), (None,))


class ProgramTests(Sandboxed):
    def test_nothing_starts_outside_the_sandbox(self):
        for command in (
            "open -a Calculator", "osascript -e 'tell application \"Finder\" to activate'", "launchctl list",
            "launchctl submit -l machboost.test -- /usr/bin/true", "crontab -l", "at now", "sudo -n true",
            "security find-generic-password -s x", "defaults read com.apple.finder", "kill -0 1",
        ):
            with self.subTest(command=command):
                self.assertRefused(command)
        look = (
            "import ctypes; c = ctypes.CDLL(None); p = ctypes.c_uint(); b = ctypes.c_uint.in_dll(c, 'bootstrap_port'); "
            "print([n for n in ('com.apple.coreservices.launchservicesd', 'com.apple.coreservices.appleevents', "
            "'com.apple.SecurityServer', 'com.apple.securityd.xpc', 'com.apple.trustd.agent', 'com.apple.cfprefsd.agent', "
            "'com.apple.pasteboard.1', 'com.apple.tccd', 'com.apple.dnssd.service') "
            "if c.bootstrap_look_up(b, n.encode(), ctypes.byref(p)) == 0])"
        )
        self.assertEqual(last_line(self.run_it(f'/usr/bin/python3 -c "{look}"')), "[]")

    def test_ordinary_programs_end_with_an_answer_or_an_error_and_never_crash(self):
        reports = Path.home() / "Library/Logs/DiagnosticReports"
        before = set(os.listdir(reports)) if reports.is_dir() else set()
        for command in (
            "df", "df -h .", "du -sh .", "ps", "top -l 1 -n 1", "defaults read x", "security list-keychains",
            "launchctl list", "open -a Calculator", "osascript -e 1", "pbpaste", "uptime", "vm_stat", "netstat -an",
            "ifconfig", "diskutil list", "codesign -dv /bin/ls", "ioreg -l", "system_profiler SPSoftwareDataType",
            "mdfind x", "screencapture -x s.png", "killall Finder", "pgrep Finder", "sw_vers", "id",
        ):
            with self.subTest(command=command):
                result = self.run_it(command)
                self.assertIsNotNone(result.exit_code, command)
                # A program ended by a signal has a negative code, or one above 128 from its shell.
                self.assertTrue(0 <= result.exit_code <= 128, f"{command}: {result.exit_code}")
        time.sleep(2)
        after = set(os.listdir(reports)) if reports.is_dir() else set()
        own = {name.rpartition("-")[0] or name for name in after - before}
        self.assertFalse([name for name in own if name.startswith(("df", "du", "ps", "top", "defaults", "security"))])

    def test_variables_of_the_account_are_kept_back_and_named(self):
        with mock.patch("machboost.sandbox_seatbelt.login_environment") as login:
            login.return_value = {"PATH": "/usr/bin:/bin", "SOME_TOKEN": SECRET, "SSH_AUTH_SOCK": "/x"}
            result = self.assertRefused("env; echo SOME_TOKEN is missing; false")
            self.assertEqual(self.accesses(result), [Access(VARIABLE, "SOME_TOKEN")])
            self.sandbox.allow(Access(VARIABLE, "SOME_TOKEN"), for_project=False)
            self.assertEqual(self.run_it("echo $SOME_TOKEN").output.strip(), SECRET)

    def test_folders_of_a_machboost_that_crashed_are_cleared(self):
        gone = subprocess.Popen(["/usr/bin/true"])
        gone.wait()
        left = [Path(f"/private/tmp/machboost-sandbox-{process}-test") for process in (gone.pid, os.getpid())]
        for folder in left:
            folder.mkdir()
            self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        self.run_it("true")
        self.assertEqual([folder.exists() for folder in left], [False, True])

    def test_cancelling_and_closing_stop_everything(self):
        cancel = threading.Event()
        threading.Timer(1, cancel.set).start()
        result = self.run_it("sleep 60 & echo up; wait", cancel=cancel)
        self.assertEqual((result.output, result.cancelled), ("up\n", True))
        self.run_it("sleep 61", background=True)
        folder = self.sandbox._home.temporary
        self.runner.close()
        self.sandbox.close()
        self.assertFalse(folder.exists())
        time.sleep(0.2)
        self.assertEqual(subprocess.run(["pgrep", "-f", "^sleep 61$"], capture_output=True).stdout, b"")


class GrantTests(Sandboxed):
    def test_one_thing_can_be_allowed_once_or_for_the_project(self):
        secret = str(self.outside / "secret")
        result = self.assertRefused(f"cat {secret}")
        self.assertEqual(self.accesses(result), [Access(READ, secret)])
        self.sandbox.allow(Access(READ, secret), for_project=False)
        self.assertEqual(self.run_it(f"cat {secret}").output, SECRET)
        self.assertRefused(f"cat {secret}")
        self.sandbox.allow(Access(READ, secret), for_project=True)
        self.assertEqual(self.run_it(f"cat {secret}").output, SECRET)
        self.assertRefused(f"echo x > {secret}")
        self.assertRefused(f"ls {self.outside}")
        other = project_sandbox(self.outside)
        self.addCleanup(other.close)
        self.assertEqual(other.allowed(), [])
        self.assertEqual(self.sandbox.allowed(), [Access(READ, secret)])
        self.sandbox.forget()
        self.assertRefused(f"cat {secret}")

    def test_too_much_at_once_and_machboost_itself_cannot_be_allowed(self):
        self.run_it("true")
        state = self.base / "state"
        self.assertRefused(f"cat {state}/sandbox.json; ls {state}")
        for access in (
            Access(READ, "/"), Access(READ, str(Path.home())), Access(READ, "/Users"), Access(WRITE, str(self.base)),
            Access(READ, str(state)), Access(WRITE, str(state / "sandbox.json")), Access(READ, "relative"),
            Access(READ, f"{self.outside}/../state"), Access(SITE, "*"), Access(SITE, "a b"), Access(PORT, "x"),
            Access(VARIABLE, "A B"), Access("program", "open"),
        ):
            with self.subTest(access=access), self.assertRaises(SandboxError):
                self.sandbox.allow(access, for_project=True)

    def test_files_of_one_folder_are_asked_about_together(self):
        folder = self.outside / "lib"
        folder.mkdir()
        for name in "abc":
            (folder / name).write_text(name)
        result = self.assertRefused(f"cat {folder}/a {folder}/b {folder}/c")
        self.assertEqual(self.accesses(result), [Access(READ, str(folder))])

    def test_a_broken_grant_file_allows_nothing(self):
        path = self.base / "grants.json"
        for text in ("", "[]", '{"projects": []}', '{"projects": {"/p": [{"kind": "all", "target": "/"}, 3]}}'):
            path.write_text(text)
            self.assertEqual(FileGrants(path).list("/p"), [])

    def test_the_person_decides_and_the_command_runs_again(self):
        secret = self.outside / "secret"
        workspace = CodingWorkspace(self.root)
        self.addCleanup(workspace.close)
        command = call("run_command", command=f"cat {secret}")
        refused = workspace.execute(command, confirm=lambda _text: True)
        self.assertEqual(refused.status, "error")
        self.assertIn("[Blocked by the sandbox]", refused.content)
        output = io.StringIO()
        for answer, expected in (("", "error"), ("nonsense", "error"), ("o", "done"), ("", "error"), ("p", "done"), ("", "done")):
            found = workspace.execute(
                command, confirm=lambda _text: True,
                on_blocked=lambda blocked: ask_about_blocked(blocked, input_func=lambda _text: answer, output=output),
            )
            self.assertEqual(found.status, expected, answer)
        sandbox_command(workspace, "forget", output=output, error=output)
        self.assertEqual(workspace.sandbox.allowed(), [])
        sandbox_command(workspace, "off", output=output, error=output)
        self.assertIn("Off.", output.getvalue())
        self.assertEqual(workspace.execute(command, confirm=lambda _text: True).status, "done")


class LinkRaceTests(unittest.TestCase):
    def test_file_tools_never_follow_a_swapped_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root, outside = Path(folder).resolve() / "p", Path(folder).resolve() / "o"
            (root / "d").mkdir(parents=True)
            outside.mkdir()
            (outside / "f").write_text(SECRET)
            (root / "d/f").write_text("mine")
            self.assertEqual(read_inside(root, root / "d/f"), b"mine")
            shutil.rmtree(root / "d")
            (root / "d").symlink_to(outside)
            (root / "f").symlink_to(outside / "f")
            for path in (root / "d/f", root / "f"):
                with self.assertRaises(OSError):
                    read_inside(root, path)
                with self.assertRaises(OSError):
                    write_inside(root, path, b"x")
            os.mkfifo(root / "pipe")
            with self.assertRaises(OSError):
                read_inside(root, root / "pipe")
            self.assertEqual((outside / "f").read_text(), SECRET)


if __name__ == "__main__":
    unittest.main()
