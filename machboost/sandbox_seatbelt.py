"""Confine commands with Seatbelt, the sandbox built into macOS.

`sandbox-exec` reads a profile, gives up everything the profile does not list, and then
becomes the command. The limits hold for everything started from there and cannot be
lifted again from inside, not even by another `sandbox-exec`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Collection, Iterable, Optional, Sequence

from .relay import DEFAULT_RELAY_PORT
from .sandbox import (
    PORT,
    PROGRAM,
    READ,
    SITE,
    VARIABLE,
    WRITE,
    Access,
    Blocked,
    Launch,
    ProjectGrants,
    SandboxError,
    real_path,
)
from .sandbox_grants import state_home
from .sandbox_home import CommandHome, foreign_ports, login_environment
from .sandbox_policy import DEFAULT_SITES, NONE, SECRET_NAMES, Policy, build_policy, git_control, git_link, is_within
from .sandbox_proxy import SiteProxy
from .workspace import default_workspace_home

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Ports of MachBoost itself. They stay closed even while nothing listens on them, so that
# a command cannot pose as MachBoost either.
OWN_PORTS = (11435, DEFAULT_RELAY_PORT)
MAX_REPORTED = 6
# The system's log arrives a moment after the refusal.
REPORT_SECONDS = 0.4
REPORT_START_SECONDS = 3.0
MAX_REFUSALS = 500

# Without these, looking up the own user name, printing the time, and creating temporary
# files fail. None of them starts anything, opens a connection, or gives out private data.
SERVICES = (
    "com.apple.system.opendirectoryd.libinfo", "com.apple.system.opendirectoryd.membership",
    "com.apple.system.notification_center", "com.apple.bsd.dirhelper", "com.apple.logd",
    "com.apple.system.logger",
)
# Refused by name for a clear message. What they would do is closed in any case.
LAUNCHERS = (
    "/usr/bin/open", "/usr/bin/osascript", "/bin/launchctl", "/usr/bin/security", "/usr/bin/sudo",
    "/usr/bin/su", "/usr/bin/crontab", "/usr/bin/at", "/usr/bin/automator", "/usr/bin/shortcuts",
    "/usr/bin/defaults", "/usr/bin/ssh-agent", "/usr/bin/ssh-add", "/bin/ps",
)
SWIFT_FOLDER = r"/TemporaryDirectory\.[A-Za-z0-9]+(/|$)"
SITE_NAME = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+")
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
REFUSAL = re.compile(r"Sandbox: (?P<name>.+?)\(\d+\) deny\(\d+\) (?P<action>\S+) ?(?P<target>.*)")
REASONS = {
    READ: "it is outside this project",
    WRITE: "commands may only change files in this project",
    SITE: "the sandbox only opens package registries",
    PORT: "another program on this Mac is listening there",
    PROGRAM: "commands cannot start other apps or services",
}
GIT_REASON = "Git would run programs named there, outside the sandbox"
# Every program tries to look up names itself before it uses the proxy.
NAME_LOOKUP = "/private/var/run/mDNSResponder"
DIRECT_REASON = "only programs that use the proxy in HTTPS_PROXY can reach the internet, and only allowed sites"
OWN_REASON = "it belongs to MachBoost"


def quoted(text: str) -> str:
    """A profile string. The profile is a program, so nothing in a path may end the string."""
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        raise SandboxError("The sandbox cannot protect a folder with control characters in its name.")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_profile(
    policy: Policy, *, tag: str, closed_ports: Iterable[int], proxy_port: int, system_folders: Iterable[str] = ()
) -> str:
    """Later rules win over earlier ones, as long as they name the same operation."""
    told = f"(with message {quoted(tag)})"
    lines = [
        "(version 1)",
        "(deny default (with no-report))",
        "(allow process-exec process-fork)",
        f"(deny process-exec {' '.join(f'(literal {quoted(path)})' for path in LAUNCHERS)} {told})",
        "(allow signal process-info* (target same-sandbox))",
        "(allow sysctl-read)",
        "(allow system-socket system-sched)",
        "(allow ipc-posix-sem ipc-posix-shm)",
        f"(allow mach-lookup {' '.join(f'(global-name {quoted(name)})' for name in SERVICES)})",
        "(allow pseudo-tty)",
        f"(deny file-read* file-write* {told})",
    ]
    for rule in policy.rules:
        where = f"(subpath {quoted(rule.path)})"
        if rule.access == NONE:
            lines.append(f"(deny file-read* file-write* {where} {told})")
        elif rule.access == READ:
            lines.append(f"(allow file-read* {where})")
            lines.append(f"(deny file-write* {where} {told})")
        else:
            lines.append(f"(allow file-read* file-write* {where})")
    if policy.around is not None:
        lines.append(
            f"(deny file-read* (require-all (regex {quoted('^' + re.escape(str(policy.around)) + SECRET_NAMES)}) "
            f"(require-not (subpath {quoted(str(policy.root))}))) {told})"
        )
    # Swift makes its temporary folders here, whatever it is told. Nobody can list the
    # folders of other builds, and their names are random.
    lines += [
        f"(allow file-read* file-write* (regex {quoted('^' + re.escape(folder) + SWIFT_FOLDER)}))"
        for folder in system_folders
    ]
    control = [git_control(str(path), nested=False) for path in policy.git_folders]
    control += [f"^{re.escape(str(path))}$" for path in policy.git_folders]
    for folder in (str(policy.root), *policy.granted_writes):
        control += [git_control(folder, nested=True), git_link(folder)]
    allowed = {rule.path for rule in policy.rules if rule.access == WRITE}
    for pattern in control:
        lines.append(f"(deny file-write* (regex {quoted(pattern)}) {told})")
    lines += [
        # A person can allow one of these by name, which is then the last word on it.
        *(f"(allow file-write* (subpath {quoted(path)}))" for path in policy.granted_writes
          if any(re.search(pattern, path) for pattern in control)),
        # Finding a path means looking at every folder and link on the way.
        "(allow file-read-metadata (vnode-type DIRECTORY SYMLINK))",
        '(allow file-write-data file-ioctl (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper"))',
        '(allow file-read-data file-write-data (subpath "/dev/fd"))',
        '(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))',
        # Only terminals the command opened itself, never the one MachBoost runs in.
        '(allow file-read* file-write* file-ioctl (require-all (regex "^/dev/ttys[0-9]+$") '
        '(extension "com.apple.sandbox.pty")))',
        '(deny network* (with message ' + quoted(tag) + '))',
        '(allow network-bind network-inbound (local tcp "localhost:*"))',
        '(allow network-outbound (remote tcp "localhost:*"))',
    ]
    # The message has to differ from the one above. With the same message macOS takes both
    # rules for one, and then leaves some of the ports open without a word.
    told_port = f"(with message {quoted(tag + '-port')})"
    for port in sorted(set(closed_ports) - {proxy_port}):
        lines.append(f'(deny network-outbound (remote tcp "localhost:{port}") {told_port})')
    for port in OWN_PORTS:
        lines.append(f'(deny network-bind (local tcp "localhost:{port}") {told_port})')
    for path in sorted(allowed):
        lines.append(
            f"(allow network-bind (local unix-socket (subpath {quoted(path)})))"
            f"(allow network-outbound (remote unix-socket (subpath {quoted(path)})))"
        )
    return "\n".join(lines)


# What Git itself is made of. Large file storage is the one extension people rely on.
GIT_PROGRAMS = r"^(/usr/bin/git|/bin/(sh|bash)|/(Applications|Library|opt|usr/local|nix)/.*/(git|git-[a-z-]+))$"


APPLE_GIT = "/usr/bin/git"
XCRUN = "/usr/bin/xcrun"
XCRUN_SECONDS = 60


@lru_cache(maxsize=1)
def git_program() -> str:
    """The Git to confine with `reading_only`.

    Apple's only passes the call on. To find the real one in Xcode it starts other programs
    and writes a file, and a confined Git can do neither.
    """
    git = shutil.which("git") or "git"
    if git != APPLE_GIT:
        return git
    try:
        found = subprocess.run([XCRUN, "--find", "git"], capture_output=True, text=True, timeout=XCRUN_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return git
    return found.stdout.strip() if found.returncode == 0 and found.stdout.startswith("/") else git


def reading_only(root: Path, arguments: Sequence[str], *, runs: str = "") -> list[str]:
    """Confine a program MachBoost runs itself to look at a project.

    It works on files that commands may have prepared, so it cannot change anything,
    connect to anything, or read what the project should not see.
    """
    if not Seatbelt.available():
        return list(arguments)
    home = Path.home()
    own = (sys.prefix, sys.base_prefix, Path(__file__).parent, home / ".gitconfig", home / ".config/git")
    policy = build_policy(
        root, writable=(), own_folders=Seatbelt._own_folders(), readable=[Path(path) for path in own], home_is_fine=True
    )
    lines = ["(version 1)", "(allow default)", "(deny network*)", "(deny file-write*)", "(deny mach-lookup)"]
    for rule in policy.rules:
        verb = "deny" if rule.access == NONE else "allow"
        lines.append(f"({verb} file-read* (subpath {quoted(rule.path)}))")
    lines.append("(allow file-read-metadata (vnode-type DIRECTORY SYMLINK))")
    lines.append('(allow file-write-data (literal "/dev/null"))')
    if runs:
        lines.append("(deny process-exec*)")
        lines.append(f"(allow process-exec* (regex {quoted(runs)}))")
    return [SANDBOX_EXEC, "-p", "\n".join(lines), *arguments]


class Seatbelt:
    active = True

    @staticmethod
    def available() -> bool:
        return os.access(SANDBOX_EXEC, os.X_OK)

    def __init__(self, root: Path, *, own_ports: Iterable[int] = (), grants: ProjectGrants) -> None:
        self.root = real_path(root)
        self.grants = grants
        self.own_ports = {*OWN_PORTS, *own_ports}
        self._home: Optional[CommandHome] = None
        self._proxy: Optional[SiteProxy] = None
        self._log: Optional[_RefusalLog] = None
        self._lock = threading.Lock()
        self._once: list[Access] = []
        self._now: list[Access] = []
        self._sites: deque[str] = deque(maxlen=MAX_REFUSALS)
        self._withheld: set[str] = set()
        self._closed: set[int] = set()
        self._policy: Optional[Policy] = None

    # MARK: Sites, asked by the proxy

    def permits(self, site: str) -> bool:
        return site in DEFAULT_SITES or Access(SITE, site) in self._now

    def refused(self, site: str) -> None:
        self._sites.append(site)

    # MARK: Running

    def launch(self, shell: str, command: str, *, sessions: Collection[int] = ()) -> Launch:
        with self._lock:
            home, proxy, log = self._ready()
            self._now, self._once = [*self.grants.list(str(self.root)), *self._once], []
            now = self._now
            self._policy = build_policy(
                self.root,
                writable=(home.folder, home.temporary, *home.system),
                readable=(home.git_settings, home.programs),
                own_folders=self._own_folders(),
                granted=now,
            )
            opened = {int(item.target) for item in now if item.kind == PORT and item.target.isdigit()}
            closed = self.own_ports | (foreign_ports(sessions) - opened)
            self._closed = closed
            profile = build_profile(
                self._policy, tag=log.tag, closed_ports=closed, proxy_port=proxy.port,
                system_folders=[str(folder.parent) for folder in home.system],
            )
            wanted = {item.target for item in now if item.kind == VARIABLE}
            environment, self._withheld = home.environment(
                login_environment(shell), proxy_port=proxy.port, wanted=wanted
            )
            log.take()
            self._sites.clear()
        return Launch([SANDBOX_EXEC, "-p", profile, shell, "-c", command], environment)

    def _ready(self) -> tuple[CommandHome, SiteProxy, _RefusalLog]:
        if self._home is None:
            self._home = CommandHome(self.root)
            self._proxy = SiteProxy(self)
            self._log = _RefusalLog()
        assert self._proxy is not None and self._log is not None
        return self._home, self._proxy, self._log

    @staticmethod
    def _own_folders() -> tuple[Path, ...]:
        home = Path.home()
        return (
            state_home(), home / ".machboost", home / "Library/Application Support/MachBoost",
            # Bots, chats, and team keys are kept next to the workspaces.
            default_workspace_home().parent,
        )

    def close(self) -> None:
        with self._lock:
            for part in (self._log, self._proxy, self._home):
                if part is not None:
                    part.close()
            self._home = self._proxy = self._log = None

    # MARK: What was refused

    def blocked(self, output: str) -> list[Blocked]:
        policy, log = self._policy, self._log
        if policy is None or log is None:
            return []
        found: list[Blocked] = []
        for action, target in log.settled():
            item = self._refusal(policy, action, target)
            if item is not None:
                found.append(item)
        found += [
            replace(self._item(policy, Access(SITE, site)), allowable=SITE_NAME.fullmatch(site) is not None)
            for site in self._sites
        ]
        found += [
            Blocked(Access(VARIABLE, name), "variables of your account can hold passwords and keys")
            for name in sorted(self._withheld) if re.search(rf"\b{re.escape(name)}\b", output)
        ]
        return merged(found, policy)[:MAX_REPORTED]

    def _refusal(self, policy: Policy, action: str, target: str) -> Optional[Blocked]:
        if action.startswith("process-exec"):
            return Blocked(Access(PROGRAM, os.path.basename(target)), REASONS[PROGRAM], allowable=False)
        if action.startswith("network"):
            if target == NAME_LOOKUP:
                return None
            port = target.rpartition(":")[2]
            if port.isdigit() and int(port) in self.own_ports:
                return Blocked(Access(PORT, port), OWN_REASON, allowable=False)
            if port.isdigit() and int(port) in self._closed:
                return self._item(policy, Access(PORT, port))
            if target.startswith("/"):
                return Blocked(Access(PROGRAM, target), "it belongs to another program", allowable=False)
            return Blocked(Access(PROGRAM, "a direct connection"), DIRECT_REASON, allowable=False)
        if not target.startswith("/") or target.startswith("/dev/") or NOISE.search(target):
            return None
        if action.startswith("file-write"):
            return self._item(policy, Access(WRITE, target))
        # Tools look upward for settings all the time, and are content to find nothing.
        if action.startswith("file-read") and not is_within(str(policy.root), target):
            return self._item(policy, Access(READ, target))
        return None

    @staticmethod
    def _item(policy: Policy, access: Access) -> Blocked:
        if access.kind == WRITE and policy.access(access.target) == WRITE:
            return Blocked(access, GIT_REASON)
        return Blocked(access, REASONS[access.kind], allowable=policy.allowable(access))

    # MARK: What the person decided

    def allow(self, access: Access, *, for_project: bool) -> None:
        valid = {
            SITE: SITE_NAME.fullmatch(access.target) is not None,
            PORT: access.target.isdigit() and int(access.target) not in self.own_ports,
            VARIABLE: VARIABLE_NAME.fullmatch(access.target) is not None,
            READ: os.path.normpath(access.target) == access.target,
            WRITE: os.path.normpath(access.target) == access.target,
        }.get(access.kind, False)
        policy = self._policy or build_policy(self.root, writable=(), own_folders=self._own_folders())
        if not valid or not policy.allowable(access):
            raise SandboxError(f"The sandbox cannot open this on its own: {access.title}")
        if for_project:
            self.grants.add(str(self.root), access)
        else:
            self._once.append(access)

    def allowed(self) -> list[Access]:
        return self.grants.list(str(self.root))

    def forget(self) -> None:
        self._once.clear()
        self.grants.clear(str(self.root))

    def summary(self) -> str:
        return (
            "On. Commands can change this project and temporary files only, and reach package "
            "registries and their own local servers."
        )


# Programs look for these everywhere and do well without them.
NOISE = re.compile(
    r"/(\.DS_Store|\.CFUserTextEncoding|\.localized|\.GlobalPreferences[^/]*)$"
    r"|/Library/Preferences/com\.apple\.|^/private/var/folders/.+/C/com\.apple\."
)


def merged(found: Iterable[Blocked], policy: Policy) -> list[Blocked]:
    """One entry for each thing. Several files of one folder are offered as that folder."""
    items = list(dict.fromkeys(found))
    folders: dict[Access, list[Blocked]] = {}
    for item in items:
        if item.allowable and item.access.kind in (READ, WRITE) and item.reason != GIT_REASON:
            folders.setdefault(replace(item.access, target=os.path.dirname(item.access.target)), []).append(item)
    for folder, inside in folders.items():
        if len(inside) > 1 and policy.allowable(folder):
            items[items.index(inside[0])] = replace(inside[0], access=folder)
            items = [item for item in items if item not in inside[1:]]
    return items


class _RefusalLog:
    """Follow the system log for refusals of our own profile, which carry a secret tag."""

    def __init__(self) -> None:
        self.tag = f"machboost-{secrets.token_hex(12)}"
        self._found: deque[tuple[str, str]] = deque(maxlen=MAX_REFUSALS)
        self._started = threading.Event()
        self._changed = time.monotonic()
        # The shell waits for our end of the pipe, so the log ends when MachBoost does.
        script = '/usr/bin/log stream --style ndjson --predicate "$1" & read -r _; kill $!'
        predicate = f'process == "kernel" AND eventMessage CONTAINS "{self.tag}"'
        self._process = subprocess.Popen(
            ["/bin/sh", "-c", script, "sh", predicate],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._follow, name="machboost-sandbox-log", daemon=True)
        self._reader.start()
        self._started.wait(REPORT_START_SECONDS)

    def _follow(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self._started.set()
            try:
                message = json.loads(line)["eventMessage"]
            except (ValueError, KeyError, TypeError):
                continue
            match = REFUSAL.search(message.partition("\n")[0])
            if match:
                self._found.append((match["action"], match["target"].strip()))
                self._changed = time.monotonic()
        self._process.stdout.close()
        self._started.set()

    def settled(self) -> list[tuple[str, str]]:
        """Wait until the log has gone quiet, then hand over what it held."""
        began = time.monotonic()
        while time.monotonic() - max(began, self._changed) < REPORT_SECONDS and time.monotonic() - began < 2:
            time.sleep(0.02)
        return self.take()

    def take(self) -> list[tuple[str, str]]:
        found = []
        while self._found:
            found.append(self._found.popleft())
        return found

    def close(self) -> None:
        if self._process.stdin is not None:
            self._process.stdin.close()
        self._process.wait()
        self._reader.join(REPORT_START_SECONDS)
