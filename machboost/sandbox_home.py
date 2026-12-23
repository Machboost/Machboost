"""The home folder, temporary folder, and variables a sandboxed command works with.

Commands get a home folder of their own, so that package managers can keep caches and
settings as usual without reading the person's or leaving something there that would run
later, outside the sandbox. Each project has its own, so none can plant packages for another.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Collection, Iterable, Mapping

from .sandbox import SandboxError, real_path
from .sandbox_grants import state_home
from .sandbox_policy import TOOL_FOLDERS
from .sandbox_proxy import GO_PATH

LOGIN_SECONDS = 20
LSOF = "/usr/sbin/lsof"
LISTING_SECONDS = 10
# _CS_DARWIN_USER_TEMP_DIR and _CS_DARWIN_USER_CACHE_DIR, which Python has no names for.
SYSTEM_FOLDERS = (65537, 65538)
# Remote login, Kerberos, file and printer sharing, remote events, and screen sharing.
SYSTEM_PORTS = (22, 88, 139, 445, 548, 631, 3031, 3283, 5900, 8021)
KEPT_DAYS = 30
TEMPORARY_FOLDER = "/private/tmp"
TEMPORARY = "machboost-sandbox-"
# Everything else stays with MachBoost. Accounts keep passwords and keys in variables.
PLAIN_VARIABLES = {
    "PATH", "LANG", "TERM", "COLORTERM", "TZ", "SHELL", "USER", "LOGNAME", "EDITOR", "PAGER", "CLICOLOR",
    "NO_COLOR", "CI", "DEVELOPER_DIR", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "JAVA_HOME", "ANDROID_HOME",
    "GOROOT", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "PYENV_ROOT", "NVM_DIR", "VOLTA_HOME", "BUN_INSTALL",
    "DENO_INSTALL", "RBENV_ROOT", "ASDF_DIR", "CONDA_PREFIX", "VIRTUAL_ENV", "HOMEBREW_PREFIX",
    "HOMEBREW_CELLAR", "HOMEBREW_REPOSITORY", "CPATH", "LIBRARY_PATH", "PKG_CONFIG_PATH", "CC", "CXX",
    "CFLAGS", "CXXFLAGS", "LDFLAGS", "NODE_ENV", "FPATH", "MANPATH", "INFOPATH",
}
PLAIN_PREFIXES = ("LC_",)
# Noise that no command misses.
UNMENTIONED = re.compile(r"^(_|PWD|OLDPWD|SHLVL|HOME|TMPDIR|SSH_AUTH_SOCK|__CF.*|XPC_.*|TERM_.*|MACHBOOST_.*)$")
GIT_KEYS = (
    r"^(user\.(name|email)|init\.defaultbranch|core\.(autocrlf|eol|ignorecase|quotepath)"
    r"|pull\.|push\.default|merge\.conflictstyle)"
)


@lru_cache(maxsize=4)
def login_environment(shell: str) -> Mapping[str, str]:
    """The variables a login shell sets up. The person's own files run here, unconfined."""
    mark = "machboost-environment"
    try:
        found = subprocess.run(
            [shell, "-lc", f"printf '{mark}\\0'; /usr/bin/env -0"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=LOGIN_SECONDS,
        ).stdout.decode("utf-8", errors="surrogateescape")
    except (OSError, subprocess.TimeoutExpired):
        return dict(os.environ)
    pairs = found.partition(f"{mark}\0")[2].split("\0")
    return dict(pair.split("=", 1) for pair in pairs if "=" in pair) or dict(os.environ)


SWIFT_PROGRAM = """#!/bin/sh
case "$1" in
  build|run|test|package) step=$1; shift; set -- "$step" --disable-sandbox "$@" ;;
esac
exec /usr/bin/swift "$@"
"""


class CommandHome:
    def __init__(self, root: Path) -> None:
        self._real = Path.home()
        shelf = _shelf()
        shelf.mkdir(parents=True, exist_ok=True, mode=0o700)
        place = shelf / hashlib.sha256(str(root).encode("utf-8", "surrogateescape")).hexdigest()[:20]
        # Commands can only write in the inner folder. What decides how they start lies outside.
        self.folder = place / "home"
        self.git_settings = place / "gitconfig"
        self.programs = place / "bin"
        for folder in (place, self.folder, self.programs):
            folder.mkdir(exist_ok=True, mode=0o700)
        os.utime(place)
        _remove_old(shelf, keep=place)
        # Short, because the path of a socket may not exceed 104 characters.
        self.temporary = Path(tempfile.mkdtemp(prefix=f"{TEMPORARY}{os.getpid()}-", dir=TEMPORARY_FOLDER))
        # Apple's compilers ignore TMPDIR and share folders with every other program. A command
        # that could write there could swap the tools the person runs next.
        self.system = [
            real_path(folder) / self.temporary.name for name in SYSTEM_FOLDERS if (folder := os.confstr(name))
        ]
        for folder in self.system:
            folder.mkdir(mode=0o700)
        _remove_abandoned([Path(TEMPORARY_FOLDER), *(folder.parent for folder in self.system)])
        self._link_tools()
        self._write_settings()
        self._write_programs()

    def close(self) -> None:
        for folder in (self.temporary, *self.system):
            shutil.rmtree(folder, ignore_errors=True)

    def _link_tools(self) -> None:
        """Let tools find what is installed for the account. The sandbox keeps it read only."""
        for name in TOOL_FOLDERS:
            link, real = self.folder / name, self._real / name
            if not real.exists() or link.exists() or link.is_symlink():
                continue
            # An earlier command may have left a link here that leads somewhere else.
            if link.parent.resolve().is_relative_to(self.folder.resolve()):
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(real)

    def _write_settings(self) -> None:
        """Pass on who commits, but none of the programs and logins Git settings can name."""
        try:
            found = subprocess.run(
                ["git", "config", "--global", "--null", "--get-regexp", GIT_KEYS],
                cwd="/", capture_output=True, stdin=subprocess.DEVNULL,
            ).stdout.decode("utf-8", errors="replace")
        except OSError:
            found = ""
        sections = []
        for entry in filter(None, found.split("\0")):
            key, _, value = entry.partition("\n")
            section, _, name = key.partition(".")
            value = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            sections.append(f'[{section}]\n\t{name} = "{value}"\n')
        self.git_settings.write_text("".join(sections), encoding="utf-8")

    def _write_programs(self) -> None:
        """Swift confines its own steps, which macOS refuses inside another sandbox."""
        swift = self.programs / "swift"
        swift.write_text(SWIFT_PROGRAM, encoding="utf-8")
        swift.chmod(0o755)

    def environment(
        self, login: Mapping[str, str], *, proxy_port: int, wanted: set[str]
    ) -> tuple[dict[str, str], set[str]]:
        """The variables for a command, and the names of those it does not get."""
        kept = {
            name: value for name, value in login.items()
            if name in PLAIN_VARIABLES or name in wanted or name.startswith(PLAIN_PREFIXES)
        }
        withheld = {name for name in login if name not in kept and not UNMENTIONED.match(name)}
        proxy = f"http://127.0.0.1:{proxy_port}"
        home = str(self.folder)
        kept.update({
            "PATH": f"{self.programs}:{login.get('PATH') or os.defpath}",
            "HOME": home,
            # Where commands cannot leave a start file that changes what the next one does.
            "ZDOTDIR": str(self.programs),
            # Apple's frameworks look the home folder up elsewhere.
            "CFFIXED_USER_HOME": home,
            "TMPDIR": f"{self.temporary}/",
            "DIRHELPER_USER_DIR_SUFFIX": self.temporary.name,
            "xcrun_db": str(self.folder / "xcrun_db"),
            "HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1",
            "NODE_USE_ENV_PROXY": "1",
            "GOPROXY": f"{proxy}{GO_PATH.rstrip('/')}",
            # Go otherwise makes its cache read only, and nothing could clear it later.
            "GOFLAGS": "-modcacherw",
            "GIT_CONFIG_GLOBAL": str(self.git_settings),
            "GIT_TERMINAL_PROMPT": "0",
        })
        return kept, withheld


def foreign_ports(sessions: Collection[int]) -> set[int]:
    """Ports other programs listen on. Many local servers trust whoever can reach them.

    macOS only shows those of the same account. Those of the system are listed by hand.
    """
    try:
        found = subprocess.run(
            [LSOF, "-nP", "-a", "-u", str(os.getuid()), "-iTCP", "-sTCP:LISTEN", "-Fpn"],
            capture_output=True, text=True, errors="replace", timeout=LISTING_SECONDS,
        ).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxError("The sandbox could not list the servers running on this Mac.") from exc
    ports, ours = set(SYSTEM_PORTS), False
    for line in found.splitlines():
        kind, value = line[:1], line[1:]
        if kind == "p":
            ours = _is_ours(int(value), sessions)
        elif kind == "n" and not ours:
            port = value.rpartition(":")[2]
            if port.isdigit():
                ports.add(int(port))
    return ports


def _is_ours(process: int, sessions: Collection[int]) -> bool:
    try:
        return os.getsid(process) in sessions
    except OSError:
        return False


def _shelf() -> Path:
    if "MACHBOOST_HOME" in os.environ:
        return state_home() / "sandbox"
    return Path.home() / "Library/Caches/MachBoost/sandbox"


def _remove_abandoned(places: Iterable[Path]) -> None:
    """Clear what is left of a MachBoost that ended without closing, such as after a crash."""
    for place in places:
        for folder in place.glob(f"{TEMPORARY}*-*"):
            process = folder.name[len(TEMPORARY):].partition("-")[0]
            if not process.isdigit() or folder.is_symlink():
                continue
            try:
                if folder.stat().st_uid != os.getuid():
                    continue
                os.kill(int(process), 0)
            except ProcessLookupError:
                shutil.rmtree(folder, ignore_errors=True)
            except OSError:
                # Another MachBoost was faster, or the number belongs to someone else now.
                continue


def _remove_old(shelf: Path, *, keep: Path) -> None:
    oldest = time.time() - KEPT_DAYS * 86_400
    for folder in shelf.iterdir():
        if folder != keep and folder.is_dir() and not folder.is_symlink() and folder.stat().st_mtime < oldest:
            shutil.rmtree(folder, ignore_errors=True)
