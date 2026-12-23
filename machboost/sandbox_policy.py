"""What commands of a project may reach by default, and what may never be allowed."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Iterable, Optional, Sequence

from .sandbox import READ, WRITE, Access, SandboxError, real_path

NONE = "none"

# Package registries. Nothing else on the internet is open until the person allows it.
DEFAULT_SITES = (
    "registry.npmjs.org", "registry.yarnpkg.com",
    "pypi.org", "files.pythonhosted.org",
    "index.crates.io", "static.crates.io", "crates.io",
    # Go reaches its registry through MachBoost, see sandbox_proxy.
    "proxy.golang.org",
)
# Other people's files, other apps' data, and temporary files of other programs.
HIDDEN = (
    "/Users", "/Volumes", "/Network", "/private/tmp", "/private/var/folders", "/private/var/tmp",
    "/private/var/root", "/private/var/log", "/private/var/db/diagnostics", "/Library/Keychains",
    "/Library/Application Support",
    "/opt/homebrew/var", "/usr/local/var", "/cores",
)
# In the home folder. Not even a project that contains one of these can read it.
SECRET_FOLDERS = (
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".config/gcloud", ".config/gh",
    ".config/op", ".password-store", ".netrc", ".npmrc", ".pypirc", ".pgpass", ".git-credentials",
    ".zsh_history", ".bash_history", ".claude", ".codex", ".gemini",
    "Library/Keychains", "Library/Cookies", "Library/Mail", "Library/Messages", "Library/Safari",
    "Library/Containers", "Library/Group Containers", "Library/Application Support",
    "Library/LaunchAgents", "Library/Preferences",
)
# Where language tools live in the home folder. Read only, and only folders without logins.
TOOL_FOLDERS = (
    ".nvm", ".volta", ".fnm", ".local/share/fnm", ".bun/bin", ".deno/bin", "Library/pnpm",
    ".pyenv", ".local/share/uv", ".local/bin", ".local/lib", "Library/Python", "miniconda3", "anaconda3",
    ".cargo/bin", ".rustup", "go/bin", ".rbenv", ".asdf", ".local/share/mise", ".sdkman",
    ".swiftly", "Library/Developer/Toolchains",
)
SECRET_NAMES = r"/(.*/)?(\.env(\.[^/]*)?|\.npmrc|\.pypirc|\.netrc|[^/]*\.(pem|key|p12|pfx)|id_(rsa|dsa|ecdsa|ed25519))$"
# Git runs programs named in these files, later and outside any sandbox.
GIT_CONTROL = r"(config|config\.worktree|commondir|gitdir|hooks|info/attributes)"


@dataclass(frozen=True)
class Rule:
    path: str
    access: str


@dataclass(frozen=True)
class Policy:
    """Paths by what may be done with them. The longest matching path decides."""

    root: Path
    rules: tuple[Rule, ...]
    # Folders of Git data, whose settings and hooks stay read only.
    git_folders: tuple[Path, ...] = ()
    own_folders: tuple[Path, ...] = ()
    # The rest of the repository a project is part of. Readable, except for passwords.
    around: Optional[Path] = None
    # What the person allowed to be changed. Only this opens a setting or hook of Git.
    granted_writes: tuple[str, ...] = ()

    def access(self, path: str) -> str:
        found = NONE
        for rule in self.rules:
            if is_within(path, rule.path):
                found = rule.access
        return found

    def allowable(self, access: Access) -> bool:
        """Whether a person may open this at all. Too much at once is no single thing."""
        if access.kind not in (READ, WRITE):
            return True
        path = access.target
        if any(is_within(path, str(own)) or is_within(str(own), path) for own in self.own_folders):
            return False
        home = str(Path.home())
        wide = (*HIDDEN, home, *(os.path.join(home, name) for name in SECRET_FOLDERS), str(self.root))
        return path.startswith("/") and not any(is_within(folder, path) for folder in wide)


def is_within(path: str, folder: str) -> bool:
    return path == folder or folder == "/" or path.startswith(folder.rstrip("/") + "/")


def build_policy(
    root: Path,
    *,
    writable: Iterable[Path],
    readable: Iterable[Path] = (),
    own_folders: Iterable[Path],
    granted: Sequence[Access] = (),
    home_is_fine: bool = False,
) -> Policy:
    home = real_path(Path.home())
    own = tuple(_real(path) for path in own_folders)
    secret = [home / name for name in SECRET_FOLDERS]
    if is_within(str(home), str(root)) and not home_is_fine:
        raise SandboxError(
            "This folder holds your whole home folder, so the sandbox cannot protect it. "
            "Open one project folder instead."
        )
    if root in secret or any(is_within(str(root), str(path)) for path in own):
        raise SandboxError("This folder holds private data of other programs. Open a project folder instead.")
    rules = [Rule("/", READ)]
    rules += [Rule(path, NONE) for path in HIDDEN]
    rules += [Rule(str(_real(home / name)), READ) for name in TOOL_FOLDERS if (home / name).exists()]
    rules += [Rule(str(path), NONE) for path in (home, *secret, *own)]
    rules += [Rule(str(real_path(path)), READ) for path in readable if path.exists()]
    rules += [Rule(str(real_path(path)), WRITE) for path in (root, *writable)]
    git = git_folders(root)
    rules += [Rule(str(path), WRITE) for path in git]
    around = next((path.parent for path in git if is_within(str(root), str(path.parent))), None)
    if around is not None and not is_within(str(home), str(around)):
        rules.append(Rule(str(around), READ))
    else:
        around = None
    rules.sort(key=lambda rule: len(Path(rule.path).parts))
    policy = Policy(root, (), git, own, around)
    # Of two rules for one path the later one counts, and grants are the person's own.
    extra = [
        Rule(item.target, item.kind)
        for item in granted if item.kind in (READ, WRITE) and policy.allowable(item)
    ]
    ordered = sorted([*rules, *extra], key=lambda rule: len(Path(rule.path).parts))
    return Policy(root, tuple(ordered), git, own, around, tuple(rule.path for rule in extra if rule.access == WRITE))


def git_folders(root: Path) -> tuple[Path, ...]:
    """Git data outside the project that its commits are written to.

    A project can be part of a repository, or a second working copy of one. The file that
    says so lies in the project, where a command could have forged it, so the other side
    has to name this project too.
    """
    for folder in (root, *root.parents):
        entry = folder / ".git"
        if entry.is_symlink():
            return ()
        if entry.is_dir():
            return () if folder == root else (real_path(entry),)
        if not entry.is_file():
            continue
        try:
            text = entry.read_text(encoding="utf-8")
            data = real_path(folder / text.partition("gitdir:")[2].strip())
            if (data / "gitdir").is_file():
                linked = real_path(Path((data / "gitdir").read_text(encoding="utf-8").strip()))
                common = real_path(data / (data / "commondir").read_text(encoding="utf-8").strip())
                fits = linked == real_path(entry) and data.parent == common / "worktrees"
                return (common,) if fits else ()
        except (OSError, ValueError):
            pass
        return ()
    return ()


def _real(path: Path) -> Path:
    try:
        return real_path(path)
    except OSError:
        return path


def git_control(folder: str, *, nested: bool) -> str:
    """Match what decides which programs Git starts, in any spelling macOS accepts."""
    start = "^" + re.escape(folder)
    if nested:
        start += r"/(.*/)?\.git"
    return any_case(start + "/((modules|worktrees)/(.*/)?)?" + GIT_CONTROL + "(/|$)", keep=len(re.escape(folder)) + 1)


def git_link(folder: str) -> str:
    """Match what makes a folder a repository, so that none is swapped for another."""
    return any_case("^" + re.escape(folder) + r"/(.*/)?\.git$", keep=len(re.escape(folder)) + 1)


def any_case(pattern: str, *, keep: int = 0) -> str:
    """Seatbelt has no switch for ignoring case, and the disk does ignore it."""
    return pattern[:keep] + re.sub(
        r"[A-Za-z]", lambda found: f"[{found[0].lower()}{found[0].upper()}]", pattern[keep:]
    )
