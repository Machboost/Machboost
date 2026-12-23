"""What a repository tells coding agents: its instructions and its skills."""

from __future__ import annotations

from dataclasses import dataclass
import platform
from pathlib import Path
import subprocess
from typing import Iterator, Optional

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
MAX_INSTRUCTION_CHARS = 24_000
SKILL_FOLDERS = (".agents/skills", ".claude/skills")
SKILL_FILE = "SKILL.md"
MAX_SKILLS = 20
MAX_SKILL_DESCRIPTION = 240
MAX_FRONT_MATTER_LINES = 40
# Worth naming, because models otherwise try "python" or a package manager that is absent.
PROGRAMS = ("git", "python3", "uv", "node", "npm", "pnpm", "bun", "go", "cargo", "swift", "make", "pytest")
PROGRAM_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: str


def available_programs(shell: str) -> str:
    """Name the usual programs a login shell finds here."""
    try:
        found = subprocess.run(
            [shell, "-lc", f"for name in {' '.join(PROGRAMS)}; do whence -p $name; done"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PROGRAM_TIMEOUT_SECONDS,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    names = {Path(line).name for line in found.splitlines()}
    listed = ", ".join(name for name in PROGRAMS if name in names)
    system = f"{platform.system().replace('Darwin', 'macOS')} with {Path(shell).name}. Installed: {listed}."
    if "python3" in names and "pytest" not in names:
        system += " There is no pytest here, so run Python tests with python3 -m unittest."
    return system


def project_instructions(root: Path) -> tuple[str, list[str]]:
    """Read the repository's own agent instructions and the files they came from."""
    root = root.resolve()
    sections: list[str] = []
    names: list[str] = []
    seen: set[Path] = set()
    for name in INSTRUCTION_FILES:
        path = _inside(root, root / name)
        # The two names are often links to one file.
        if path is None or path in seen:
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            continue
        seen.add(path)
        if text:
            names.append(name)
            sections.append(f"## {name}\n{text}")
    text = "\n\n".join(sections)
    if len(text) > MAX_INSTRUCTION_CHARS:
        text = text[:MAX_INSTRUCTION_CHARS] + "\n[project instructions truncated]"
    return text, names


def project_skills(root: Path) -> list[Skill]:
    """List the skills kept in the repository. Each stays unread until it is needed."""
    root = root.resolve()
    skills: dict[str, Skill] = {}
    for file in _skill_files(root):
        try:
            with file.open(encoding="utf-8") as stream:
                lines = [line.rstrip("\n") for _, line in zip(range(MAX_FRONT_MATTER_LINES), stream)]
        except (OSError, ValueError):
            continue
        fields = _front_matter(lines)
        name = fields.get("name") or file.parent.name
        description = " ".join(fields.get("description", "").split())[:MAX_SKILL_DESCRIPTION]
        if description:
            skills.setdefault(name, Skill(name, description, str(file.relative_to(root))))
    return list(skills.values())[:MAX_SKILLS]


def project_guidance(root: Path) -> tuple[str, list[str]]:
    """Everything the repository adds to the prompt, with the files it came from."""
    text, names = project_instructions(root)
    skills = project_skills(root)
    if skills:
        listed = "\n".join(f"- {skill.path}: {skill.description}" for skill in skills)
        text = f"{text}\n\n## Skills\nRead a file here when the task matches it.\n{listed}".strip()
        names = [*names, f"{len(skills)} skill{'s' if len(skills) > 1 else ''}"]
    return text, names


def _skill_files(root: Path) -> Iterator[Path]:
    for name in SKILL_FOLDERS:
        folder = root / name
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            continue
        for entry in entries:
            path = _inside(root, entry / SKILL_FILE)
            if path is not None:
                yield path


def _inside(root: Path, path: Path) -> Optional[Path]:
    """Follow links, but only to files within the repository."""
    try:
        resolved = path.resolve()
        resolved.relative_to(root)
        return resolved if resolved.is_file() else None
    except (OSError, ValueError):
        return None


def _front_matter(lines: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    if not lines or lines[0].strip() != "---":
        return fields
    key = ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line[:1].isspace() and key:
            fields[key] = f"{fields[key]} {line.strip()}".strip()
        elif ":" in line:
            key, _, value = line.partition(":")
            key = key.strip().lower()
            value = value.strip()
            fields[key] = "" if value in {">", "|", ">-", "|-"} else value.strip("\"'")
    return fields
