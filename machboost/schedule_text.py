"""Bot schedules in words, for the command line and for bots that manage bots."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
UNIT_SECONDS = {"m": 60, "h": 3_600, "d": 86_400}


def local_timezone(link: Path = Path("/etc/localtime")) -> str:
    """The IANA name is needed so that a schedule follows daylight saving time."""
    if name := os.environ.get("TZ", "").lstrip(":"):
        return name
    _, found, name = os.path.realpath(link).partition("/zoneinfo/")
    return name if found else "UTC"


def describe_schedule(schedule: dict[str, Any]) -> str:
    if schedule["kind"] == "interval":
        seconds = int(schedule["every_seconds"])
        for unit in ("d", "h", "m"):
            if seconds % UNIT_SECONDS[unit] == 0:
                return f"every {seconds // UNIT_SECONDS[unit]}{unit}"
        return f"every {seconds}s"
    if schedule["kind"] == "daily":
        days = schedule["weekdays"]
        when = "daily" if len(days) == 7 else ",".join(WEEKDAYS[day] for day in days)
        return f"{when} {schedule['at']} {schedule['timezone']}"
    return "manual"


def parsed_schedule(value: Any) -> dict[str, Any]:
    """Read a schedule written in words, the way a small model writes one."""
    words = " ".join(str(value or "manual").lower().replace(",", " ").split())
    if words in ("manual", "none", "never", "on demand", "null", "false"):
        return {"kind": "manual"}
    every = re.fullmatch(
        r"(?:every )?(\d+)? ?(m|min|minutes?|h|hours?|hourly|d|days?)", words
    )
    if every and (every[1] or words.startswith("every") or words == "hourly"):
        unit = "d" if every[2].startswith("d") else every[2][0]
        return {"kind": "interval", "every_seconds": int(every[1] or 1) * UNIT_SECONDS[unit]}
    clock = re.search(r"\b(\d{1,2})(?::(\d{2}))? ?(am|pm)?\b", words)
    if clock:
        hour, minute = int(clock[1]), int(clock[2] or 0)
        if clock[3] and 1 <= hour <= 12:
            hour = hour % 12 + (12 if clock[3] == "pm" else 0)
        if hour > 23 or minute > 59:
            raise ValueError("use a 24-hour time such as 08:30")
        schedule: dict[str, Any] = {
            "kind": "daily", "at": f"{hour:02}:{minute:02}", "timezone": local_timezone(),
        }
        names = re.findall(r"[a-z]+", words)
        if any(name.startswith(("weekday", "workday")) for name in names):
            schedule["weekdays"] = [0, 1, 2, 3, 4]
        elif any(name.startswith("weekend") for name in names):
            schedule["weekdays"] = [5, 6]
        elif days := {name[:3] for name in names} & set(WEEKDAYS):
            schedule["weekdays"] = sorted(WEEKDAYS.index(day) for day in days)
        return schedule
    raise ValueError("schedule must look like: manual, every 2h, daily 08:30, or mon,thu 18:00")
