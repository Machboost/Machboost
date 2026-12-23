"""Which Mac apps a bot may be given, and which none ever may."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

MAC_MODES = ("off", "ask", "act")
# Approvals name a connector; Mac apps have none.
MAC_SERVER_ID = "mac"
MAX_MAC_APPS = 50
MAX_APP_NAME_CHARS = 100
APP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")

# Passwords, security prompts, settings, anything that runs commands, and MachBoost, which
# decides what bots may do. Each entry also covers IDs that continue it after a dot or dash.
# `MacAppRules.blocked` in the app repeats this list, so that neither side relies on the other.
BLOCKED_APPS = (
    "io.machboost",
    "com.apple.keychainaccess", "com.apple.passwords", "com.1password", "com.agilebits",
    "com.bitwarden", "com.lastpass", "com.dashlane", "com.nordpass", "com.nordsec.nordpass",
    "com.keepersecurity", "com.callpod.keepermac", "me.proton.pass", "org.keepassxc",
    "com.hicknhacksoftware.macpass", "com.markmcguill.strongbox", "com.siber.roboform",
    "in.sinew.enpass", "in.sinew.enpass-desktop", "com.outercorner.secrets", "com.authy",
    "com.apple.systempreferences", "com.apple.systemsettings", "com.apple.securityagent",
    "com.apple.localauthentication", "com.apple.coreautha", "com.apple.loginwindow",
    "com.apple.coreservicesuiagent", "com.apple.usernotificationcenter",
    "com.apple.accessibility", "com.apple.universalaccessauthwarn", "com.apple.installer",
    "com.apple.migrateassistant", "com.apple.bluetoothuiserver", "com.apple.screensharing",
    "com.apple.diskutility", "com.apple.directoryutility", "com.apple.wifi",
    "com.apple.terminal", "com.apple.scripteditor2", "com.apple.automator", "com.apple.shortcuts",
    "com.googlecode.iterm2", "dev.warp", "net.kovidgoyal.kitty", "com.github.wez.wezterm",
    "org.alacritty", "io.alacritty", "com.mitchellh.ghostty", "co.zeit.hyper", "org.tabby",
    "com.termius", "com.panic.prompt", "com.runningwithcrayons.alfred", "com.raycast",
)


@dataclass(frozen=True)
class MacApp:
    """An app as its owner knows it, and as macOS does."""

    id: str
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not APP_ID.fullmatch(self.id):
            raise ValueError("each Mac app needs its bundle ID, such as com.apple.Notes")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("each Mac app needs a name")
        shown = " ".join("".join(item for item in self.name if item.isprintable()).split())
        object.__setattr__(self, "name", shown[:MAX_APP_NAME_CHARS] or self.id)

    @classmethod
    def from_dict(cls, value: Any) -> MacApp:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict) or set(value) - {"id", "name"}:
            raise ValueError("each Mac app must be an object with an id and a name")
        return cls(value.get("id"), value.get("name"))


def is_blocked_app(app_id: str) -> bool:
    key = app_id.casefold()
    return any(key == item or key.startswith((f"{item}.", f"{item}-")) for item in BLOCKED_APPS)


def allowed_apps(values: Any) -> tuple[MacApp, ...]:
    """Read the apps an owner chose, refusing those no bot may use."""
    if not isinstance(values, (list, tuple)) or len(values) > MAX_MAC_APPS:
        raise ValueError(f"mac_apps must be an array of at most {MAX_MAC_APPS} apps")
    apps = tuple(MacApp.from_dict(value) for value in values)
    if len({app.id for app in apps}) != len(apps):
        raise ValueError("each Mac app can be listed only once")
    if blocked := [app.name for app in apps if is_blocked_app(app.id)]:
        raise ValueError(f"no bot may use {', '.join(blocked)}")
    return apps
