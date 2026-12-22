from __future__ import annotations

from email.message import Message
import unittest
from unittest.mock import patch

from machboost.http_security import ALLOWED_ORIGINS_ENV, AllowlistRequestGuard


def headers(host=None, origin=None) -> Message:
    message = Message()
    for name, value in (("Host", host), ("Origin", origin)):
        for item in [value] if isinstance(value, str) else value or []:
            message[name] = item
    return message


class AllowlistRequestGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = AllowlistRequestGuard()

    def assertAllowed(self, guard=None, **values) -> None:
        self.assertIsNone((guard or self.guard).denial(headers(**values)), values)

    def assertDenied(self, guard=None, **values) -> None:
        self.assertIsNotNone((guard or self.guard).denial(headers(**values)), values)

    def test_local_clients_are_allowed(self) -> None:
        for host in (
            None,
            "localhost:11435",
            "LOCALHOST.",
            "127.0.0.1:11435",
            "[::1]:11435",
            "webui.localhost",
            "host.docker.internal:11435",
            "172.17.0.1:11435",
        ):
            self.assertAllowed(host=host)
        for origin in (
            "http://localhost:3000",
            "https://127.0.0.1",
            "http://[::1]:8080",
            "chrome-extension://abcdef",
            "moz-extension://abcdef",
            "vscode-webview://abcdef",
            "tauri://localhost",
        ):
            self.assertAllowed(host="localhost", origin=origin)

    def test_websites_and_rebinding_hosts_are_refused(self) -> None:
        for host in (
            "evil.example",
            "localhost.evil.example",
            "127.0.0.1.evil.example",
            "user@evil.example",
            "",
            "[broken",
        ):
            self.assertDenied(host=host)
        for origin in (
            "https://evil.example",
            "null",
            "",
            "http://192.168.1.20",
            "http://localhost.evil.example",
            "http://localhost@evil.example",
            "file://",
        ):
            self.assertDenied(host="localhost", origin=origin)

    def test_repeated_headers_are_refused(self) -> None:
        self.assertDenied(host=["localhost", "evil.example"])
        self.assertDenied(host="localhost", origin=["http://localhost", "https://evil.example"])

    def test_configured_hosts_origins_and_schemes(self) -> None:
        guard = AllowlistRequestGuard(
            ["studio.local", "https://chat.example.com", "myapp://"]
        )
        self.assertAllowed(guard, host="studio.local:11435", origin="http://studio.local:3000")
        self.assertAllowed(guard, host="localhost", origin="https://chat.example.com")
        self.assertAllowed(guard, host="localhost", origin="myapp://window")
        self.assertDenied(guard, host="localhost", origin="http://chat.example.com")
        self.assertDenied(guard, host="localhost", origin="https://chat.example.com:8443")
        self.assertDenied(guard, host="chat.example.com")

    def test_environment_and_extra_entries_are_combined(self) -> None:
        with patch.dict("os.environ", {ALLOWED_ORIGINS_ENV: "one.example, two.example,"}):
            guard = AllowlistRequestGuard.from_environment(["three.example"])
        for host in ("one.example", "two.example", "three.example"):
            self.assertAllowed(guard, host=host)

    def test_entries_that_would_disable_the_check_are_rejected(self) -> None:
        for entry in ("*", "https://*.example.com", "https://", "app://host", "host/path"):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                AllowlistRequestGuard([entry])


if __name__ == "__main__":
    unittest.main()
