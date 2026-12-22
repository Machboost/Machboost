from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

from machboost.access import PrincipalAccess
from machboost.accelerator import resolve_context
from machboost.request_inputs import (
    ImageFetchLimits,
    PublicImageFetcher,
    check_options,
    request_context,
    request_images,
    request_messages,
)
from machboost.team import TeamAccessError
from machboost.vision import decode_data_url


TRUSTED = PrincipalAccess()
REMOTE = PrincipalAccess(trusts_host_paths=False, may_fetch_models=False)
PIXEL = base64.b64encode(b"\x89PNG\r\n\x1a\nbytes").decode()


class FakeFetcher:
    def __init__(self) -> None:
        self.urls = []

    def fetch(self, url: str) -> bytes:
        self.urls.append(url)
        return b"fetched"


class RequestInputTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.secret = Path(temporary.name) / "secret.txt"
        self.secret.write_text("HOST SECRET", encoding="utf-8")
        self.fetcher = FakeFetcher()

    def test_remote_context_is_never_read_as_a_path(self) -> None:
        context = request_context([str(self.secret)], {}, REMOTE, backend="mlx")
        self.assertEqual(resolve_context(context), [str(self.secret)])

    def test_local_context_paths_are_read_per_request(self) -> None:
        options = {"context_paths": [str(self.secret)]}
        context = request_context("literal", options, TRUSTED, backend="mlx")
        texts = resolve_context(context)
        self.assertEqual(texts[0], "literal")
        self.assertIn("HOST SECRET", texts[1])
        self.assertIsNone(request_context(None, options, TRUSTED, backend="dflash"))

    def test_remote_options_cannot_name_files(self) -> None:
        for name in ("context_paths", "context", "vision_calibration"):
            with self.subTest(name=name), self.assertRaises(TeamAccessError):
                check_options({name: str(self.secret)}, REMOTE)
            check_options({name: str(self.secret)}, TRUSTED)

    def test_every_remote_image_shape_is_inlined(self) -> None:
        url = "https://images.example/cat.png"
        messages = [
            {"role": "user", "content": "x", "images": [PIXEL, url]},
            {"role": "user", "content": "x", "images": PIXEL},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "input_image", "image_url": url},
                    {"type": "image", "image": PIXEL, "path": str(self.secret)},
                ],
            },
        ]
        result = request_messages(messages, REMOTE, self.fetcher)

        sources = [*result[0]["images"], *result[1]["images"]]
        sources += [part["image_url"]["url"] for part in result[2]["content"][1:]]
        self.assertEqual(len(sources), 6)
        self.assertTrue(all(decode_data_url(source) for source in sources))
        self.assertNotIn(str(self.secret), repr(result))
        self.assertEqual(self.fetcher.urls, [url] * 3)
        self.assertIs(request_messages(messages, TRUSTED, self.fetcher), messages)

    def test_remote_image_paths_are_refused(self) -> None:
        for source in (str(self.secret), f"file://{self.secret}", "~/photo.png"):
            with self.subTest(source=source), self.assertRaises(TeamAccessError):
                request_images([source], REMOTE, self.fetcher)
            with self.assertRaises(TeamAccessError):
                part = {"type": "image_url", "image_url": {"url": source}}
                request_messages([{"content": [part]}], REMOTE, self.fetcher)


class _ImageHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.server.hosts.append(self.headers["Host"])
        if self.path == "/loop":
            self.send_response(302)
            self.send_header("Location", "/loop")
            self.end_headers()
        elif self.path == "/private":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest")
            self.end_headers()
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * 100)

    def log_message(self, *args: object) -> None:
        return


class PublicImageFetcherTests(unittest.TestCase):
    def test_private_addresses_are_refused(self) -> None:
        fetcher = PublicImageFetcher()
        for host in (
            "127.0.0.1",
            "localhost",
            "10.0.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "[::1]",
            "[fe80::1]",
            "[::ffff:127.0.0.1]",
            "[64:ff9b::7f00:1]",
        ):
            with self.subTest(host=host), self.assertRaises(TeamAccessError):
                fetcher.fetch(f"http://{host}/x")

    def test_a_host_with_any_private_address_is_refused(self) -> None:
        rows = [(0, 0, 0, "", (address, 80)) for address in ("93.184.216.34", "127.0.0.1")]
        with self.assertRaises(TeamAccessError):
            PublicImageFetcher(resolver=lambda *a, **k: rows).fetch("http://mixed.example/")

    def test_fetch_uses_the_checked_address_and_rechecks_redirects(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ImageHandler)
        server.hosts = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_port
        connect = socket.create_connection
        connected = []

        def redirect_public_address(address, **options):
            connected.append(address[0])
            return connect(("127.0.0.1", port), **options)

        def resolver(host, port, **_options):
            address = "93.184.216.34" if host == "images.example" else host
            return [(0, 0, 0, "", (address, port))]

        fetcher = PublicImageFetcher(ImageFetchLimits(fetch_bytes=100), resolver=resolver)
        small = PublicImageFetcher(ImageFetchLimits(fetch_bytes=99), resolver=resolver)
        with patch("machboost.request_inputs.socket.create_connection", redirect_public_address):
            self.assertEqual(len(fetcher.fetch("http://images.example/ok")), 100)
            with self.assertRaisesRegex(ValueError, "byte limit"):
                small.fetch("http://images.example/ok")
            with self.assertRaisesRegex(ValueError, "too many times"):
                fetcher.fetch("http://images.example/loop")
            with self.assertRaises(TeamAccessError):
                fetcher.fetch("http://images.example/private")
        self.assertEqual(set(connected), {"93.184.216.34"})
        self.assertEqual(set(server.hosts), {"images.example"})


if __name__ == "__main__":
    unittest.main()
