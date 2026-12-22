from __future__ import annotations

import io
import resource
import socket
import threading
import time
import unittest
from unittest.mock import patch

from machboost.http_limits import (
    ConnectionLimiter,
    HTTPLimits,
    PollingDisconnectWatcher,
    RequestReader,
    ResponseWriter,
    has_disconnected,
    usable_connections,
)


class HTTPLimitsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server, self.client = socket.socketpair()
        self.addCleanup(self.server.close)
        self.addCleanup(self.client.close)

    def test_limits_come_from_the_environment(self) -> None:
        values = {"MACHBOOST_HTTP_MAX_CONNECTIONS": "7", "MACHBOOST_HTTP_READ_IDLE_SECONDS": "1.5"}
        with patch.dict("os.environ", values):
            limits = HTTPLimits.from_environment()
        self.assertEqual((limits.max_connections, limits.read_idle_seconds), (7, 1.5))
        with self.assertRaises(ValueError):
            HTTPLimits(write_stall_seconds=0)

    def test_reader_stops_waiting_for_an_idle_client(self) -> None:
        reader = io.BufferedReader(RequestReader(self.server, HTTPLimits(read_idle_seconds=0.05)))
        with self.assertRaises(TimeoutError):
            reader.readline()

    def test_reader_bounds_a_client_that_drips_bytes(self) -> None:
        limits = HTTPLimits(read_idle_seconds=1.0, read_total_seconds=0.3)
        reader = io.BufferedReader(RequestReader(self.server, limits))
        stop = threading.Event()

        def drip() -> None:
            while not stop.wait(0.02):
                self.client.send(b"x")

        thread = threading.Thread(target=drip)
        thread.start()
        started = time.monotonic()
        try:
            with self.assertRaises(TimeoutError):
                reader.read(10_000)
        finally:
            stop.set()
            thread.join()
        self.assertLess(time.monotonic() - started, 1.0)

    def test_writer_treats_a_stalled_reader_as_disconnected(self) -> None:
        writer = ResponseWriter(self.server, HTTPLimits(write_stall_seconds=0.1))
        with self.assertRaises(ConnectionResetError):
            writer.write(b"x" * 20_000_000)
        started = time.monotonic()
        with self.assertRaises(ConnectionResetError):
            writer.write(b"more")
        self.assertLess(time.monotonic() - started, 0.05)

    def test_writer_allows_a_slow_reader_that_keeps_progressing(self) -> None:
        writer = ResponseWriter(self.server, HTTPLimits(write_stall_seconds=0.3))
        payload = b"x" * 400_000
        received = bytearray()

        def read() -> None:
            while len(received) < len(payload):
                time.sleep(0.02)
                received.extend(self.client.recv(20_000))

        thread = threading.Thread(target=read)
        thread.start()
        self.assertEqual(writer.write(payload), len(payload))
        thread.join(timeout=5)
        self.assertEqual(bytes(received), payload)

    def test_watcher_cancels_only_when_the_client_leaves(self) -> None:
        watcher = PollingDisconnectWatcher(HTTPLimits(disconnect_poll_seconds=0.01))
        self.addCleanup(watcher.close)
        left = threading.Event()
        with watcher.watch(self.server, left):
            self.assertFalse(left.wait(0.1))
            self.client.close()
            self.assertTrue(left.wait(1.0))

    def test_unread_request_data_is_not_a_disconnect(self) -> None:
        self.client.send(b"pipelined")
        self.assertFalse(has_disconnected(self.server))
        self.assertEqual(self.server.recv(20), b"pipelined")

    def test_limiter_answers_the_excess_with_503(self) -> None:
        limiter = ConnectionLimiter(1)
        self.assertTrue(limiter.acquire(self.server))
        self.assertFalse(limiter.acquire(self.server))
        head, _, body = self.client.recv(1000).partition(b"\r\n\r\n")
        self.assertIn(b"503", head.splitlines()[0])
        self.assertIn(b"Content-Length: %d" % len(body), head)
        limiter.release()
        self.assertTrue(limiter.acquire(self.server))

    def test_connections_fit_the_file_limit(self) -> None:
        with (
            patch("machboost.http_limits.resource.getrlimit", return_value=(256, 256)),
            patch("machboost.http_limits.resource.setrlimit"),
        ):
            self.assertEqual(usable_connections(1000), 128)
        with (
            patch(
                "machboost.http_limits.resource.getrlimit",
                return_value=(256, resource.RLIM_INFINITY),
            ),
            patch("machboost.http_limits.resource.setrlimit") as raised,
        ):
            self.assertEqual(usable_connections(1000), 1000)
        raised.assert_called_once()


if __name__ == "__main__":
    unittest.main()
