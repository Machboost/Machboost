"""Kill, hang, and restart hosts while many clients stream through the gateway.

Set MACHBOOST_CHAOS_SECONDS, MACHBOOST_CHAOS_CLIENTS, or MACHBOOST_CHAOS_SEED for
a longer, larger, or repeatable run. One key may hold 64 requests, so more
clients than that are refused. MACHBOOST_CHAOS_REPORT=1 prints the totals.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import signal
import statistics
import threading
import time
import unittest
from urllib.error import HTTPError

from tests.pool_cluster import MODEL, Cluster, Host, answer, wait_until


SECONDS = float(os.environ.get("MACHBOOST_CHAOS_SECONDS", "15"))
CLIENTS = int(os.environ.get("MACHBOOST_CHAOS_CLIENTS", "40"))
SEED = int(os.environ.get("MACHBOOST_CHAOS_SEED", "7"))
TOKENS = 30


def openai_text(event: dict) -> str:
    return "".join(
        (choice.get("delta") or {}).get("content") or "" for choice in event.get("choices", ())
    )


def anthropic_text(event: dict) -> str:
    return (event.get("delta") or {}).get("text") or ""


def ollama_text(event: dict) -> str:
    return (event.get("message") or {}).get("content") or ""


PROTOCOLS = {
    "/api/chat": (ollama_text, lambda event: bool(event.get("done"))),
    "/v1/chat/completions": (openai_text, lambda event: event == "[DONE]"),
    "/v1/messages": (anthropic_text, lambda event: event.get("type") == "message_stop"),
}


def stream(cluster: Cluster, path: str, content: str) -> tuple[str, float]:
    """Read one answer the way a client would and name how it ended."""
    text_of, is_final = PROTOCOLS[path]
    payload = {
        "model": MODEL,
        "stream": True,
        "max_tokens": TOKENS,
        "messages": [{"role": "user", "content": content}],
    }
    started = time.monotonic()
    text, final, error = "", False, None
    try:
        with cluster.request(path, payload, timeout=60) as response:
            for line in response:
                data = line.decode().strip().removeprefix("data: ")
                if not data or data.startswith("event:"):
                    continue
                event = data if data == "[DONE]" else json.loads(data)
                if isinstance(event, dict):
                    error = error or event.get("error")
                    text += text_of(event)
                final = final or is_final(event)
    except HTTPError as exc:
        with exc:
            error = json.loads(exc.read()).get("error")
    except (OSError, ValueError) as exc:
        return f"broken: {type(exc).__name__}: {exc}", time.monotonic() - started
    seconds = time.monotonic() - started
    expected = answer(TOKENS)
    if error:
        if not expected.startswith(text):
            return "corrupt", seconds
        return ("interrupted" if text else f"refused: {error}"), seconds
    if not final or text.strip() != expected.strip():
        return "truncated", seconds
    return "complete", seconds


class PoolChaosTests(unittest.TestCase):
    def test_every_client_gets_a_whole_answer_or_an_error(self):
        choose = random.Random(SEED)
        peers = [Host(f"host-{index}", slots=8, tokens=TOKENS, token_delay=0.02) for index in range(5)]
        outcomes: Counter[str] = Counter()
        durations: list[float] = []
        faults: Counter[str] = Counter()
        with Cluster(*peers) as cluster, ThreadPoolExecutor(CLIENTS) as clients:
            finish_at = time.monotonic() + SECONDS
            finished = threading.Event()

            def client(number: int) -> list[tuple[str, float]]:
                results = []
                paths = list(PROTOCOLS)
                while not finished.is_set():
                    turn = len(results)
                    path = paths[(number + turn) % len(paths)]
                    results.append(stream(cluster, path, f"client {number} turn {turn}"))
                return results

            running = [clients.submit(client, number) for number in range(CLIENTS)]
            # One host stays up, so a refusal always means a missed failover.
            try:
                # A slow machine may need longer to go through both.
                while time.monotonic() < finish_at - 2 or len(faults) < 2:
                    host = choose.choice(peers[1:])
                    fault = choose.choice(("killed", "hung"))
                    faults[fault] += 1
                    if fault == "killed":
                        host.kill()
                        time.sleep(choose.uniform(0.2, 0.8))
                        host.start()
                    else:
                        host.signal(signal.SIGSTOP)
                        # Shorter and longer than the time taken to give up on a host.
                        time.sleep(choose.uniform(0.3, 3.0))
                        host.signal(signal.SIGCONT)
                    time.sleep(choose.uniform(0.1, 0.5))
                time.sleep(max(0.0, finish_at - time.monotonic()))
            finally:
                finished.set()
            for future in running:
                for outcome, seconds in future.result(timeout=60):
                    outcomes[outcome] += 1
                    durations.append(seconds)
            wait_until(
                lambda: all(host["online"] for host in cluster.json("/api/pool/status")["hosts"])
            )
            status = cluster.json("/api/pool/status")

        if os.environ.get("MACHBOOST_CHAOS_REPORT"):
            durations.sort()
            print(
                f"\nclients={CLIENTS} seconds={SECONDS:g} seed={SEED} faults={dict(faults)}\n"
                f"answers={dict(outcomes)} gateway={status['requests']}\n"
                f"seconds p50={statistics.median(durations):.2f} "
                f"p99={durations[int(len(durations) * 0.99)]:.2f} max={durations[-1]:.2f}"
            )
        self.assertEqual(set(outcomes) - {"complete", "interrupted"}, set(), outcomes)
        self.assertGreater(outcomes["complete"], outcomes["interrupted"])
        self.assertGreater(status["requests"]["failovers"], 0)
        self.assertTrue(faults["killed"] and faults["hung"], faults)
        self.assertEqual([host["in_flight"] for host in status["hosts"]], [0] * 6)
        self.assertEqual([host["reserved_requests"] for host in status["hosts"]], [0] * 6)


if __name__ == "__main__":
    unittest.main()
