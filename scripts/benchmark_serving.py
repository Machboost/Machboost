#!/usr/bin/env python3
"""Compare OpenAI-compatible servers under load, using streaming chat requests.

    benchmark_serving.py http://127.0.0.1:11435 MODEL burst --levels 1,4,16
    benchmark_serving.py http://127.0.0.1:11435 MODEL mixed
    benchmark_serving.py http://127.0.0.1:11435 MODEL followup
    benchmark_serving.py http://127.0.0.1:11435 MODEL churn --levels 16,32

``burst`` sends simultaneous requests. ``mixed`` measures how six streaming
replies and a new short chat fare while a long prompt is read. ``followup``
measures the second turn of one long conversation. ``churn`` has people come
and go: each asks again as soon as a reply ends, and the replies differ in
length. Results print as JSON lines.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import random
import statistics
import threading
import time
from typing import Any, Optional
from urllib.request import Request, urlopen


# Concrete subjects, so replies run to the token limit and load stays even.
SUBJECTS = (
    "tides", "bread", "volcanoes", "chess", "bridges", "coral reefs", "trains", "glass",
    "honeybees", "clocks", "sailing", "maps", "deserts", "violins", "paper", "glaciers",
    "owls", "tea", "rockets", "soil", "lenses", "rivers", "salt", "kites",
    "wool", "storms", "caves", "ink", "moss", "gears", "lakes", "seeds",
)


# People who come and go ask for replies of these lengths, so that replies keep ending
# and starting at different moments.
CHURN_TOKENS = (24, 48, 96, 160, 256)
# The first replies start together, which is the burst test. They are not counted.
CHURN_WARMUP_SECONDS = 3.0


@dataclass
class Reply:
    first_token: Optional[float] = None
    seconds: float = 0.0
    tokens: int = 0
    text: str = ""
    gaps: list[float] = field(default_factory=list)
    error: Optional[str] = None


class ChatClient:
    def __init__(self, endpoint: str, model: str, timeout: float) -> None:
        self.url = endpoint.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout

    def ask(self, messages: list[dict[str, str]], max_tokens: int) -> Reply:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = Request(
            self.url, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        reply, started = Reply(), time.perf_counter()
        last = started
        try:
            with urlopen(request, timeout=self.timeout) as response:
                for line in response:
                    if not line.startswith(b"data: {"):
                        continue
                    row = json.loads(line[6:])
                    reply.tokens = (row.get("usage") or {}).get("completion_tokens") or reply.tokens
                    for choice in row.get("choices") or []:
                        content = (choice.get("delta") or {}).get("content")
                        if not content:
                            continue
                        now = time.perf_counter()
                        if reply.first_token is None:
                            reply.first_token = now - started
                        else:
                            reply.gaps.append(now - last)
                        last = now
                        reply.text += content
        except (OSError, ValueError) as exc:
            reply.error = str(exc)
        reply.seconds = time.perf_counter() - started
        if not reply.tokens and reply.first_token is not None:
            reply.tokens = len(reply.gaps) + 1  # Older servers send one token per event.
        return reply


def user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


def together(calls: list[Any]) -> tuple[list[Reply], float]:
    replies: list[Any] = [None] * len(calls)
    start = threading.Event()

    def run(index: int) -> None:
        start.wait()
        replies[index] = calls[index]()

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(calls))]
    for thread in threads:
        thread.start()
    began = time.perf_counter()
    start.set()
    for thread in threads:
        thread.join()
    return replies, time.perf_counter() - began


def burst(client: ChatClient, users: int, rounds: int, max_tokens: int) -> dict[str, Any]:
    replies, elapsed = [], 0.0
    for round_index in range(rounds):
        nonce = f"{time.time():.3f}-{round_index}"
        calls = [
            lambda index=index: client.ask(
                user(
                    f"[{nonce}-{index}] Write a detailed 600 word essay about "
                    f"{SUBJECTS[index % len(SUBJECTS)]}. Do not stop early."
                ),
                max_tokens,
            )
            for index in range(users)
        ]
        batch, seconds = together(calls)
        replies += batch
        elapsed += seconds
    done = [reply for reply in replies if reply.error is None and reply.first_token is not None]
    return {
        "test": "burst",
        "users": users,
        "requests": len(replies),
        "failed": len(replies) - len(done),
        "tokens_per_second": round(sum(reply.tokens for reply in done) / elapsed, 1),
        "first_token_p50": _median(reply.first_token for reply in done),
        "first_token_max": round(max((reply.first_token for reply in done), default=0), 3),
    }


def mixed(client: ChatClient, facts: int) -> dict[str, Any]:
    results: dict[str, Reply] = {}

    def background(name: str, text: str, max_tokens: int) -> threading.Thread:
        thread = threading.Thread(
            target=lambda: results.__setitem__(name, client.ask(user(text), max_tokens))
        )
        thread.start()
        return thread

    threads = [
        background(f"stream{index}", f"[{time.time()}] Write a 900 word essay about {SUBJECTS[index]}.", 500)
        for index in range(6)
    ]
    time.sleep(2.5)
    threads.append(background("long", f"{time.time()} {_facts(facts)} Summarize.", 20))
    time.sleep(0.4)
    short = client.ask(user("Say hello."), 12)
    for thread in threads:
        thread.join()
    gaps = [gap for index in range(6) for gap in results[f"stream{index}"].gaps]
    return {
        "test": "mixed",
        "short_chat_first_token": _median([short.first_token]),
        "long_prompt_first_token": _median([results["long"].first_token]),
        "longest_stream_pause": round(max(gaps, default=0), 3),
    }


def churn(client: ChatClient, users: int, seconds: float) -> dict[str, Any]:
    measured_from = time.perf_counter() + CHURN_WARMUP_SECONDS
    until = measured_from + seconds

    def person(index: int) -> list[tuple[float, Reply]]:
        picks, asked = random.Random(index), []
        while time.perf_counter() < until:
            question = (
                f"[{index}.{len(asked)}] Write a detailed 600 word essay about "
                f"{picks.choice(SUBJECTS)}. Do not stop early."
            )
            began = time.perf_counter()
            asked.append((began, client.ask(user(question), picks.choice(CHURN_TOKENS))))
        return asked

    people, _ = together([lambda index=index: person(index) for index in range(users)])
    replies = [entry for asked in people for entry in asked]
    answered = [(began, reply) for began, reply in replies if reply.error is None and reply.tokens]
    # A reply counts by the share of its time that fell into the measured seconds.
    tokens = sum(
        reply.tokens
        * max(0.0, min(began + reply.seconds, until) - max(began, measured_from))
        / reply.seconds
        for began, reply in answered
    )
    return {
        "test": "churn",
        "users": users,
        "seconds": seconds,
        "replies": len(replies),
        "failed": len(replies) - len(answered),
        "tokens_per_second": round(tokens / seconds, 1),
    }


def followup(client: ChatClient, facts: int) -> dict[str, Any]:
    history = [
        {"role": "system", "content": f"{time.time()} {_facts(facts)}"},
        *user("Cost of item 5? Number only."),
    ]
    first = client.ask(history, 12)
    history += [{"role": "assistant", "content": first.text}, *user("And item 500? Number only.")]
    second = client.ask(history, 12)
    return {
        "test": "followup",
        "first_turn_first_token": _median([first.first_token]),
        "second_turn_first_token": _median([second.first_token]),
        "answers": [first.text.strip(), second.text.strip()],
    }


def _facts(count: int) -> str:
    return " ".join(f"Item {index} costs {index * 3} coins." for index in range(count))


def _median(values: Any) -> Optional[float]:
    present = [value for value in values if value is not None]
    return round(statistics.median(present), 3) if present else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("endpoint")
    parser.add_argument("model")
    parser.add_argument("test", choices=["burst", "mixed", "followup", "churn"])
    parser.add_argument("--levels", default="1,4,16", help="simultaneous users, comma-separated")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seconds", type=float, default=25.0, help="measured time of churn")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    client = ChatClient(args.endpoint, args.model, args.timeout)
    client.ask(user("hi"), 4)  # Load the model before measuring.
    if args.test == "burst":
        for users in (int(level) for level in args.levels.split(",")):
            print(json.dumps(burst(client, users, args.rounds, args.max_tokens)), flush=True)
    elif args.test == "churn":
        for users in (int(level) for level in args.levels.split(",")):
            print(json.dumps(churn(client, users, args.seconds)), flush=True)
    elif args.test == "mixed":
        print(json.dumps(mixed(client, facts=1_100)))
    else:
        print(json.dumps(followup(client, facts=600)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
