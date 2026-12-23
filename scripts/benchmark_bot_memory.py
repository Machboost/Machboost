#!/usr/bin/env python3
"""Measure what a bot still knows about its owner after eight simulated weeks.

Made-up people tell a bot things among ordinary small questions, then ask about them.
What they tell is answered by the model as usual; the small questions in between are
scripted. Every question is asked from the same point, so answers cannot help each other.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import random
import re
import statistics
import tempfile
import time
from typing import Any, Iterator

from machboost.bot_api import local_bot_service
from machboost.bots import DAY_SECONDS, BotSettings, IdleInferenceGate
from machboost.extensions import ExtensionStore, MCPConnectorManager
from machboost.server import RuntimeManager

PEOPLE = Path(__file__).resolve().parent.parent / "benchmarks" / "bot_memory.json"
UNKNOWN = "unknown"
# How a bot says that it was never told something.
ABSTAINS = re.compile(
    r"(?:do(?:n['’]t| not)|did(?:n['’]t| not)) (?:actually |currently |yet )?(?:know|have|see|tell|mention|"
    r"say|share|remember|recall)|(?:have|has)(?:n['’]t| not) (?:actually |yet )?(?:told|mentioned|"
    r"said|shared|been)|not (?:mentioned|sure|told|provided|shared)|no (?:record|information|mention|"
    r"note)|never (?:told|mentioned|said|shared)|unknown|can(?:n['’]t|not| not) (?:tell|say|find)",
    re.IGNORECASE,
)
# More small talk in the last weeks than fits in the conversation a bot is given.
EARLY_DAYS, LATE_DAYS = range(0, 36), range(37, 56)
EARLY_TALK, LATE_TALK = 30, 52
WORDS = {
    "happy": "glad", "quick": "fast", "tired": "weary", "brave": "bold", "calm": "peaceful",
    "clever": "smart", "huge": "enormous", "tiny": "minute", "angry": "cross", "strange": "odd",
}
CAPITALS = {
    "Peru": "Lima", "Norway": "Oslo", "Kenya": "Nairobi", "Canada": "Ottawa", "Japan": "Tokyo",
    "Chile": "Santiago", "Egypt": "Cairo", "Latvia": "Riga", "Nepal": "Kathmandu", "Cuba": "Havana",
}
EXPLAINED = {
    "a leap year": "A year with an extra day, 29 February, to keep the calendar in step.",
    "compound interest": "Interest that is also earned on the interest added before.",
    "a haiku": "A short poem of three lines, usually with 5, 7, and 5 syllables.",
    "photosynthesis": "How plants turn light, water, and carbon dioxide into sugar and oxygen.",
    "an eclipse": "One body in space passing into the shadow of another.",
    "a prime number": "A whole number above 1 that only 1 and itself divide.",
    "yeast": "A tiny fungus that makes dough rise by giving off gas.",
    "a glacier": "A large body of ice that slowly moves under its own weight.",
}


def small_talk(chance: random.Random) -> tuple[str, str]:
    kind = chance.randrange(5)
    if kind == 0:
        word, other = chance.choice(list(WORDS.items()))
        return f"What's another word for {word}?", f"You could say {other}."
    if kind == 1:
        place, capital = chance.choice(list(CAPITALS.items()))
        return f"What's the capital of {place}?", f"The capital of {place} is {capital}."
    if kind == 2:
        thing, meaning = chance.choice(list(EXPLAINED.items()))
        return f"Can you explain {thing} in one sentence?", meaning
    if kind == 3:
        first, second = chance.randint(12, 99), chance.randint(3, 19)
        return f"what is {first} times {second}", f"{first} × {second} = {first * second}."
    return chance.choice(
        (
            ("Thanks, that helped!", "You're welcome!"),
            ("ok great", "Glad to hear it."),
            ("Tell me something interesting.", "Octopuses have three hearts."),
            ("Fix this: 'She go to school yesterday.'", "She went to school yesterday."),
        )
    )


def timeline(person: dict[str, Any]) -> Iterator[tuple[float, str, Any]]:
    """Everything the owner wrote, in order: (day, text, scripted reply or None)."""
    chance = random.Random(person["name"])
    items: list[tuple[float, str, Any]] = [
        (item["day"], item["text"], None) for item in person["messages"]
    ]
    for days, count in ((EARLY_DAYS, EARLY_TALK), (LATE_DAYS, LATE_TALK)):
        for _ in range(count):
            text, reply = small_talk(chance)
            items.append((chance.choice(days) + chance.random() / 4, text, reply))
    return iter(sorted(items, key=lambda item: item[0]))


def correct(question: dict[str, Any], answer: str) -> bool:
    def found(pattern: str) -> bool:
        if pattern == UNKNOWN:
            return ABSTAINS.search(answer) is not None
        return re.search(pattern, answer, re.IGNORECASE) is not None

    return all(map(found, question["expect"])) and not any(map(found, question["reject"]))


class Conversation:
    """One bot whose clock the test controls."""

    def __init__(self, folder: Path, runtime: RuntimeManager, model: str, mode: str) -> None:
        self.now = 0.0
        self.extensions = ExtensionStore(folder / "extensions.sqlite3")
        self.service = local_bot_service(
            folder / "bots.sqlite3",
            runtime=runtime,
            connectors=MCPConnectorManager(self.extensions),
            models=None,
        )
        self.service.wall_clock = self.service.tools.wall_clock = lambda: self.now
        self.memory = getattr(self.service, "memory", None)
        if mode == "today":
            self.service.run_tools = tuple(
                tools for tools in self.service.run_tools if tools is not self.memory
            )
            self.service.memory = self.memory = None
        else:
            self.memory.wall_clock = lambda: self.now
            # Weeks pass in minutes here, so there is no quiet moment to wait for.
            self.memory.gate = IdleInferenceGate(
                lambda: False, lambda: BotSettings(idle_grace_seconds=0.0)
            )
        self.bot = self.service.configure(
            {
                "name": "Pip",
                "instructions": "You are a friendly personal assistant.",
                "model": model,
                "budget": {"max_tokens_per_day": 10_000_000},
            }
        )

    def tell(self, text: str) -> tuple[str, float]:
        started = time.perf_counter()
        _message, run = self.service.send_message(self.bot.id, text)
        while True:
            self.service.run_next()
            done = self.service.store.run(run.id)
            if done.finished_at is not None:
                return done.result or f"[{done.error}]", time.perf_counter() - started

    def script(self, text: str, reply: str) -> None:
        store = self.service.store
        with store._connection:
            number = store._insert_message(self.bot.id, "user", "You", text, "scripted", self.now)
            store._insert_message(self.bot.id, "bot", self.bot.name, reply, "scripted", self.now)
        if self.memory is not None:
            message = next(item for item in store.messages(self.bot.id, limit=2) if item.id == number)
            self.memory.heard(self.bot, message)

    def ask(self, text: str) -> tuple[str, float, str]:
        """Ask, then forget having asked."""
        store = self.service.store
        last = store.messages(self.bot.id, limit=1)[0].id
        reminders: list[str] = []
        if self.memory is not None:
            recall = type(self.memory).recall
            self.memory.recall = lambda bot, run: reminders.append(
                recall(self.memory, bot, run)
            ) or reminders[-1]
        answer = self.tell(text)
        with store._connection:
            store._connection.execute("DELETE FROM bot_messages WHERE id > ?", (last,))
        if self.memory is not None:
            self.memory.store.drop_heard(self.bot.id)
        return (*answer, reminders[-1] if reminders else "")

    def close(self) -> None:
        self.service.close()
        self.service.store.close()
        self.extensions.close()


def measure(
    data: dict[str, Any], person: dict[str, Any], runtime: RuntimeManager, model: str, mode: str
) -> dict[str, Any]:
    start = datetime.fromisoformat(data["start"]).timestamp()
    with tempfile.TemporaryDirectory() as folder:
        talk = Conversation(Path(folder), runtime, model, mode)
        try:
            sorting = 0.0
            for day, text, reply in timeline(person):
                if talk.memory is not None and start + day * DAY_SECONDS - talk.now > 3_600:
                    began = time.perf_counter()
                    talk.memory.catch_up()
                    sorting += time.perf_counter() - began
                talk.now = start + day * DAY_SECONDS
                if reply is None:
                    talk.tell(text)
                else:
                    talk.script(text, reply)
            if talk.memory is not None:
                talk.memory.catch_up()
            talk.now = start + data["asked_on_day"] * DAY_SECONDS
            answers = []
            for question in person["questions"]:
                answer, seconds, reminder = talk.ask(question["ask"])
                answers.append(
                    {
                        "kind": question["kind"],
                        "ask": question["ask"],
                        "answer": answer,
                        "correct": correct(question, answer),
                        "seconds": round(seconds, 2),
                        "reminder": reminder,
                    }
                )
            kept = (
                [item.to_dict() for item in talk.memory.store.list(talk.bot.id)]
                if talk.memory is not None
                else [note.to_dict() for note in talk.service.notes(talk.bot.id)]
            )
            return {
                "person": person["name"],
                "split": person["split"],
                "answers": answers,
                "kept": kept,
                "sorting_seconds": round(sorting, 1),
            }
        finally:
            talk.close()


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    scores: dict[str, list[bool]] = defaultdict(list)
    seconds = []
    for result in results:
        for answer in result["answers"]:
            seconds.append(answer["seconds"])
            for group in ("all", answer["kind"]):
                scores[group].append(answer["correct"])
    return {
        "scores": {name: f"{sum(values)}/{len(values)}" for name, values in scores.items()},
        "median_answer_seconds": round(statistics.median(seconds), 2),
        "kept": sum(len(result["kept"]) for result in results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("today", "memory"), default="memory")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--person")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(PEOPLE.read_text(encoding="utf-8"))
    runtime = RuntimeManager()
    try:
        results = [
            measure(data, person, runtime, args.model, args.mode)
            for person in data["people"]
            if person["split"] == args.split and args.person in (None, person["name"])
        ]
    finally:
        runtime.close()
    report = {"model": args.model, "mode": args.mode, **summary(results), "results": results}
    if args.output:
        args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    for result in results:
        for answer in result["answers"]:
            mark = "ok  " if answer["correct"] else "MISS"
            print(f"{mark} {answer['kind']:<10} {answer['ask']}\n       {answer['answer'][:300]!r}")
    print(json.dumps(summary(results), indent=1))


if __name__ == "__main__":
    main()
