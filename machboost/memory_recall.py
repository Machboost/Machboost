"""Choose what a bot is reminded of: by words, by meaning, and by time.

A few hundred short lines are ranked in memory on every request, so nothing has to be kept
in step with an index, and what was deleted is gone at once.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo
import math
from operator import mul
import re
from typing import Optional, Protocol, Sequence
import unicodedata

DAY_SECONDS = 86_400.0
_WORD = re.compile(r"\w+")
_ENDINGS = ("ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "s", "e", "y")
_SHORTEST_STEM = 3
_STOP_WORDS = frozenset(
    "a about all also am an and any are as at be been but by can could did do does for from get "
    "go got had has have he her hers him his how i if in into is it its just let like me mine my "
    "no not of off ok on one or our out please she should so some tell than that the their them "
    "then there these they thing this those to told too up us use very want was we were what "
    "when where which who whom whose why will with would you your yours".split()
)
_MONTHS = {
    name: number
    for number, names in enumerate(
        ("jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july",
         "aug august", "sep sept september", "oct october", "nov november", "dec december"),
        start=1,
    )
    for name in names.split()
}
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ISO_DAY = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MONTH})\b\.?(?:,? (\d{{4}}))?", re.IGNORECASE
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH})\.? (\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (\d{{4}}))?", re.IGNORECASE
)
_IN_MONTH = re.compile(rf"\b(?:in|during|last|this) ({_MONTH})\b(?: (\d{{4}}))?", re.IGNORECASE)
_AGO = re.compile(r"\b(\d+|" + "|".join(_NUMBERS) + r") (day|week|month)s? ago\b", re.IGNORECASE)
_LAST = re.compile(r"\b(last|this|past) (week|month)\b", re.IGNORECASE)
_WEEKDAY = re.compile(r"\b(?:on|last) (" + "|".join(_WEEKDAYS) + r")\b", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    """Something that could be recalled."""

    key: str
    text: str
    said_at: float
    # Search words that are never shown.
    words: str = ""
    # When something newer took its place.
    until: Optional[float] = None
    # Worth knowing whatever the question is, such as what someone cannot eat.
    standing: bool = False
    # From the conversation itself, so only of use when it matches.
    loose: bool = False
    vector: Optional[Sequence[float]] = None


class Ranker(Protocol):
    def rank(
        self,
        query: str,
        lines: Sequence[Line],
        *,
        now: float,
        zone: Optional[tzinfo] = None,
        vector: Optional[Sequence[float]] = None,
    ) -> list[Line]:
        """The lines worth recalling, best first."""


@dataclass(frozen=True)
class MixedRanker:
    """Add up how well a line matches in each way."""

    by_words: float = 1.0
    by_meaning: float = 1.0
    by_time: float = 1.5
    standing: float = 0.5
    recent: float = 0.2
    replaced: float = -0.3
    recent_days: float = 30.0

    def rank(
        self,
        query: str,
        lines: Sequence[Line],
        *,
        now: float,
        zone: Optional[tzinfo] = None,
        vector: Optional[Sequence[float]] = None,
    ) -> list[Line]:
        words = _scaled(_word_scores(query, lines))
        meanings = _scaled(_closeness(vector, lines))
        period = period_meant(query, now, zone)
        scored = []
        for index, line in enumerate(lines):
            in_time = period is not None and period[0] <= line.said_at < period[1]
            if line.loose and not in_time and not words[index]:
                continue
            age = max(0.0, now - line.said_at) / DAY_SECONDS
            score = (
                self.by_words * words[index]
                + self.by_meaning * meanings[index]
                + self.by_time * in_time
                + self.standing * line.standing
                + self.recent * math.exp(-age / self.recent_days)
                + self.replaced * (line.until is not None)
            )
            scored.append((score, line.said_at, index))
        return [lines[index] for *_, index in sorted(scored, reverse=True)]


def stems(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(character for character in plain if not unicodedata.combining(character))
    return [
        _stem(word) for word in _WORD.findall(plain)
        # A lone letter is the end of "brother's"; a lone digit can be a real answer.
        if word not in _STOP_WORDS and (len(word) > 1 or not word.isascii() or word.isdigit())
    ]


def _stem(word: str) -> str:
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= _SHORTEST_STEM:
            return word[: -len(ending)]
    return word


def _word_scores(query: str, lines: Sequence[Line]) -> list[float]:
    """BM25 with its usual constants."""
    documents = [Counter(stems(f"{line.text} {line.words}")) for line in lines]
    lengths = [sum(document.values()) for document in documents]
    average = (sum(lengths) / len(lengths) if lengths else 0) or 1.0
    scores = [0.0] * len(lines)
    for stem in set(stems(query)):
        found = sum(stem in document for document in documents)
        if not found:
            continue
        rarity = math.log(1 + (len(lines) - found + 0.5) / (found + 0.5))
        for index, document in enumerate(documents):
            if count := document[stem]:
                damped = count + 1.2 * (0.25 + 0.75 * lengths[index] / average)
                scores[index] += rarity * count * 2.2 / damped
    return scores


def _closeness(vector: Optional[Sequence[float]], lines: Sequence[Line]) -> list[float]:
    """How far each line is above the average closeness, which differs between models."""
    if vector is None:
        return [0.0] * len(lines)
    raw = [
        sum(map(mul, vector, line.vector))
        if line.vector is not None and len(line.vector) == len(vector)
        else None
        for line in lines
    ]
    known = [value for value in raw if value is not None]
    if not known:
        return [0.0] * len(lines)
    average = sum(known) / len(known)
    return [0.0 if value is None else max(0.0, value - average) for value in raw]


def _scaled(scores: list[float]) -> list[float]:
    best = max(scores, default=0.0)
    return [score / best for score in scores] if best > 0 else scores


def period_meant(
    text: str, now: float, zone: Optional[tzinfo] = None
) -> Optional[tuple[float, float]]:
    """The days a question is about, such as "on 3 November" or "last week"."""
    today = datetime.fromtimestamp(now, zone).astimezone(zone).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    def days(first: datetime, count: int = 1) -> tuple[float, float]:
        return first.timestamp(), (first + timedelta(days=count)).timestamp()

    def on(year: Optional[str], month: int, day: int) -> Optional[tuple[float, float]]:
        try:
            date = today.replace(year=int(year or today.year), month=month, day=day)
            if not year and date > today:
                date = date.replace(year=date.year - 1)
        except ValueError:
            return None
        return days(date)

    if match := _ISO_DAY.search(text):
        return on(match[1], int(match[2]), int(match[3]))
    if match := _DAY_MONTH.search(text):
        return on(match[3], _MONTHS[match[2].lower()], int(match[1]))
    if match := _MONTH_DAY.search(text):
        return on(match[3], _MONTHS[match[1].lower()], int(match[2]))
    if match := _IN_MONTH.search(text):
        first = on(match[2], _MONTHS[match[1].lower()], 1)
        return None if first is None else (first[0], first[0] + 31 * DAY_SECONDS)
    if match := _AGO.search(text):
        count = _NUMBERS.get(match[1].lower()) or int(match[1])
        length, slack = {"day": (1, 0), "week": (7, 3), "month": (30, 10)}[match[2].lower()]
        if count * length > 3_650:
            return None
        return days(today - timedelta(days=count * length + slack), 2 * slack + 1)
    if match := _LAST.search(text):
        length = {"week": 7, "month": 31}[match[2].lower()]
        return days(today - timedelta(days=2 * length if match[1].lower() == "last" else length),
                    2 * length + 1)
    if re.search(r"\byesterday\b", text, re.IGNORECASE):
        return days(today - timedelta(days=1))
    if match := _WEEKDAY.search(text):
        back = (today.weekday() - _WEEKDAYS.index(match[1].lower())) % 7 or 7
        return days(today - timedelta(days=back))
    return None
