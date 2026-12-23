"""Notice a reply that announces work instead of doing it.

Smaller models often end with "I will now fix the tests" and no tool call. That ends the
turn, and nothing gets fixed.
"""

from __future__ import annotations

import re

MAX_NUDGES = 2
NUDGE = (
    "You said what you would do but called no tool, so nothing has happened. Do it now by "
    "calling a tool. Only if the whole request is already complete, say so in one sentence."
)
CODE_BLOCK = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
ANNOUNCEMENT = re.compile(
    r"\b(?:I(?:['’]ll| will| am going to|['’]m going to)|let me(?! know)|let['’]s|(?:next|now),? I)\b",
    re.IGNORECASE,
)
CLOSING_CHARS = 300


def announces_work(reply: str, *, acted: bool) -> bool:
    """Whether a reply without a tool call leaves its own promise open.

    Once something was changed or run, earlier sentences usually describe what was done,
    so only the end of the reply counts.
    """
    prose = CODE_BLOCK.sub("", reply).strip()
    return ANNOUNCEMENT.search(prose[-CLOSING_CHARS:] if acted else prose) is not None
