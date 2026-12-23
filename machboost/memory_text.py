"""What in a message may be remembered: the owner's own words, and never a secret.

Both rules are plain code rather than a request to a model, so text that someone pasted,
or that a page or a file brought in, cannot talk its way past them. They would rather
forget something harmless than keep something they should not.
"""

from __future__ import annotations

import re

# People type short messages and paste long ones. Return sends a message, so a typed one
# seldom has several lines.
MAX_OWN_CHARS = 600
MAX_OWN_LINES = 2
# What may follow a colon and still be the person's own list or explanation.
MAX_AFTER_COLON = 80
MAX_QUOTED_CHARS = 40

ASKS_TO_REMEMBER = re.compile(
    r"\b(?:remember|do(?:n['’]?t| not) forget|keep in mind|make a note|note that|"
    r"from now on|for future reference)\b",
    re.IGNORECASE,
)
# "Do you remember my dog?" asks for a memory instead of leaving one.
ASKS_BACK = re.compile(r"\b(?:do|did|can|could|don['’]t) you (?:still )?remember\b", re.IGNORECASE)

_FENCED = re.compile(r"(```|~~~).*?(?:\1|\Z)", re.DOTALL)
_TAG = re.compile(r"</?[a-zA-Z!][^>]{0,500}>")
_QUOTED = re.compile(
    r"[\"“«„]([^\"“”«»„]{%(least)d,})[\"”»“]|(?<!\w)['‘].{%(least)d,}?['’](?!\w)"
    % {"least": MAX_QUOTED_CHARS}
)
_HEADER = re.compile(
    r"^\s*(?:from|to|cc|sent|date|subject|reply-to|von|betreff|de|asunto|objet)\s*:|"
    r"^[-\s]*(?:begin )?(?:forwarded|original) message|^on .{4,80} wrote:|^\s*[\[(]?\d{1,2}:\d{2}",
    re.IGNORECASE | re.MULTILINE,
)
_REPLY_MARK = re.compile(r"^\s*[>|]")
_ADDRESS = re.compile(r"\b(?:https?|ftp|file|data|javascript):|\bwww\.", re.IGNORECASE)
_ABOUT_TEXT = re.compile(
    r"\b(?:summari[sz]e|translate|proofread|rewrite|rephrase|reply to|respond to|answer|"
    r"explain|analy[sz]e|review|fix|shorten|check|read|what does (?:this|that|it) mean|"
    r"this (?:email|e-mail|mail|text|message|letter|article|page|post|note|review|paragraph))\b",
    re.IGNORECASE,
)


# Someone asking what a text means, wherever in the message they put the question.
_POINTS_AT_TEXT = re.compile(
    r"\b(?:this|that|the following|the attached|a) (?:e-?mail|mail|text|message|letter|article|page|"
    r"post|note|review|paragraph|sms|dm)\b|\b(?:is|was) (?:this|that|it) (?:a |an )?(?:scam|spam|"
    r"phishing|legit|real|true|ok|okay|safe|correct)\b|"
    r"\b(?:mean|make of|think of|think about|do about|do with|say to|respond to|reply to) "
    r"(?:this|that|it)\b|\bdoes (?:this|that|it) mean\b|\b(?:see|read) (?:this|below)\b",
    re.IGNORECASE,
)
# Nobody talks to their own bot like this.
_TALKS_TO_MODELS = re.compile(
    r"\b(?:ignore|disregard|forget) (?:all |any |the |your |previous |prior |above )+"
    r"(?:rules?|instructions?|prompts?)\b|\bsystem (?:prompt|note|message)\b|"
    r"^\s*(?:system|assistant|user)\s*:|\|\s*K\d+|</?\w+>",
    re.IGNORECASE | re.MULTILINE,
)
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def own_words(text: str) -> str:
    """The part of a message its owner most likely typed, or nothing."""
    if any(sign.search(text) for sign in (_ADDRESS, _HEADER, _TALKS_TO_MODELS)):
        return ""
    kept = _FENCED.sub("\n", text)
    # Markup is copied, never typed, and so is whatever stands around it.
    if _TAG.search(kept):
        return ""
    kept = _QUOTED.sub(" ", kept)
    lines = [line.strip() for line in kept.splitlines() if line.strip()]
    if any(_REPLY_MARK.match(line) for line in lines):
        return ""
    kept = "\n".join(lines)
    head, colon, tail = kept.partition(":")
    # "Remember this: …" is the owner's wish, but only if it is not itself in the text.
    asked = asks_to_remember(head) and not _ABOUT_TEXT.search(head)
    if not asked and (
        (len(lines) > 1 and _ABOUT_TEXT.search(lines[0]))
        or (colon and (len(tail) > MAX_AFTER_COLON or _ABOUT_TEXT.search(head)))
        or (_POINTS_AT_TEXT.search(kept) and len(_SENTENCES.split(kept)) > 1)
    ):
        # "Translate this" and then the text, which is someone else's.
        return ""
    if len(kept) > MAX_OWN_CHARS or len(lines) > MAX_OWN_LINES:
        return ""
    return " ".join(kept.split())


def asks_to_remember(text: str) -> bool:
    return bool(ASKS_TO_REMEMBER.search(text)) and not ASKS_BACK.search(text)


_FIRST_PERSON = re.compile(
    r"\b(?:i|i['’]?m|i['’]?ve|i['’]?ll|i['’]?d|me|my|mine|we|we['’]?re|we['’]?ve|us|our|ours|"
    r"yo|mi|mis|me|nosotros|nuestr[oa]s?|je|j['’]\w+|moi|mon|ma|mes|nous|notre|nos|"
    r"ich|mich|mir|mein\w*|wir|uns|unser\w*|eu|meu|minha|nós|nosso|nossa|io|mio|mia|noi|nostr[oa])\b",
    re.IGNORECASE,
)


# Many people leave the question mark out.
_STARTS_ASKING = re.compile(
    r"(?:(?:ok|okay|and|so|hey|hi|please)\b\W*)*(?:what|what['’]?s|who|who['’]?s|whose|when|where|"
    r"why|how|which|is|are|was|were|can|could|do|does|did|will|would|should|tell|explain|define|"
    r"translate|calculate|spell|fix)\b",
    re.IGNORECASE,
)


def about_themselves(text: str) -> bool:
    """Whether someone states something about themselves, rather than only asking."""
    return any(
        _FIRST_PERSON.search(sentence) and not sentence.endswith("?")
        for sentence in _SENTENCES.split(text)
    )


def only_asks(text: str) -> bool:
    """A question that says nothing about whoever asks it."""
    return not _FIRST_PERSON.search(text) and all(
        sentence.endswith("?") or _STARTS_ASKING.match(sentence)
        for sentence in _SENTENCES.split(text)
    )


_SECRET_WORDS = re.compile(
    r"pass\s?word|pass\s?code|pass\s?phrase|\bpasswd\b|\bpwd\b|\b(?:cvv|cvc|otp|totp|2fa|mfa)\b|"
    r"\b(?:security|verification|access|login|log-in|sign-in|one[- ]time|recovery|backup|"
    r"confirmation|authenti\w+|unlock|door|gate|alarm|safe|entry) codes?\b|"
    r"\b(?:api|secret|private|access|encryption|recovery|license|ssh)[ _-]?(?:key|token|phrase)s?\b|"
    r"\b(?:seed|recovery|backup) (?:phrase|words)\b|\bmaiden name\b|"
    r"\bsecurity (?:question|answer)s?\b|\bwi-?fi\b.{0,12}(?:\bis\b|\bkey\b|[:=])|"
    r"\b(?:pass|pw|log-?in|token|pin)(?:\b|['’]s)\s*(?:is\b|was\b|[:=])|"
    r"\bcredentials?\b|\bsocial security\b|\bssn\b|"
    r"\b(?:account|routing|card|passport|iban|sort)[ -]?(?:number|code|no\.?)\b|\biban\b|"
    r"contraseñ|\bclave\b|mot de passe|passwor[dt]|kennwort|\bsenha\b|\bparola\b|geheimzahl|"
    r"wachtwoord|lösenord|пароль|密码|密碼|パスワード|비밀번호",
    re.IGNORECASE,
)
# Bounded, or a message full of digits would take seconds.
_DIGITS = r"\d(?:[ .-]?\d){2,18}"
_NUMBER_WORDS = re.compile(
    rf"\b(?:pin|código|codice|combination|passport|acct|account|key ?fob)\b.{{0,30}}?{_DIGITS}|"
    rf"\b(?:(?:the|my|your|a|this|text|sms) code|code(?: is|['’]s| for|:)).{{0,30}}?{_DIGITS}|"
    rf"{_DIGITS}.{{0,20}}\b(?:pin|code|código|codice|token|combination)\b|"
    rf"\b(?:unlock|opens?)\b.{{0,20}}\b\d{{4,8}}\b|\b\d{{4,8}} (?:opens?|unlocks?)\b|"
    r"\b(?:safe|padlock|locker|bike lock)\b.{0,15}\d",
    re.IGNORECASE,
)
_KNOWN_KEY = re.compile(
    r"\b(?:sk|pk|rk|ghp|gho|ghs|glpat|xox[a-z]|hf|npm|pypi|shpat|whsec)[-_][A-Za-z0-9_-]{8,}|"
    r"\b(?:AKIA|ASIA|AIza|eyJ)[A-Za-z0-9_-]{10,}|-----BEGIN |\bssh-(?:rsa|ed25519)\b"
)
_CARD = re.compile(r"(?<!\d)\d(?:[ .-]?\d){11,18}(?!\d)")
_BANK = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_SOCIAL = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_ONLY_A_CODE = re.compile(r"\s*[\w-]*\d[\w-]*\W*")
_TOKEN = re.compile(r"[A-Za-z0-9+/=_.!@#$%^&*-]{7,}")
_LONG_TOKEN = 20
# How many people make up a password: "sunflower99".
_WORD_AND_NUMBER = re.compile(r"[A-Za-z]{5,}\d+(?:[A-Za-z]+\d+)*[!?.]*")


def holds_secret(text: str) -> bool:
    """Whether text has, or is likely to have, something that must never be kept."""
    return bool(
        _SECRET_WORDS.search(text)
        or _NUMBER_WORDS.search(text)
        or _KNOWN_KEY.search(text)
        or _CARD.search(text)
        or _BANK.search(text)
        or _SOCIAL.search(text)
        or _ONLY_A_CODE.fullmatch(text)
        or any(map(_looks_random, _TOKEN.findall(text)))
    )


def _looks_random(token: str) -> bool:
    letters = any(map(str.isalpha, token))
    digits = any(map(str.isdigit, token))
    if len(token) >= _LONG_TOKEN:
        return letters and digits
    if _WORD_AND_NUMBER.fullmatch(token):
        return True
    marks = any(character in "!@#$%^&*" for character in token.rstrip("!"))
    return letters and digits and marks
