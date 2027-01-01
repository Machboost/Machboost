"""Let a bot think with an online model that its owner has set up.

Everything the bot reads goes to that provider, so only a model its owner picked is ever
used, and never as a stand-in for a local one.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from .bots import BotCancelled, BotConfig, BotModel, BotReply
from .providers import ProviderCancelled, ProviderStore

# How a bot names such a model: online:<provider ID>:<model>. No repository or alias of a
# local model starts like this.
ONLINE_PREFIX = "online:"


def online_model(name: str) -> Optional[tuple[str, str]]:
    """The provider and the model in a bot's model name, or None for a local model."""
    if not name.startswith(ONLINE_PREFIX):
        return None
    provider, _, model = name.removeprefix(ONLINE_PREFIX).partition(":")
    if not provider or not model:
        raise ValueError(f"an online model is written as {ONLINE_PREFIX}PROVIDER:MODEL")
    return provider, model


class OnlineBotModel:
    def __init__(self, providers: Optional[ProviderStore]) -> None:
        self.providers = providers

    def complete(
        self,
        bot: BotConfig,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        *,
        max_tokens: int,
        cancel_event: threading.Event,
        on_text: Callable[[str], None],
    ) -> BotReply:
        chosen = online_model(bot.model)
        if self.providers is None or chosen is None:
            raise RuntimeError("online models are not set up on this server")
        provider, model = chosen
        request: dict[str, Any] = {
            "model": model,
            "messages": [_message(item) for item in messages],
            "max_tokens": max_tokens,
        }
        if tools:
            request.update(tools=[dict(tool) for tool in tools], tool_choice="auto")
        if bot.thinking != "off":
            request["reasoning_effort"] = bot.thinking

        def show(packet: Mapping[str, Any]) -> None:
            for choice in packet.get("choices") or ():
                if text := (choice.get("delta") or {}).get("content"):
                    on_text(text)

        try:
            result = self.providers.stream_chat(
                request, provider_id=provider, on_chunk=show, cancel_event=cancel_event
            )
        except ProviderCancelled as exc:
            raise BotCancelled("generation was stopped") from exc
        choice = result.response["choices"][0]
        answer = choice["message"]
        return BotReply(
            content=str(answer.get("content") or ""),
            tool_calls=tuple(answer.get("tool_calls") or ()),
            tokens=result.completion_tokens,
            truncated=choice.get("finish_reason") == "length",
        )


class BotModels:
    """Sends each bot to the kind of model it was given."""

    def __init__(self, local: BotModel, online: BotModel) -> None:
        self.local = local
        self.online = online

    def complete(self, bot: BotConfig, *arguments: Any, **options: Any) -> BotReply:
        model = self.local if online_model(bot.model) is None else self.online
        return model.complete(bot, *arguments, **options)


def _message(message: Mapping[str, Any]) -> dict[str, Any]:
    """In the form that Chat Completions expects, with arguments as text."""
    result = {
        key: message[key] for key in ("role", "content", "tool_call_id") if message.get(key) is not None
    }
    calls = []
    for call in message.get("tool_calls") or ():
        function = dict(call.get("function") or {})
        if not isinstance(function.get("arguments"), str):
            function["arguments"] = json.dumps(function.get("arguments") or {})
        calls.append({"id": call.get("id"), "type": "function", "function": function})
    if calls:
        result["tool_calls"] = calls
    return result
