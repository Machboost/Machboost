from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence
from urllib.parse import urlparse

from .storage import private_file


ROUTE_MODES = {"local_only", "local_first", "external_first", "external_only"}
PROVIDER_KEY_VARIABLES_ENV = "MACHBOOST_PROVIDER_KEY_VARIABLES"
# Keeps a provider entry from sending an unrelated secret to its base URL.
PROVIDER_KEY_VARIABLE = re.compile(r"[A-Z0-9_]+_(API|PROVIDER)_KEY")
TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, status: int = 502, transient: bool = False):
        super().__init__(message)
        self.status = int(status)
        self.transient = bool(transient)


class ProviderBudgetError(ProviderError):
    def __init__(self, message: str):
        super().__init__(message, status=429, transient=False)


class ProviderCancelled(ProviderError):
    def __init__(self):
        super().__init__("provider request cancelled", status=499)


@dataclass(frozen=True)
class ProviderConfig:
    id: str
    name: str
    base_url: str
    models: tuple[str, ...]
    enabled: bool = True
    api_key_env: Optional[str] = None
    monthly_budget_usd: Optional[float] = None
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    timeout_seconds: float = 120.0
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self, *, has_secret: bool = False, spent_usd: float = 0.0) -> dict[str, Any]:
        result = asdict(self)
        result["models"] = list(self.models)
        result["has_secret"] = has_secret
        result["spent_this_month_usd"] = round(float(spent_usd), 8)
        result["remaining_budget_usd"] = (
            None
            if self.monthly_budget_usd is None
            else round(max(0.0, self.monthly_budget_usd - spent_usd), 8)
        )
        return result


@dataclass(frozen=True)
class ProviderResult:
    provider_id: str
    model: str
    response: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_seconds: float
    streamed: bool = False
    time_to_first_token_seconds: Optional[float] = None
    cost_estimate_known: bool = False

    @property
    def stats(self) -> dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "generated_tokens": self.completion_tokens}

    @property
    def text(self) -> str:
        return str(self.response["choices"][0]["message"].get("content") or "")

    @property
    def time_to_first_token_s(self) -> Optional[float]:
        return self.time_to_first_token_seconds


Transport = Callable[
    [ProviderConfig, str, dict[str, Any], dict[str, str]],
    dict[str, Any],
]


class ProviderStore:
    """Persistent provider metadata with process-only API secrets and usage budgets."""

    def __init__(
        self,
        path: str | Path,
        *,
        transport: Optional[Transport] = None,
        stream_transport: Optional[Callable[..., Iterable[dict[str, Any]]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = private_file(Path(path).expanduser())
        self.clock = clock
        self.transport = transport or _default_transport
        self.stream_transport = stream_transport or (
            _default_stream_transport if transport is None else None
        )
        self._secrets: dict[str, str] = {}
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(self.path), check_same_thread=False, timeout=30.0
        )
        self._connection.row_factory = sqlite3.Row
        with self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        with self._lock:
            self._secrets.clear()
            self._connection.close()

    def configure(
        self,
        *,
        name: str,
        base_url: str,
        models: Sequence[str],
        provider_id: Optional[str] = None,
        enabled: bool = True,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        monthly_budget_usd: Optional[float] = None,
        input_cost_per_million: float = 0.0,
        output_cost_per_million: float = 0.0,
        timeout_seconds: float = 120.0,
    ) -> ProviderConfig:
        name = str(name).strip()
        base_url = str(base_url).strip().rstrip("/")
        normalized_models = tuple(
            dict.fromkeys(str(model).strip() for model in models if str(model).strip())
        )
        if not name or not base_url or not normalized_models:
            raise ValueError("provider name, base_url, and at least one model are required")
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("provider base_url must be an absolute HTTP(S) URL")
        if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("remote provider URLs must use HTTPS")
        budget = None if monthly_budget_usd is None else float(monthly_budget_usd)
        if budget is not None and budget < 0:
            raise ValueError("monthly_budget_usd cannot be negative")
        input_cost = float(input_cost_per_million)
        output_cost = float(output_cost_per_million)
        timeout = float(timeout_seconds)
        api_key_env = str(api_key_env or "").strip() or None
        if api_key_env and not _is_provider_key_variable(api_key_env):
            raise ValueError(
                f"{api_key_env} is not a provider key variable; use a name ending in _API_KEY "
                f"or list it in {PROVIDER_KEY_VARIABLES_ENV}"
            )
        if input_cost < 0 or output_cost < 0 or timeout <= 0:
            raise ValueError("provider costs cannot be negative and timeout must be positive")
        provider_id = str(provider_id or "provider_" + uuid.uuid4().hex).strip()
        now = self.clock()
        with self._lock, self._connection:
            existing = self._connection.execute(
                "SELECT created_at, base_url FROM provider_configs WHERE id = ?", (provider_id,)
            ).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            self._connection.execute(
                """
                INSERT INTO provider_configs (
                    id, name, base_url, models_json, enabled, api_key_env,
                    monthly_budget_usd, input_cost_per_million,
                    output_cost_per_million, timeout_seconds, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, base_url = excluded.base_url,
                    models_json = excluded.models_json, enabled = excluded.enabled,
                    api_key_env = excluded.api_key_env,
                    monthly_budget_usd = excluded.monthly_budget_usd,
                    input_cost_per_million = excluded.input_cost_per_million,
                    output_cost_per_million = excluded.output_cost_per_million,
                    timeout_seconds = excluded.timeout_seconds,
                    updated_at = excluded.updated_at
                """,
                (
                    provider_id,
                    name,
                    base_url,
                    json.dumps(normalized_models),
                    1 if enabled else 0,
                    api_key_env,
                    budget,
                    input_cost,
                    output_cost,
                    timeout,
                    created_at,
                    now,
                ),
            )
            if existing and _url_origin(existing["base_url"]) != _url_origin(base_url):
                # A key belongs to the service it was entered for.
                self._secrets.pop(provider_id, None)
            if api_key is not None:
                secret = str(api_key).strip()
                if secret:
                    self._secrets[provider_id] = secret
                else:
                    self._secrets.pop(provider_id, None)
        return self.get(provider_id)

    def get(self, provider_id: str) -> ProviderConfig:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM provider_configs WHERE id = ?", (provider_id,)
            ).fetchone()
        if row is None:
            raise KeyError(provider_id)
        return _config_from_row(row)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM provider_configs ORDER BY name, id"
            ).fetchall()
        result = [
            config.to_dict(
                has_secret=bool(self._secret_for(config)),
                spent_usd=self.monthly_spend(config.id),
            )
            for config in (_config_from_row(row) for row in rows)
        ]
        for item in result:
            config = self.get(item["id"])
            with self._lock:
                usage = self._connection.execute(
                    "SELECT model, requests, prompt_tokens, completion_tokens, unpriced_requests, missing_usage_requests "
                    "FROM provider_usage WHERE provider_id = ? AND month = ?",
                    (config.id, _month_key(self.clock())),
                ).fetchall()
                priced = self._connection.execute(
                    "SELECT model FROM provider_prices WHERE provider_id = ?", (config.id,)
                ).fetchall()
            by_model = {row["model"]: dict(row) for row in usage}
            models = dict.fromkeys([*config.models, *by_model, *(row["model"] for row in priced)])
            details = []
            for model in models:
                if model == "*":
                    continue
                input_rate, output_rate, known = self.pricing(config, model)
                row = by_model.get(model, {})
                prompt = int(row.get("prompt_tokens", 0))
                completion = int(row.get("completion_tokens", 0))
                details.append({
                    "model": model, "pricing_configured": known,
                    "input_cost_per_million": input_rate if known else None,
                    "output_cost_per_million": output_rate if known else None,
                    "requests": int(row.get("requests", 0)), "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "missing_usage_requests": int(row.get("missing_usage_requests", 0)),
                    "estimated_cost_at_current_rates_usd": (
                        (prompt * input_rate + completion * output_rate) / 1_000_000
                        if known and not row.get("missing_usage_requests", 0) else None
                    ),
                })
            item["model_usage"] = details
            item["requests_this_month"] = sum(row["requests"] for row in details)
            item["prompt_tokens_this_month"] = sum(row["prompt_tokens"] for row in details)
            item["completion_tokens_this_month"] = sum(row["completion_tokens"] for row in details)
            item["unpriced_requests"] = sum(row["unpriced_requests"] for row in usage)
            item["missing_usage_requests"] = sum(row["missing_usage_requests"] for row in usage)
            used_models = [row for row in details if row["requests"] > 0]
            item["estimated_cost_at_current_rates_usd"] = (
                sum(row["estimated_cost_at_current_rates_usd"] or 0 for row in used_models)
                if used_models and all(row["estimated_cost_at_current_rates_usd"] is not None for row in used_models) else None
            )
        return result

    def pricing(self, config: ProviderConfig, model: str) -> tuple[float, float, bool]:
        with self._lock:
            row = self._connection.execute(
                "SELECT input_rate, output_rate FROM provider_prices WHERE provider_id = ? AND model = ?",
                (config.id, model),
            ).fetchone()
        if row is not None:
            return float(row[0]), float(row[1]), True
        return config.input_cost_per_million, config.output_cost_per_million, bool(
            config.input_cost_per_million or config.output_cost_per_million
        )

    def set_pricing(self, provider_id: str, model: str, input_rate: float, output_rate: float) -> None:
        self.get(provider_id)
        if not model.strip() or model == "*":
            raise ValueError("an explicit model is required for pricing")
        if any(not math.isfinite(rate) or rate < 0 for rate in (input_rate, output_rate)):
            raise ValueError("token prices must be finite nonnegative USD amounts")
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO provider_prices(provider_id, model, input_rate, output_rate) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(provider_id, model) DO UPDATE SET input_rate=excluded.input_rate, output_rate=excluded.output_rate",
                (provider_id, model, input_rate, output_rate),
            )

    def delete(self, provider_id: str) -> bool:
        with self._lock, self._connection:
            removed = self._connection.execute(
                "DELETE FROM provider_configs WHERE id = ?", (provider_id,)
            ).rowcount
            self._secrets.pop(provider_id, None)
        return bool(removed)

    def set_secret(self, provider_id: str, api_key: Optional[str]) -> None:
        self.get(provider_id)
        with self._lock:
            secret = str(api_key or "").strip()
            if secret:
                self._secrets[provider_id] = secret
            else:
                self._secrets.pop(provider_id, None)

    def candidates(self, model: str, provider_id: Optional[str] = None) -> list[ProviderConfig]:
        if provider_id:
            configs = [self.get(provider_id)]
        else:
            with self._lock:
                rows = self._connection.execute(
                    "SELECT * FROM provider_configs WHERE enabled = 1 ORDER BY name, id"
                ).fetchall()
            configs = [_config_from_row(row) for row in rows]
        return [
            config
            for config in configs
            if config.enabled and (model in config.models or "*" in config.models)
        ]

    def chat(
        self,
        payload: dict[str, Any],
        *,
        provider_id: Optional[str] = None,
    ) -> ProviderResult:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ValueError("model is required")
        candidates = self.candidates(model, provider_id)
        if not candidates:
            raise ProviderError(f"no enabled external provider supports model {model}", status=404)
        errors: list[str] = []
        for config in candidates:
            try:
                self._check_budget(config)
                secret = self._secret_for(config)
                if not secret:
                    raise ProviderError(
                        f"provider {config.name} has no API key configured",
                        status=401,
                    )
                started = time.monotonic()
                response = self.transport(
                    config,
                    "/chat/completions",
                    payload,
                    {"Authorization": f"Bearer {secret}"},
                )
                latency = max(0.0, time.monotonic() - started)
                usage = response.get("usage") if isinstance(response, dict) else None
                usage = usage if isinstance(usage, dict) else {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                input_rate, output_rate, priced = self.pricing(config, model)
                usage_known = "prompt_tokens" in usage and "completion_tokens" in usage
                cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
                self._record_usage(config.id, model, prompt_tokens, completion_tokens, cost,
                                   unpriced=not priced, missing_usage=not usage_known)
                return ProviderResult(
                    provider_id=config.id,
                    model=model,
                    response=response,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                    latency_seconds=latency,
                    cost_estimate_known=priced and usage_known,
                )
            except ProviderError as exc:
                errors.append(f"{config.name}: {exc}")
                if not exc.transient:
                    raise
        raise ProviderError("all external providers failed: " + "; ".join(errors), transient=True)

    def stream_chat(
        self,
        payload: dict[str, Any],
        *,
        on_chunk: Callable[[dict[str, Any]], None],
        provider_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ProviderResult:
        model = str(payload.get("model") or "").strip()
        if not model:
            raise ValueError("model is required")
        candidates = self.candidates(model, provider_id)
        if not candidates:
            raise ProviderError(f"no enabled external provider supports model {model}", status=404)
        for config in candidates:
            if cancel_event is not None and cancel_event.is_set():
                raise ProviderCancelled()
            self._check_budget(config)
            secret = self._secret_for(config)
            if not secret:
                raise ProviderError(f"provider {config.name} has no API key configured", status=401)
            started = time.monotonic()
            emitted = False
            first_token = None
            usage: dict[str, Any] = {}
            content: list[str] = []
            reasoning: list[str] = []
            calls: dict[int, dict[str, Any]] = {}
            finish_reason = None
            chunks = None
            recorded = False
            try:
                headers = {"Authorization": f"Bearer {secret}"}
                request = {**payload, "stream": True, "stream_options": {"include_usage": True}}
                if self.stream_transport is None:
                    response = self.transport(config, "/chat/completions", {**payload, "stream": False}, headers)
                    choice = response["choices"][0]
                    chunks = iter([
                        {"choices": [{"index": 0, "delta": choice["message"], "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}], "usage": response.get("usage", {})},
                    ])
                else:
                    chunks = iter(self.stream_transport(config, "/chat/completions", request, headers, cancel_event))
                for packet in chunks:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProviderCancelled()
                    if packet.get("error"):
                        raise ProviderError("upstream stream error: " + str(packet["error"]), transient=True)
                    if isinstance(packet.get("usage"), dict):
                        usage = packet["usage"]
                    for choice in packet.get("choices") or []:
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}
                        text = delta.get("content") or ""
                        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if isinstance(text, str):
                            content.append(text)
                        if isinstance(thought, str):
                            reasoning.append(thought)
                        for ordinal, call in enumerate(delta.get("tool_calls") or []):
                            index = int(call.get("index", ordinal))
                            accumulated = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                            if call.get("id"):
                                accumulated["id"] = call["id"]
                            function = call.get("function") or {}
                            for field in ("name", "arguments"):
                                fragment = function.get(field)
                                if isinstance(fragment, str):
                                    accumulated["function"][field] += fragment
                                elif field == "arguments" and isinstance(fragment, dict):
                                    accumulated["function"][field] += json.dumps(fragment)
                        if first_token is None and (text or thought or delta.get("tool_calls")):
                            first_token = time.monotonic() - started
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                    # Once anything has been forwarded, never replay on another provider.
                    emitted = True
                    on_chunk(packet)
                if finish_reason is None:
                    raise ProviderError("upstream stream ended before a completion marker", transient=True)
                message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
                if reasoning:
                    message["reasoning_content"] = "".join(reasoning)
                if calls:
                    message["tool_calls"] = [calls[key] for key in sorted(calls)]
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                input_rate, output_rate, priced = self.pricing(config, model)
                usage_known = "prompt_tokens" in usage and "completion_tokens" in usage
                cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
                self._record_usage(config.id, model, prompt_tokens, completion_tokens, cost,
                                   unpriced=not priced, missing_usage=not usage_known)
                recorded = True
                return ProviderResult(
                    provider_id=config.id, model=model,
                    response={"choices": [{"message": message, "finish_reason": finish_reason}], "usage": usage},
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    cost_usd=cost, latency_seconds=time.monotonic() - started,
                    streamed=self.stream_transport is not None,
                    time_to_first_token_seconds=first_token,
                    cost_estimate_known=priced and usage_known,
                )
            except ProviderError as exc:
                if emitted or not exc.transient or config is candidates[-1]:
                    raise
            finally:
                if emitted and not recorded:
                    input_rate, output_rate, priced = self.pricing(config, model)
                    prompt = int(usage.get("prompt_tokens") or 0)
                    completion = int(usage.get("completion_tokens") or 0)
                    self._record_usage(
                        config.id, model, prompt, completion,
                        (prompt * input_rate + completion * output_rate) / 1_000_000,
                        unpriced=not priced,
                        missing_usage="prompt_tokens" not in usage or "completion_tokens" not in usage,
                    )
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
        raise ProviderError("all external providers failed", transient=True)

    def monthly_spend(self, provider_id: str, *, month: Optional[str] = None) -> float:
        month = month or _month_key(self.clock())
        with self._lock:
            row = self._connection.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM provider_usage WHERE provider_id = ? AND month = ?",
                (provider_id, month),
            ).fetchone()
        return float(row[0])

    def usage(self, provider_id: Optional[str] = None) -> dict[str, Any]:
        clauses = " WHERE provider_id = ?" if provider_id else ""
        values = (provider_id,) if provider_id else ()
        with self._lock:
            rows = self._connection.execute(
                "SELECT provider_id, month, SUM(requests), SUM(prompt_tokens), "
                "SUM(completion_tokens), SUM(cost_usd) FROM provider_usage"
                + clauses
                + " GROUP BY provider_id, month ORDER BY month DESC, provider_id",
                values,
            ).fetchall()
        return {
            "schema": "machboost.provider-usage.v1",
            "usage": [
                {
                    "provider_id": str(row[0]),
                    "month": str(row[1]),
                    "requests": int(row[2]),
                    "prompt_tokens": int(row[3]),
                    "completion_tokens": int(row[4]),
                    "cost_usd": round(float(row[5]), 8),
                }
                for row in rows
            ],
        }

    def _secret_for(self, config: ProviderConfig) -> Optional[str]:
        with self._lock:
            direct = self._secrets.get(config.id)
        if direct:
            return direct
        if config.api_key_env and _is_provider_key_variable(config.api_key_env):
            return os.environ.get(config.api_key_env) or None
        return None

    def _check_budget(self, config: ProviderConfig) -> None:
        if config.monthly_budget_usd is None:
            return
        if self.monthly_spend(config.id) >= config.monthly_budget_usd:
            raise ProviderBudgetError(f"provider {config.name} reached its monthly budget")

    def _record_usage(
        self,
        provider_id: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        *,
        unpriced: bool = False,
        missing_usage: bool = False,
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO provider_usage (
                    provider_id, month, model, requests, prompt_tokens,
                    completion_tokens, cost_usd, updated_at, unpriced_requests, missing_usage_requests
                ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider_id, month, model) DO UPDATE SET
                    requests = requests + 1,
                    prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = completion_tokens + excluded.completion_tokens,
                    cost_usd = cost_usd + excluded.cost_usd,
                    unpriced_requests = unpriced_requests + excluded.unpriced_requests,
                    missing_usage_requests = missing_usage_requests + excluded.missing_usage_requests,
                    updated_at = excluded.updated_at
                """,
                (
                    provider_id,
                    _month_key(self.clock()),
                    model,
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
                    max(0.0, float(cost_usd)),
                    self.clock(),
                    int(unpriced),
                    int(missing_usage),
                ),
            )

    def _migrate(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS provider_configs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    enabled INTEGER NOT NULL,
                    api_key_env TEXT,
                    monthly_budget_usd REAL,
                    input_cost_per_million REAL NOT NULL,
                    output_cost_per_million REAL NOT NULL,
                    timeout_seconds REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS provider_usage (
                    provider_id TEXT NOT NULL,
                    month TEXT NOT NULL,
                    model TEXT NOT NULL,
                    requests INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(provider_id, month, model),
                    FOREIGN KEY(provider_id) REFERENCES provider_configs(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS provider_prices (
                    provider_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_rate REAL NOT NULL,
                    output_rate REAL NOT NULL,
                    PRIMARY KEY(provider_id, model),
                    FOREIGN KEY(provider_id) REFERENCES provider_configs(id) ON DELETE CASCADE
                );
                """
            )
            columns = {row[1] for row in self._connection.execute("PRAGMA table_info(provider_usage)")}
            if "unpriced_requests" not in columns:
                self._connection.execute("ALTER TABLE provider_usage ADD COLUMN unpriced_requests INTEGER NOT NULL DEFAULT 0")
                self._connection.execute("UPDATE provider_usage SET unpriced_requests=requests WHERE cost_usd=0")
            if "missing_usage_requests" not in columns:
                self._connection.execute("ALTER TABLE provider_usage ADD COLUMN missing_usage_requests INTEGER NOT NULL DEFAULT 0")
                self._connection.execute("UPDATE provider_usage SET missing_usage_requests=requests WHERE prompt_tokens=0 AND completion_tokens=0")


def route_with_fallback(
    mode: str,
    *,
    local: Callable[[], Any],
    external: Callable[[], Any],
) -> tuple[str, Any]:
    mode = str(mode).strip().lower()
    if mode not in ROUTE_MODES:
        raise ValueError(f"route mode must be one of: {', '.join(sorted(ROUTE_MODES))}")
    order = {
        "local_only": (("local", local),),
        "external_only": (("external", external),),
        "local_first": (("local", local), ("external", external)),
        "external_first": (("external", external), ("local", local)),
    }[mode]
    first_error: Optional[Exception] = None
    for index, (name, callback) in enumerate(order):
        try:
            return name, callback()
        except Exception as exc:
            if first_error is None:
                first_error = exc
            if index == len(order) - 1 or not _can_fallback(exc):
                raise
    raise first_error or RuntimeError("route failed")


def _can_fallback(exc: Exception) -> bool:
    if isinstance(exc, ProviderError):
        return exc.transient
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if str(getattr(exc, "reason", "")) in {
        "queue_full",
        "queue_timeout",
        "request_timeout",
        "server_unavailable",
    }:
        return True
    return bool(getattr(exc, "transient", False))


def _is_provider_key_variable(name: str) -> bool:
    listed = os.environ.get(PROVIDER_KEY_VARIABLES_ENV, "").split(",")
    return bool(PROVIDER_KEY_VARIABLE.fullmatch(name)) or name in {item.strip() for item in listed}


def _url_origin(url: str) -> tuple[str, Optional[str], Optional[int]]:
    parsed = urlparse(url)
    return parsed.scheme, parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)


def _provider_endpoint(config: ProviderConfig, path: str) -> str:
    base = urlparse(config.base_url)
    prefix = base.path.rstrip("/")
    if not prefix.endswith("/v1"):
        prefix += "/v1"
    return base._replace(path=prefix + path, fragment="").geturl()


def _default_stream_transport(
    config: ProviderConfig,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    cancel_event: Optional[threading.Event],
) -> Iterable[dict[str, Any]]:
    request = urllib.request.Request(
        _provider_endpoint(config, path), data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers},
        method="POST",
    )
    finished = threading.Event()
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            if cancel_event is not None:
                def close_when_cancelled() -> None:
                    while not finished.wait(0.05):
                        if cancel_event.is_set():
                            # Closing a buffered reader alone can block behind its
                            # current read. Shut down the stdlib socket first.
                            raw = getattr(getattr(response, "fp", None), "raw", None)
                            connection = getattr(raw, "_sock", None)
                            if connection is not None:
                                try:
                                    connection.shutdown(socket.SHUT_RDWR)
                                except OSError:
                                    pass
                            else:
                                response.close()
                            return
                threading.Thread(target=close_when_cancelled, daemon=True).start()
            data: list[str] = []
            event_size = 0
            first_line = True
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelled()
                line = response.readline(1_048_577)
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelled()
                if len(line) > 1_048_576:
                    raise ProviderError("upstream SSE line exceeds size limit")
                decoded = line.decode("utf-8").rstrip("\r\n")
                if first_line:
                    decoded = decoded.removeprefix("\ufeff")
                    first_line = False
                if decoded.startswith("data:"):
                    data.append(decoded[5:].removeprefix(" "))
                    event_size += len(line)
                    if event_size > 2_097_152:
                        raise ProviderError("upstream SSE event exceeds size limit")
                if not decoded or not line:
                    if data:
                        event = "\n".join(data)
                        data = []
                        event_size = 0
                        if event.strip() == "[DONE]":
                            return
                        packet = json.loads(event)
                        if not isinstance(packet, dict):
                            raise ProviderError("upstream SSE event must be a JSON object")
                        yield packet
                    if not line:
                        return
    except ProviderError:
        raise
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        if exc.code == 400 and "stream_options" in payload:
            try:
                error = json.loads(detail).get("error", {})
            except (json.JSONDecodeError, AttributeError):
                error = {}
            if isinstance(error, dict) and error.get("param") in {
                "stream_options", "stream_options.include_usage"
            }:
                # Some compatible APIs stream but do not implement usage events.
                compatible = {key: value for key, value in payload.items() if key != "stream_options"}
                yield from _default_stream_transport(config, path, compatible, headers, cancel_event)
                return
        raise ProviderError(f"upstream HTTP {exc.code}: {detail}", status=exc.code,
                            transient=exc.code in TRANSIENT_STATUS_CODES) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderError("upstream returned invalid SSE JSON", transient=True) from exc
    except (OSError, ValueError, HTTPException, urllib.error.URLError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled() from exc
        raise ProviderError(f"upstream stream connection failed: {exc}", transient=True) from exc
    finally:
        finished.set()


def _default_transport(
    config: ProviderConfig,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    request = urllib.request.Request(
        _provider_endpoint(config, path),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(
            f"upstream HTTP {exc.code}: {detail}",
            status=exc.code,
            transient=exc.code in TRANSIENT_STATUS_CODES,
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ProviderError(f"upstream connection failed: {exc}", transient=True) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderError("upstream returned invalid JSON", transient=True) from exc


def _config_from_row(row: sqlite3.Row) -> ProviderConfig:
    return ProviderConfig(
        id=str(row["id"]),
        name=str(row["name"]),
        base_url=str(row["base_url"]),
        models=tuple(json.loads(row["models_json"] or "[]")),
        enabled=bool(row["enabled"]),
        api_key_env=row["api_key_env"],
        monthly_budget_usd=(
            None if row["monthly_budget_usd"] is None else float(row["monthly_budget_usd"])
        ),
        input_cost_per_million=float(row["input_cost_per_million"]),
        output_cost_per_million=float(row["output_cost_per_million"]),
        timeout_seconds=float(row["timeout_seconds"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _month_key(timestamp: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(timestamp))
