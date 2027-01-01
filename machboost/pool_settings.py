"""Defaults for every pooling timeout and margin."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import os
from typing import Any, Mapping, Optional


POOL_ENV_PREFIX = "MACHBOOST_POOL_"


@dataclass(frozen=True)
class PoolSettings:
    """Every pooling timeout and margin. Override with MACHBOOST_POOL_<NAME>."""

    # Health checks
    probe_interval: float = 1.0
    probe_timeout: float = 1.5
    probe_ttl: float = 2.0
    catalog_interval: float = 10.0
    offline_after: int = 2
    # Connections to a host
    connect_timeout: float = 2.0
    hang_timeout: float = 10.0
    read_timeout: float = 600.0
    cancel_timeout: float = 2.0
    watch_interval: float = 0.25
    # Failure handling
    cooldown_seconds: float = 10.0
    cooldown_max: float = 60.0
    busy_cooldown: float = 1.0
    # How long a machine counts as full at the number of requests it accepted.
    full_ttl: float = 30.0
    # How long a request waits for room when every machine is full.
    busy_wait: float = 120.0
    denied_ttl: float = 60.0
    # Scoring
    default_service_seconds: float = 0.75
    expected_output_tokens: int = 256
    cold_load_seconds: float = 8.0
    batch_slowdown: float = 0.12
    tie_seconds: float = 0.02
    tie_ratio: float = 0.05
    # Conversation affinity
    affinity_size: int = 4096
    affinity_ttl: float = 1800.0
    affinity_margin: float = 0.25
    prefill_tokens_per_second: float = 1000.0
    characters_per_token: float = 4.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{item.name} must be a finite number of zero or more")
        for name in (
            "probe_timeout",
            "offline_after",
            "connect_timeout",
            "hang_timeout",
            "read_timeout",
            "cancel_timeout",
            "watch_interval",
            "prefill_tokens_per_second",
            "characters_per_token",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero")

    @classmethod
    def from_env(cls, environment: Optional[Mapping[str, str]] = None) -> PoolSettings:
        environment = os.environ if environment is None else environment
        values: dict[str, Any] = {}
        for item in fields(cls):
            name = POOL_ENV_PREFIX + item.name.upper()
            raw = str(environment.get(name) or "").strip()
            if not raw:
                continue
            try:
                values[item.name] = type(item.default)(raw)
            except ValueError as exc:
                raise ValueError(f"{name} must be a number") from exc
        return cls(**values)
