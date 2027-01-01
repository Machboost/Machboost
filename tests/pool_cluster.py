"""Run real MachBoost server processes with a fake model, for pooling tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen


MODEL = "qwen2.5-coder:7b"
ADMIN_TOKEN = "gateway-admin-key"
PEER_TOKEN = "peer-saved-key"
ROOT = Path(__file__).resolve().parents[1]


def answer(tokens: int) -> str:
    return "".join(f"w{index} " for index in range(tokens))


def serve(config: dict[str, Any]) -> None:
    from machboost import pool, server
    from machboost.models import resolve_model
    from machboost.routing import HostTarget
    from machboost.workspace import WorkspaceStore
    from tests.test_server import FakeService, FakeStats

    home = Path(config["home"])
    executed = home / "executed.log"

    class Accelerator:
        def __init__(self) -> None:
            self.service = FakeService()

        def generate_chat(self, messages, *, max_tokens, on_text=None, **_: Any):
            with executed.open("a") as log:
                log.write(json.dumps(messages[-1]["content"]) + "\n")
            with (home / "prompts.log").open("a") as log:
                log.write(json.dumps(messages) + "\n")
            if config.get("generation_error"):
                raise RuntimeError(config["generation_error"])
            time.sleep(config.get("prefill", 0.0))
            for index in range(config["tokens"]):
                if index == config.get("die_at"):
                    os._exit(1)
                on_text(f"w{index} ")
                time.sleep(config["token_delay"])
            return answer(config["tokens"]), FakeStats(generated_tokens=config["tokens"])

        def generate(self, prompt, **options: Any):
            return self.generate_chat([{"content": prompt}], **options)

    def load(_: Any) -> Accelerator:
        if config.get("load_error"):
            raise RuntimeError(config["load_error"])
        return Accelerator()

    # A real host lists the alias in its catalog and the repository when loaded.
    rows = [
        {
            "name": name,
            "repository": resolve_model(name).model,
            "cached": True,
            "support": "ready",
        }
        for name in config["models"]
    ]
    server.catalog_rows = pool.catalog_rows = lambda *_, **__: rows
    gateway = None
    if config.get("peers") is not None:
        gateway = pool.PoolGateway(
            pool.StaticHostSource(
                HostTarget(name, name, url, config.get("peer_keys", {}).get(name, PEER_TOKEN))
                for name, url in config["peers"].items()
            )
        )
    manager = server.RuntimeManager(
        loader=load, replicas=config["slots"], max_queue=config.get("max_queue", 64)
    )
    if config.get("loaded", True):
        manager.get_or_load(config["models"][0])
    team_store = None
    if config.get("key"):
        from machboost.team import TeamStore

        team_store = TeamStore(home / "team.sqlite3")
        (home / "key").write_text(team_store.create_key("gateway", **config["key"]).token)
    server.serve(
        "127.0.0.1",
        config["port"],
        manager=manager,
        api_token=config["token"],
        require_auth=True,
        pool=gateway,
        team_store=team_store,
        ready=lambda running: print(running.server_port, flush=True),
    )


class Host:
    def __init__(self, name: str, **config: Any) -> None:
        self.name = name
        self.home = tempfile.TemporaryDirectory()
        self.config = {
            "home": self.home.name,
            "port": 0,
            "models": [MODEL],
            "slots": 1,
            "tokens": 5,
            "token_delay": 0.01,
            "token": PEER_TOKEN,
            **config,
        }
        self.process: Optional[subprocess.Popen[str]] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.config['port']}"

    @property
    def executed(self) -> list[str]:
        path = Path(self.home.name) / "executed.log"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    @property
    def prompts(self) -> list[list[dict[str, Any]]]:
        path = Path(self.home.name) / "prompts.log"
        return [json.loads(line) for line in path.read_text().splitlines()]

    @property
    def key(self) -> Optional[str]:
        path = Path(self.home.name) / "key"
        return path.read_text() if path.exists() else None

    def start(self) -> Host:
        environment = {
            **os.environ,
            "MACHBOOST_HOME": self.home.name,
            "HOME": self.home.name,
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for name in ("MACHBOOST_API_TOKEN", "MACHBOOST_HOST"):
            environment.pop(name, None)
        environment.update(self.config.get("environment") or {})
        with (Path(self.home.name) / "server.log").open("ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "tests.pool_cluster", json.dumps(self.config)],
                cwd=ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )
        assert self.process.stdout is not None
        line = self.process.stdout.readline().strip()
        if not line:
            raise RuntimeError((Path(self.home.name) / "server.log").read_text()[-2000:])
        self.config["port"] = int(line)
        return self

    def signal(self, number: int) -> None:
        assert self.process is not None
        self.process.send_signal(number)

    def kill(self) -> None:
        if self.process is None:
            return
        self.process.kill()
        self.process.wait()
        assert self.process.stdout is not None
        self.process.stdout.close()
        self.process = None

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.signal(signal.SIGCONT)
        self.kill()
        self.home.cleanup()


class Cluster:
    """A gateway process and its peers."""

    def __init__(self, *peers: Host, also: Optional[dict[str, str]] = None, **gateway: Any) -> None:
        """`also` saves a peer once more, under another name and address."""
        self.peers = {host.name: host for host in peers}
        workers = [threading.Thread(target=host.start) for host in peers]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        environment = {
            "MACHBOOST_POOL_PROBE_INTERVAL": "0.2",
            "MACHBOOST_POOL_PROBE_TIMEOUT": "0.5",
            "MACHBOOST_POOL_HANG_TIMEOUT": "1.5",
            **gateway.pop("environment", {}),
        }
        self.gateway = Host(
            "gateway",
            peers={
                **{host.name: host.url for host in peers},
                **{
                    name: self.peers[peer].url.replace("127.0.0.1", "localhost")
                    for name, peer in (also or {}).items()
                },
            },
            peer_keys={host.name: host.key for host in peers if host.key},
            token=ADMIN_TOKEN,
            environment=environment,
            # The gateway joins the pool only when a test gives it the model.
            **{"models": ["qwen2.5:3b"], "loaded": False, **gateway},
        )
        try:
            self.gateway.start()
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Cluster:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        for host in (self.gateway, *self.peers.values()):
            host.close()

    def request(
        self,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        token: str = ADMIN_TOKEN,
        timeout: float = 30.0,
        headers: Optional[dict[str, str]] = None,
    ) -> Any:
        return urlopen(
            Request(
                self.gateway.url + path,
                data=None if payload is None else json.dumps(payload).encode(),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    **(headers or {}),
                },
            ),
            timeout=timeout,
        )

    def json(self, path: str, payload: Optional[dict[str, Any]] = None, **options: Any) -> Any:
        with self.request(path, payload, **options) as response:
            return json.load(response)

    def host_status(self, name: str) -> dict[str, Any]:
        return next(
            row for row in self.json("/api/pool/status")["hosts"] if row["name"] == name
        )

    def chat(self, content: str = "hi", **payload: Any) -> ChatResult:
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "stream": True,
            **payload,
        }
        started = time.monotonic()
        result = ChatResult()
        try:
            with self.request("/api/chat", body) as response:
                result.host = response.headers.get("X-MachBoost-Host") or "gateway"
                for row in _rows(response):
                    result.add(row)
        except HTTPError as exc:
            with exc:
                result.status = exc.code
                result.error = str(json.loads(exc.read()).get("error"))
        except OSError as exc:
            result.transport_error = str(exc)
        result.seconds = time.monotonic() - started
        return result


class ChatResult:
    def __init__(self) -> None:
        self.text = ""
        self.done = False
        self.status = 200
        self.host: Optional[str] = None
        self.error: Optional[str] = None
        self.transport_error: Optional[str] = None
        self.seconds = 0.0

    def add(self, row: dict[str, Any]) -> None:
        if row.get("error"):
            self.error = str(row["error"])
        elif row.get("done"):
            self.done = True
        else:
            self.text += (row.get("message") or {}).get("content") or ""

    @property
    def silently_truncated(self) -> bool:
        return not self.done and self.error is None


def _rows(response: Any) -> Iterator[dict[str, Any]]:
    for line in response:
        if line.strip():
            yield json.loads(line)


def wait_until(condition: Any, *, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition was not met in time")
        time.sleep(0.05)


if __name__ == "__main__":
    serve(json.loads(sys.argv[1]))
