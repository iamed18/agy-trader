from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import pytest

from agy_trader.core.config import EnvSettings

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_CONFIG_DIR = REPO_ROOT / "config"

_SCRUB_ENV_PREFIXES: tuple[str, ...] = (
    "AGY_",
    "ALPACA_",
    "DISCORD_",
    "FRED_",
    "SEC_",
    "FINNHUB_",
    "BLACKOUT_",
)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"})


def _is_loopback_target(family: int, address: Any) -> bool:
    if family == socket.AF_UNIX:
        return True
    if isinstance(address, tuple) and len(address) >= 1:
        host = str(address[0]).strip().lower()
        return host in _LOOPBACK_HOSTS
    return False


@pytest.fixture(autouse=True)
def _isolate_tests_from_live_repo_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Isolate unit tests from live repo .env, env secrets, and live cwd."""
    if request.node.get_closest_marker("alpaca_paper") is not None:
        return
    for key in list(os.environ.keys()):
        if key.startswith(_SCRUB_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    iso_cwd = tmp_path / "_isolated_cwd"
    iso_cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(iso_cwd)
    monkeypatch.setenv("AGY_CONFIG_DIR", str(REPO_CONFIG_DIR))
    monkeypatch.setenv("AGY_ENV_FILE", "")
    monkeypatch.setitem(EnvSettings.model_config, "env_file", None)


@pytest.fixture(autouse=True)
def _forbid_non_loopback_network(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Fail fast if any non-integration unit test attempts an external socket connection."""
    if request.node.get_closest_marker("alpaca_paper") is not None:
        return

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        if not _is_loopback_target(self.family, address):
            raise RuntimeError(
                f"Unit test attempted non-loopback socket connection to {address!r}"
            )
        return orig_connect(self, address)

    def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if not _is_loopback_target(self.family, address):
            raise RuntimeError(
                f"Unit test attempted non-loopback socket connection to {address!r}"
            )
        return orig_connect_ex(self, address)

    def _guarded_create_connection(address: tuple[str, int] | Any, *args: Any, **kwargs: Any) -> socket.socket:
        if not (isinstance(address, tuple) and len(address) >= 1 and str(address[0]).strip().lower() in _LOOPBACK_HOSTS):
            raise RuntimeError(
                f"Unit test attempted non-loopback create_connection to {address!r}"
            )
        return orig_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _guarded_create_connection)
