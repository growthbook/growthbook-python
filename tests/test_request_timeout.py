#!/usr/bin/env python
"""Request timeout configuration.

The default has to be finite: before it, `PoolManager(timeout=None)` meant
`Timeout(connect=None, read=None, total=None)`, so a fetch against a slow or
black-hole endpoint blocked startup forever with no caller-visible bound.
"""

import socket
import threading

import pytest

from growthbook import GrowthBook, FeatureRepository
from growthbook.common_types import (
    DEFAULT_REQUEST_TIMEOUT,
    Options,
    resolve_request_timeouts,
)


@pytest.fixture
def black_hole():
    """An endpoint that accepts the connection and then says nothing."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    accepted = []

    def accept_forever():
        while True:
            try:
                accepted.append(srv.accept()[0])
            except OSError:
                return

    threading.Thread(target=accept_forever, daemon=True).start()
    host, port = srv.getsockname()
    yield f"http://{host}:{port}"
    srv.close()
    for conn in accepted:
        conn.close()


def test_fetch_is_bounded_by_default(black_hole):
    repo = FeatureRepository()
    repo.request_timeout = 0.3

    done = threading.Event()

    def fetch():
        try:
            repo._get(f"{black_hole}/api/features/k")
        except Exception:
            pass
        done.set()

    threading.Thread(target=fetch, daemon=True).start()
    assert done.wait(timeout=10), "the fetch never returned — timeout not applied"


def test_default_is_finite():
    # The point of the change: an unconfigured repository still has a bound.
    assert DEFAULT_REQUEST_TIMEOUT > 0
    assert Options().request_timeout == DEFAULT_REQUEST_TIMEOUT
    assert FeatureRepository().request_timeout == DEFAULT_REQUEST_TIMEOUT


def test_each_override_applies_on_its_own():
    # The old `connect and read` guard meant setting one alone did nothing.
    assert resolve_request_timeouts(5, 1, None) == (1, 5)
    assert resolve_request_timeouts(5, None, 2) == (5, 2)
    assert resolve_request_timeouts(5, None, None) == (5, 5)
    # None opts out entirely, and stays opted out.
    assert resolve_request_timeouts(None, None, None) == (None, None)


def test_zero_is_rejected_rather_than_disabling():
    # `timeout=0` reads as "no timeout" in several HTTP stacks, and the old
    # falsy check made it disable both. A typo must not reinstate the hang.
    for kwargs in ({"request_timeout": 0}, {"connect_timeout": 0}, {"read_timeout": 0}):
        args = {"request_timeout": 1, **kwargs}
        with pytest.raises(ValueError, match="greater than 0"):
            resolve_request_timeouts(**args)

    with pytest.raises(ValueError, match="greater than 0"):
        resolve_request_timeouts(-1)
    with pytest.raises(ValueError, match="number of seconds"):
        resolve_request_timeouts("2")  # type: ignore[arg-type]


def test_invalid_timeout_fails_at_construction():
    with pytest.raises(ValueError):
        GrowthBook(request_timeout=0)


def test_pool_is_rebuilt_when_timeouts_change():
    # The pool used to be cached on first use, so the first request's timeout
    # stuck for the process lifetime.
    repo = FeatureRepository()
    repo.request_timeout = 5
    first = repo._pool()
    assert repo._pool() is first  # unchanged config reuses the pool

    repo.request_timeout = 1
    second = repo._pool()
    assert second is not first
    assert second.connection_pool_kw["timeout"].connect_timeout == 1
