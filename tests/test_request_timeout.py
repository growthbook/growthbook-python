#!/usr/bin/env python
"""Request timeout configuration.

The default has to be finite: before it, `PoolManager(timeout=None)` meant
`Timeout(connect=None, read=None, total=None)`, so a fetch against a slow or
black-hole endpoint blocked startup forever with no caller-visible bound.
"""

import inspect
import socket
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from growthbook import GrowthBook, FeatureRepository, feature_repo
from growthbook.common_types import (
    DEFAULT_REQUEST_TIMEOUT,
    Options,
    resolve_request_timeouts,
)


class BlackHole(str):
    """The endpoint URL, plus the connections it accepted."""

    def __new__(cls, url, accepted):
        obj = super().__new__(cls, url)
        obj.accepted = accepted
        return obj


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
    yield BlackHole(f"http://{host}:{port}", accepted)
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


def test_timed_out_get_is_not_retried(black_hole):
    # urllib3's default Retry(3) re-sent the GET after each timeout, so the
    # real bound was about 4x the configured one.
    repo = FeatureRepository()
    repo.request_timeout = 0.3
    started = time.monotonic()
    with pytest.raises(Exception):
        repo._get(f"{black_hole}/api/features/k")
    elapsed = time.monotonic() - started

    assert elapsed < 0.9, f"took {elapsed:.2f}s for a 0.3s timeout"
    assert len(black_hole.accepted) == 1


def test_injected_pool_is_kept_and_gets_the_timeout():
    # A pool assigned from outside (proxy, custom CA) must not be replaced.
    repo = FeatureRepository()
    injected = MagicMock()
    repo.http = injected
    repo.request_timeout = 3
    repo._get("https://example.invalid/api/features/k")
    repo._post("https://example.invalid/api/eval/k", {})

    assert repo.http is injected
    for call in injected.request.call_args_list:
        assert call.kwargs["timeout"].connect_timeout == 3
        assert call.kwargs["timeout"].read_timeout == 3


def test_constructor_does_not_touch_the_shared_repo():
    # Every GrowthBook() used to write its timeouts into the process-wide
    # feature_repo: the last one constructed won for everyone, and a value
    # configured on feature_repo directly was wiped to None.
    old = feature_repo.http_connect_timeout
    feature_repo.http_connect_timeout = 0.5
    try:
        GrowthBook(request_timeout=10, http_read_timeout=7)
        GrowthBook()
        assert feature_repo.request_timeout == DEFAULT_REQUEST_TIMEOUT
        assert feature_repo.http_connect_timeout == 0.5
        assert feature_repo.http_read_timeout is None
    finally:
        feature_repo.http_connect_timeout = old


def test_each_instance_fetches_with_its_own_timeout():
    seen = []
    long_lived = GrowthBook(api_host="https://example.invalid", client_key="a", request_timeout=10)
    per_request = GrowthBook(api_host="https://example.invalid", client_key="b")

    def fake_get(url, headers=None):
        seen.append(feature_repo._timeouts())
        raise RuntimeError("offline")

    with patch.object(feature_repo, "_get", side_effect=fake_get):
        long_lived.load_features(force_refresh=True)
        per_request.load_features(force_refresh=True)
    # Outside any instance call the repository defaults apply again.
    assert feature_repo._timeouts() == (DEFAULT_REQUEST_TIMEOUT, DEFAULT_REQUEST_TIMEOUT)

    assert seen == [(10, 10), (DEFAULT_REQUEST_TIMEOUT, DEFAULT_REQUEST_TIMEOUT)]


def test_direct_repo_configuration_still_applies():
    # Configuring feature_repo directly keeps working for instances that don't
    # set their own value, field by field.
    old = feature_repo.http_connect_timeout
    feature_repo.http_connect_timeout = 0.5
    try:
        assert GrowthBook()._resolve_timeouts() == (0.5, DEFAULT_REQUEST_TIMEOUT)
        assert GrowthBook(http_connect_timeout=1)._resolve_timeouts() == (1, DEFAULT_REQUEST_TIMEOUT)
        # An explicit None opts this instance out, unlike not passing it.
        assert GrowthBook(request_timeout=None)._resolve_timeouts() == (0.5, None)
    finally:
        feature_repo.http_connect_timeout = old


def test_request_timeout_is_the_last_constructor_parameter():
    # Appended last so existing positional call sites keep their meaning.
    params = list(inspect.signature(GrowthBook.__init__).parameters)
    assert params[-1] == "request_timeout"
    assert params.index("http_connect_timeout") == params.index("forcedVariations") + 1
