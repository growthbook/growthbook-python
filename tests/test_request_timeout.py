#!/usr/bin/env python
"""Request timeout configuration.

The default has to be finite: before it, `PoolManager(timeout=None)` meant
`Timeout(connect=None, read=None, total=None)`, so a fetch against a slow or
black-hole endpoint blocked startup forever with no caller-visible bound.
"""

import dataclasses
import inspect
import socket
import threading
import time
from unittest.mock import MagicMock, patch

import aiohttp
import pytest

from growthbook import GrowthBook, GrowthBookClient, FeatureRepository, feature_repo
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


def test_fetch_is_bounded_by_configured_timeout(black_hole):
    repo = FeatureRepository()
    repo.request_timeout = 0.3

    done = threading.Event()
    elapsed = []

    def fetch():
        started = time.monotonic()
        try:
            repo._get(f"{black_hole}/api/features/k")
        except Exception:
            pass
        elapsed.append(time.monotonic() - started)
        done.set()

    threading.Thread(target=fetch, daemon=True).start()
    assert done.wait(timeout=10), "the fetch never returned — timeout not applied"
    assert elapsed[0] < 0.9, f"took {elapsed[0]:.2f}s for a 0.3s timeout"


@pytest.mark.asyncio
async def test_async_fetch_is_bounded_by_configured_timeout(black_hole):
    repo = FeatureRepository()
    repo.request_timeout = 0.3
    started = time.monotonic()
    # The async fetch logs and swallows the timeout, returning no payload.
    assert await repo._fetch_and_decode_async(black_hole, "k") is None
    elapsed = time.monotonic() - started

    assert elapsed < 0.9, f"took {elapsed:.2f}s for a 0.3s timeout"


def test_async_opt_out_keeps_aiohttp_default_bound():
    # None used to produce ClientTimeout() with no limit at all, although the
    # upgrade note promises the old async behavior (aiohttp's 300s default).
    repo = FeatureRepository()
    repo.request_timeout = None
    assert repo._client_timeout() == aiohttp.client.DEFAULT_TIMEOUT


_DEFAULT = aiohttp.client.DEFAULT_TIMEOUT


@pytest.mark.parametrize(
    "connect, read, expected",
    [
        # One phase opted out: its aiohttp default may be None (sock_read
        # always is), so the overall limit must stay as the backstop.
        (2, None, (_DEFAULT.total, 2, 2, _DEFAULT.sock_read)),
        (None, 3, (_DEFAULT.total, _DEFAULT.connect, _DEFAULT.sock_connect, 3)),
        # Both bounded: total is dropped so a large payload isn't cut, and the
        # connect limit also covers hostname lookup via `connect`.
        (2, 3, (None, 2, 2, 3)),
    ],
)
def test_async_timeout_per_phase(connect, read, expected):
    repo = FeatureRepository()
    repo.request_timeout = None
    repo.http_connect_timeout = connect
    repo.http_read_timeout = read
    timeout = repo._client_timeout()
    assert (timeout.total, timeout.connect, timeout.sock_connect, timeout.sock_read) == expected


def test_async_default_bounds_dns_lookup():
    # sock_connect covers only the TCP connect. With total dropped and
    # connect left None, a stalled DNS lookup had no deadline at all.
    timeout = FeatureRepository()._client_timeout()
    assert timeout.total is None
    assert timeout.connect == DEFAULT_REQUEST_TIMEOUT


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


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_timeout_is_rejected(value):
    # NaN passes `value <= 0`, and infinity is not a usable socket timeout.
    with pytest.raises(ValueError, match="finite"):
        resolve_request_timeouts(value)
    with pytest.raises(ValueError, match="finite"):
        GrowthBook(http_read_timeout=value)
    with pytest.raises(ValueError, match="finite"):
        GrowthBookClient(Options(http_connect_timeout=value))


def test_invalid_timeout_fails_at_construction():
    with pytest.raises(ValueError):
        GrowthBook(request_timeout=0)


def test_invalid_timeout_fails_before_any_side_effect():
    # Validation used to run after plugins started and after the instance had
    # registered its callback on the shared repository.
    callbacks = list(feature_repo._feature_update_callbacks)
    with patch.object(GrowthBook, "_initialize_plugins") as init_plugins:
        with pytest.raises(ValueError):
            GrowthBook(client_key="k", request_timeout=0)
    init_plugins.assert_not_called()
    assert feature_repo._feature_update_callbacks == callbacks


def test_invalid_async_options_fail_at_construction():
    # Raised inside the first fetch before, where it was swallowed and the
    # client ran without features.
    with pytest.raises(ValueError, match="request_timeout"):
        GrowthBookClient(Options(request_timeout=0))
    with pytest.raises(ValueError, match="http_read_timeout"):
        GrowthBookClient({"http_read_timeout": -1})


def test_invalid_shared_repo_timeout_is_named_as_such():
    old = feature_repo.request_timeout
    feature_repo.request_timeout = 0
    try:
        with pytest.raises(ValueError, match=r"^feature_repo\.request_timeout"):
            GrowthBook()
        # An instance that sets its own value doesn't inherit the bad one.
        GrowthBook(request_timeout=1)
    finally:
        feature_repo.request_timeout = old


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
        # Its owner's retry policy is kept, not overridden per request.
        assert "retries" not in call.kwargs


def test_replaced_own_pool_is_released():
    repo = FeatureRepository()
    own = repo._pool()
    with patch.object(own, "clear") as clear:
        injected = MagicMock()
        repo.http = injected
        assert repo._pool() is injected
    clear.assert_called_once()
    assert repo._own_http is None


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
    long_lived = GrowthBook(
        api_host="https://example.invalid", client_key="a", request_timeout=10, max_fetch_retries=0
    )
    per_request = GrowthBook(api_host="https://example.invalid", client_key="b", max_fetch_retries=0)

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


def test_request_timeout_is_appended_after_existing_parameters():
    # Appended after every earlier parameter so existing positional call sites
    # keep their meaning.
    params = list(inspect.signature(GrowthBook.__init__).parameters)
    assert params.index("request_timeout") == params.index("remoteGroupIds") + 1
    assert params.index("http_connect_timeout") == params.index("forcedVariations") + 1


# Options as released in 4.1.0. It is a plain positional dataclass, so new
# fields go after these and these keep their order.
RELEASED_OPTIONS_FIELDS = [
    "url", "api_host", "client_key", "decryption_key", "cache_ttl", "stale_ttl",
    "enabled", "qa_mode", "enable_dev_mode", "refresh_strategy",
    "sticky_bucket_service", "sticky_bucket_identifier_attributes",
    "on_experiment_viewed", "on_feature_usage", "tracking_plugins",
    "http_connect_timeout", "http_read_timeout", "event_logger", "remote_eval",
    "cache_key_attributes", "remote_eval_cache_size", "sticky_bucket_cache_ttl",
    "sticky_bucket_cache_size",
]


def test_options_new_fields_are_appended_after_the_released_ones():
    # Inserting a field mid-list shifted every positional argument after it:
    # Options(..., 1000, 30, 500) silently stopped meaning
    # remote_eval_cache_size, sticky_bucket_cache_ttl, sticky_bucket_cache_size.
    names = [f.name for f in dataclasses.fields(Options)]
    assert names[:len(RELEASED_OPTIONS_FIELDS)] == RELEASED_OPTIONS_FIELDS
    assert names[len(RELEASED_OPTIONS_FIELDS):][:1] == ["request_timeout"]