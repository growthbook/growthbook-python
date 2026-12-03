#!/usr/bin/env python
"""Bounded exponential retry of a failed feature fetch.

The failed call itself returns at once with the best available features;
retries run in the background (sync thread / asyncio task), so they never
extend startup. Only failures that can resolve on their own are retried:
connection errors, timeouts, 429 and 5xx. The sync loop is shared by every
instance on a key and delivers through the feature-update callbacks.
Remote-eval responses are per user and are never retried: the next
evaluation on a cache miss fetches again.
"""

import asyncio
import gc
import json
import logging
import socket
import threading
import time
import weakref
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock, patch

import pytest
from urllib3.exceptions import NewConnectionError, ReadTimeoutError

from growthbook import GrowthBook, feature_repo
from growthbook.common_types import (
    DEFAULT_FETCH_RETRY_MAX_DELAY,
    DEFAULT_MAX_FETCH_RETRIES,
    FeatureRefreshStrategy,
    Options,
    UserContext,
    fetch_retry_delay,
    is_retryable_status,
    log_fetch_retry,
)
from growthbook.growthbook import FeatureRepository
from growthbook.growthbook_client import EnhancedFeatureRepository, GrowthBookClient

HOST = "https://cdn.example.invalid"
KEY = (HOST, "k")
PAYLOAD = {"features": {"flag": {"defaultValue": "fresh"}}, "savedGroups": {}}
FAST = 0.01  # retry delay used by tests that aren't about the schedule


def has_fresh_flag(gb):
    # get_features() doesn't touch the network; get_feature_value() would run
    # the lazy per-evaluation refresh and muddy the call counts.
    feature = gb.get_features().get("flag")
    return feature is not None and feature.defaultValue == "fresh"


def wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def retry_thread(key=KEY):
    return feature_repo._fetch_retry_threads.get(key)


def join_retry_thread(key=KEY):
    # A finished worker removes its own entry, so a missing one has ended.
    thread = retry_thread(key)
    if thread is not None:
        thread.join(timeout=3)
        assert not thread.is_alive()


class FakeResponse:
    def __init__(self, status, body=b""):
        self.status = status
        self.data = body
        self.headers = {}


def ok_response():
    return FakeResponse(200, json.dumps(PAYLOAD).encode())


@pytest.fixture(autouse=True)
def clean_repo():
    feature_repo.clear_cache()
    feature_repo._etag_cache.clear()
    EnhancedFeatureRepository._instances = {}
    yield
    feature_repo.stop_fetch_retries()
    feature_repo.clear_cache()
    feature_repo._etag_cache.clear()
    EnhancedFeatureRepository._instances = {}


class Endpoint:
    """Local features endpoint answering with a scripted list of statuses;
    the last one repeats. 200 serves PAYLOAD."""

    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.hits = 0
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                endpoint.hits += 1
                status = endpoint.statuses[min(endpoint.hits, len(endpoint.statuses)) - 1]
                body = json.dumps(PAYLOAD).encode() if status == 200 else b""
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = _answer
            do_POST = _answer

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def endpoint():
    created = []

    def make(statuses):
        e = Endpoint(statuses)
        created.append(e)
        return e

    yield make
    for e in created:
        e.close()


def closed_port_url():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


# --- schedule and configuration ---------------------------------------------

def test_default_schedule_is_1_2_4_8_16_seconds():
    assert DEFAULT_MAX_FETCH_RETRIES == 5
    delays = [fetch_retry_delay(n, DEFAULT_FETCH_RETRY_MAX_DELAY) for n in range(1, 6)]
    assert delays == [1, 2, 4, 8, 16]


def test_max_delay_caps_the_schedule():
    assert [fetch_retry_delay(n, 3) for n in range(1, 6)] == [1, 2, 3, 3, 3]


def test_retry_log_line(caplog):
    with caplog.at_level(logging.WARNING, logger="growthbook"):
        log_fetch_retry(2, 5, 2.0)
    assert "Feature fetch failed. Retry attempt 2/5 in 2000ms." in caplog.messages


@pytest.mark.parametrize("kwargs", [
    {"max_fetch_retries": -1},
    {"max_fetch_retries": 1.5},
    {"max_fetch_retries": True},
    {"fetch_retry_max_delay": 0},
    {"fetch_retry_max_delay": "16"},
    {"fetch_retry_max_delay": float("nan")},
    {"fetch_retry_max_delay": float("inf")},
])
def test_invalid_retry_options_fail_at_construction(kwargs):
    with pytest.raises(ValueError):
        GrowthBook(**kwargs)
    with pytest.raises(ValueError):
        GrowthBookClient(Options(**kwargs))


def test_options_retry_fields_are_appended_after_request_timeout():
    # Options is a positional dataclass: inserted mid-list, these fields
    # shifted sticky_bucket_cache_ttl, sticky_bucket_cache_size and
    # request_timeout by two slots each.
    import dataclasses
    names = [f.name for f in dataclasses.fields(Options)]
    assert names[-3:] == ["request_timeout", "max_fetch_retries", "fetch_retry_max_delay"]
    positional = [None] * names.index("remote_eval_cache_size") + [1000, 30, 500]
    options = Options(*positional)
    assert (options.remote_eval_cache_size, options.sticky_bucket_cache_ttl,
            options.sticky_bucket_cache_size) == (1000, 30, 500)
    assert options.max_fetch_retries == DEFAULT_MAX_FETCH_RETRIES


# --- which failures are retried ---------------------------------------------

@pytest.mark.parametrize("status, retryable", [
    (400, False), (401, False), (403, False), (404, False),
    (429, True), (500, True), (502, True), (503, True),
])
def test_status_classification(status, retryable):
    assert is_retryable_status(status) is retryable
    with patch.object(feature_repo, "_get", return_value=FakeResponse(status)):
        assert feature_repo.load_features(HOST, "k") is None
    assert FeatureRepository._last_fetch_failure_retryable() is retryable


@pytest.mark.parametrize("error", [
    NewConnectionError(None, "connection refused"),
    ReadTimeoutError(None, "/api/features/k", "read timed out"),
    ConnectionResetError("reset"),
])
def test_network_errors_are_retryable(error):
    with patch.object(feature_repo, "_get", side_effect=error):
        assert feature_repo.load_features(HOST, "k") is None
    assert FeatureRepository._last_fetch_failure_retryable() is True


def test_an_unusable_body_is_not_retryable():
    with patch.object(feature_repo, "_get", return_value=FakeResponse(200, b"<html>")):
        assert feature_repo.load_features(HOST, "k") is None
    assert FeatureRepository._last_fetch_failure_retryable() is False


def test_each_load_records_its_own_failure_kind():
    with patch.object(feature_repo, "_get", return_value=FakeResponse(404)):
        feature_repo.load_features(HOST, "k")
    with patch.object(feature_repo, "_get", side_effect=OSError("down")):
        feature_repo.load_features(HOST, "k")
    assert FeatureRepository._last_fetch_failure_retryable() is True


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_permanent_4xx_is_not_retried(status, caplog):
    with caplog.at_level(logging.WARNING, logger="growthbook"), \
         patch.object(feature_repo, "_get", return_value=FakeResponse(status)) as get:
        gb = GrowthBook(api_host=HOST, client_key="k")
        gb.load_features()
    assert get.call_count == 1
    assert retry_thread() is None
    assert not any("Retry attempt" in m for m in caplog.messages)
    gb.destroy()


@pytest.mark.parametrize("status", [429, 500, 503])
def test_429_and_5xx_are_retried(status):
    responses = iter([FakeResponse(status), ok_response()])
    with patch.object(feature_repo, "_get", side_effect=lambda *a, **k: next(responses)), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = GrowthBook(api_host=HOST, client_key="k")
        gb.load_features()
        assert wait_until(lambda: has_fresh_flag(gb))
    gb.destroy()


def test_a_permanent_failure_during_retries_stops_them(caplog):
    responses = iter([FakeResponse(503), FakeResponse(503), FakeResponse(404)])
    with caplog.at_level(logging.WARNING, logger="growthbook"), \
         patch.object(feature_repo, "_get", side_effect=lambda *a, **k: next(responses)) as get, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = GrowthBook(api_host=HOST, client_key="k")
        gb.load_features()
        join_retry_thread()
    assert get.call_count == 3
    assert any("not retrying" in m for m in caplog.messages)
    assert not any("failed after" in m for m in caplog.messages)
    gb.destroy()


# --- sync GrowthBook --------------------------------------------------------

def make_gb(**kwargs):
    return GrowthBook(api_host=HOST, client_key="k", **kwargs)


def test_failed_load_returns_at_once_and_retries_in_background():
    results = iter([None, None, PAYLOAD])
    with patch.object(feature_repo, "_fetch_features", side_effect=lambda *a, **k: next(results)) as fetch, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb()
        started = time.monotonic()
        gb.load_features()
        assert time.monotonic() - started < 0.5
        assert gb.get_features() == {}

        assert wait_until(lambda: has_fresh_flag(gb))
        join_retry_thread()
    assert fetch.call_count == 3
    gb.destroy()


def test_retries_stop_after_max_attempts(caplog):
    with caplog.at_level(logging.WARNING, logger="growthbook"), \
         patch.object(feature_repo, "_fetch_features", return_value=None) as fetch, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb(max_fetch_retries=3)
        gb.load_features()
        join_retry_thread()

    assert fetch.call_count == 1 + 3
    retry_lines = [m for m in caplog.messages if "Retry attempt" in m]
    assert [m.split("Retry attempt ")[1].split(" ")[0] for m in retry_lines] == ["1/3", "2/3", "3/3"]
    assert any("failed after 3 retries" in m for m in caplog.messages)
    gb.destroy()


def test_zero_retries_disables_retrying():
    with patch.object(feature_repo, "_fetch_features", return_value=None) as fetch:
        gb = make_gb(max_fetch_retries=0)
        gb.load_features()
    assert retry_thread() is None
    assert fetch.call_count == 1
    gb.destroy()


def test_instances_on_one_key_share_one_retry_loop():
    # Per instance, an outage multiplied load by the number of instances (one
    # per request is a common server pattern).
    gate = threading.Event()

    def fetch(*args, **kwargs):
        if threading.current_thread().name == "growthbook-fetch-retry":
            gate.wait(2)
            return PAYLOAD
        return None

    with patch.object(feature_repo, "_fetch_features", side_effect=fetch) as fetch_mock, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        instances = [make_gb() for _ in range(20)]
        for gb in instances:
            gb.load_features()
        loops = [t for t in threading.enumerate() if t.name == "growthbook-fetch-retry"]
        assert len(loops) == 1
        gate.set()
        # The loop's one success reaches every instance through the
        # feature-update callbacks.
        assert wait_until(lambda: all(has_fresh_flag(gb) for gb in instances))
        join_retry_thread()
    assert fetch_mock.call_count == 20 + 1
    for gb in instances:
        gb.destroy()


def test_different_keys_get_their_own_loops():
    with patch.object(feature_repo, "_fetch_features", return_value=None), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=5):
        a = GrowthBook(api_host=HOST, client_key="a")
        b = GrowthBook(api_host=HOST, client_key="b")
        a.load_features()
        b.load_features()
        assert retry_thread((HOST, "a")) is not retry_thread((HOST, "b"))
        assert retry_thread((HOST, "a")).is_alive() and retry_thread((HOST, "b")).is_alive()
        a.destroy()
        b.destroy()


def test_a_destroyed_instance_neither_receives_nor_starts_retries():
    gate = threading.Event()

    def fetch(*args, **kwargs):
        if threading.current_thread().name == "growthbook-fetch-retry":
            gate.wait(2)
            return PAYLOAD
        return None

    with patch.object(feature_repo, "_fetch_features", side_effect=fetch), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        destroyed, alive = make_gb(), make_gb()
        destroyed.load_features()
        destroyed.destroy()
        alive.load_features()
        gate.set()
        assert wait_until(lambda: has_fresh_flag(alive))
        join_retry_thread()
    assert destroyed.get_features() == {}

    with patch.object(feature_repo, "_fetch_features", return_value=None):
        destroyed.load_features()
    assert retry_thread() is None
    alive.destroy()


def test_a_destroyed_instance_ignores_an_update_already_dispatched():
    # The loop snapshots the callbacks before calling them, so destroy() can
    # remove one after the snapshot; the instance used to ingest the payload
    # anyway and get its features back after cleanup.
    gb = make_gb()
    callback = gb._on_feature_update
    gb.destroy()
    callback(PAYLOAD)
    assert gb.get_features() == {}


def test_a_finished_loop_is_forgotten():
    # Finished workers stayed in _fetch_retry_threads until
    # stop_fetch_retries(), one per key that ever failed.
    with patch.object(feature_repo, "_fetch_features", return_value=None), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb(max_fetch_retries=1)
        gb.load_features()
        join_retry_thread()
    assert KEY not in feature_repo._fetch_retry_threads
    gb.destroy()


def test_the_loop_stops_once_every_instance_is_destroyed():
    with patch.object(feature_repo, "_fetch_features", return_value=None) as fetch, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=0.2):
        gb = make_gb()
        gb.load_features()
        gb.destroy()
        join_retry_thread()
    assert fetch.call_count == 1


def test_instances_on_other_keys_dont_keep_the_loop_going():
    # The loop only serves its own key: a live instance elsewhere used to
    # keep it retrying after every instance on the key was destroyed.
    with patch.object(feature_repo, "_fetch_features", return_value=None) as fetch, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=0.2):
        elsewhere = GrowthBook(api_host=HOST, client_key="elsewhere")
        gb = make_gb()
        gb.load_features()
        gb.destroy()
        join_retry_thread()
    assert fetch.call_count == 1
    elsewhere.destroy()


def test_a_retry_success_reaches_only_instances_on_its_key():
    # load_features notified every connection in the process, so a retry
    # success for one key replaced other keys' flags with its payload.
    other_payload = {"features": {"flag": {"defaultValue": "other"}}, "savedGroups": {}}

    def fetch(api_host, client_key, decryption_key=""):
        if client_key == "other":
            return other_payload
        if threading.current_thread().name == "growthbook-fetch-retry":
            return PAYLOAD
        return None

    with patch.object(feature_repo, "_fetch_features", side_effect=fetch), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        other = GrowthBook(api_host=HOST, client_key="other")
        other.load_features()
        gb = make_gb()
        gb.load_features()
        assert wait_until(lambda: has_fresh_flag(gb))
        join_retry_thread()

    assert other.get_features()["flag"].defaultValue == "other"
    gb.destroy()
    other.destroy()


def test_the_loop_does_not_keep_a_destroyed_instance_alive():
    with patch.object(feature_repo, "_fetch_features", return_value=None), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=5):
        other = make_gb()  # keeps the loop going
        gb = make_gb()
        gb.load_features()
        ref = weakref.ref(gb)
        gb.destroy()
        del gb
        gc.collect()
        assert retry_thread().is_alive()
        assert ref() is None
        other.destroy()


def test_retries_use_the_scheduling_instances_timeouts():
    seen = []

    def fetch(*args, **kwargs):
        seen.append(feature_repo._timeouts())
        return None

    with patch.object(feature_repo, "_fetch_features", side_effect=fetch), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb(request_timeout=7, max_fetch_retries=2)
        gb.load_features()
        join_retry_thread()
    assert seen == [(7, 7)] * 3
    gb.destroy()


def test_lazy_refresh_on_evaluation_does_not_start_retries():
    # Every evaluation without SSE/SWR already re-fetches on a cache miss, so
    # a background loop there would only duplicate it.
    with patch.object(feature_repo, "_fetch_features", return_value=None) as fetch:
        gb = make_gb()
        gb.get_feature_value("flag", "fallback")
        gb.get_feature_value("flag", "fallback")
    assert fetch.call_count == 2
    assert retry_thread() is None
    gb.destroy()


def test_remote_eval_is_not_retried_in_the_background():
    # Responses are per user: the next evaluation on a cache miss fetches
    # again, and a loop per user would multiply load during an outage.
    with patch.object(feature_repo, "_fetch_and_decode_post", return_value=None) as post, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = GrowthBook(
            api_host="https://proxy.example.test", client_key="k",
            remote_eval=True, attributes={"id": "1"},
        )
        gb.load_features()
        time.sleep(0.1)
    assert feature_repo._fetch_retry_threads == {}
    assert post.call_count == 2  # constructor + explicit load, nothing more
    gb.destroy()


def test_end_to_end_against_an_endpoint_that_recovers(endpoint):
    server = endpoint([500, 200])
    with patch("growthbook.growthbook.fetch_retry_delay", return_value=0.1):
        gb = GrowthBook(api_host=server.url, client_key="k")
        gb.load_features()
        assert gb.get_features() == {}
        assert wait_until(lambda: has_fresh_flag(gb))
    assert server.hits == 2
    gb.destroy()


def test_end_to_end_a_revoked_key_is_requested_once(endpoint):
    server = endpoint([401])
    with patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = GrowthBook(api_host=server.url, client_key="k")
        gb.load_features()
        time.sleep(0.2)
    assert server.hits == 1
    gb.destroy()


# --- async GrowthBookClient --------------------------------------------------

def client_options(**kwargs):
    kwargs.setdefault("api_host", "https://test.growthbook.io")
    return Options(
        client_key="k",
        refresh_strategy=FeatureRefreshStrategy.STALE_WHILE_REVALIDATE,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_async_initialize_failure_retries_in_background():
    load = AsyncMock(side_effect=[None, None, PAYLOAD])
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch.object(EnhancedFeatureRepository, "start_feature_refresh", new_callable=AsyncMock) as start, \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(client_options())
        assert await client.initialize() is False
        await asyncio.wait_for(client._init_retry_task, timeout=2)

        user = UserContext(attributes={"id": "1"})
        assert await client.get_feature_value("flag", "fallback", user) == "fresh"
        # A late success starts refreshing exactly like a successful initialize().
        start.assert_awaited_once()
        assert load.await_count == 3
        assert load.await_args.kwargs["force_refresh"] is True
        await client.close()


@pytest.mark.asyncio
async def test_async_retries_stop_after_max_attempts():
    load = AsyncMock(return_value=None)
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(client_options(max_fetch_retries=2))
        assert await client.initialize() is False
        await asyncio.wait_for(client._init_retry_task, timeout=2)
        assert load.await_count == 1 + 2
        await client.close()


@pytest.mark.asyncio
async def test_a_successful_second_initialize_cancels_the_pending_retry():
    # The first call's retry kept making forced requests after a later
    # initialize() had succeeded.
    load = AsyncMock(side_effect=[None, PAYLOAD])
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch.object(EnhancedFeatureRepository, "start_feature_refresh", new_callable=AsyncMock), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=30):
        client = GrowthBookClient(client_options())
        assert await client.initialize() is False
        retry = client._init_retry_task
        assert retry is not None and not retry.done()

        assert await client.initialize() is True

        assert retry.cancelled()
        assert client._init_retry_task is None
        await client.close()


@pytest.mark.asyncio
async def test_async_close_cancels_a_pending_retry():
    with patch.object(EnhancedFeatureRepository, "load_features_async", AsyncMock(return_value=None)), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=30):
        client = GrowthBookClient(client_options())
        await client.initialize()
        task = client._init_retry_task
        await asyncio.wait_for(client.close(), timeout=2)
        assert task.cancelled()


@pytest.mark.asyncio
async def test_async_initialize_does_not_retry_a_revoked_key(endpoint):
    server = endpoint([401])
    with patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(client_options(api_host=server.url))
        assert await client.initialize() is False
        assert client._init_retry_task is None
        await client.close()
    assert server.hits == 1


@pytest.mark.asyncio
async def test_async_retries_stop_on_a_permanent_failure(endpoint):
    server = endpoint([503, 404])
    with patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(client_options(api_host=server.url))
        assert await client.initialize() is False
        await asyncio.wait_for(client._init_retry_task, timeout=2)
        await client.close()
    assert server.hits == 2


@pytest.mark.asyncio
async def test_async_connection_refused_is_retried():
    load = EnhancedFeatureRepository.load_features_async
    with patch.object(EnhancedFeatureRepository, "load_features_async", autospec=True,
                      side_effect=load) as spy, \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(client_options(api_host=closed_port_url(), max_fetch_retries=1))
        assert await client.initialize() is False
        assert client._init_retry_task is not None
        await asyncio.wait_for(client._init_retry_task, timeout=5)
        assert spy.await_count == 2
        await client.close()


@pytest.mark.asyncio
async def test_async_initialize_exception_is_not_retried():
    load = AsyncMock(side_effect=ValueError("Must specify decryption_key"))
    with patch.object(EnhancedFeatureRepository, "load_features_async", load):
        client = GrowthBookClient(client_options())
        assert await client.initialize() is False
        assert client._init_retry_task is None
        await client.close()


@pytest.mark.asyncio
async def test_preload_remote_eval_makes_one_attempt():
    # Retrying in place added the whole backoff schedule (~43s with the
    # default timeout) to every request that preloads during an outage.
    fetch = AsyncMock(return_value=None)
    with patch.object(EnhancedFeatureRepository, "fetch_remote_eval", fetch), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=5):
        client = GrowthBookClient(Options(
            api_host="https://proxy.example.test", client_key="k",
            remote_eval=True, refresh_strategy=None,
        ))
        started = time.monotonic()
        await client.preload_remote_eval(UserContext(attributes={"id": "1"}))
        assert time.monotonic() - started < 1
        assert fetch.await_count == 1
        await client.close()


@pytest.mark.asyncio
async def test_refresh_features_forces_a_request_and_applies_it():
    load = AsyncMock(side_effect=[
        {"features": {"flag": {"defaultValue": "old"}}},
        {"features": {"flag": {"defaultValue": "new"}}},
    ])
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch.object(EnhancedFeatureRepository, "start_feature_refresh", new_callable=AsyncMock):
        client = GrowthBookClient(client_options())
        assert await client.initialize() is True
        assert await client.refresh_features() is True

        user = UserContext(attributes={"id": "1"})
        assert await client.get_feature_value("flag", None, user) == "new"
        assert load.await_args.kwargs["force_refresh"] is True
        await client.close()


@pytest.mark.asyncio
async def test_refresh_features_without_force_may_use_the_cache():
    load = AsyncMock(return_value=PAYLOAD)
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch.object(EnhancedFeatureRepository, "start_feature_refresh", new_callable=AsyncMock):
        client = GrowthBookClient(client_options())
        assert await client.refresh_features(force_refresh=False) is True
        assert load.await_args.kwargs["force_refresh"] is False
        await client.close()


@pytest.mark.asyncio
async def test_refresh_features_in_remote_eval_mode_drops_cached_responses():
    with patch.object(EnhancedFeatureRepository, "flush_remote_eval_cache") as flush:
        client = GrowthBookClient(Options(
            api_host="https://proxy.example.test", client_key="k",
            remote_eval=True, refresh_strategy=None,
        ))
        assert await client.refresh_features() is True
        flush.assert_called_once()
        # Without force there's nothing to apply in remote-eval mode.
        assert await client.refresh_features(force_refresh=False) is False
        flush.assert_called_once()
        await client.close()


@pytest.mark.asyncio
async def test_refresh_features_after_a_failed_initialize_completes_it():
    # It used to apply the features but never register the update callback
    # or start background refresh, so the client stayed half initialized.
    load = AsyncMock(side_effect=[None, PAYLOAD])
    with patch.object(EnhancedFeatureRepository, "load_features_async", load), \
         patch.object(EnhancedFeatureRepository, "start_feature_refresh", new_callable=AsyncMock) as start, \
         patch.object(EnhancedFeatureRepository, "add_callback") as add_callback, \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=30):
        client = GrowthBookClient(client_options())
        assert await client.initialize() is False
        retry = client._init_retry_task
        assert retry is not None and not retry.done()

        assert await client.refresh_features() is True

        assert retry.cancelled()
        start.assert_awaited_once()
        add_callback.assert_called_once()
        user = UserContext(attributes={"id": "1"})
        assert await client.get_feature_value("flag", None, user) == "fresh"

        # A second refresh only applies features.
        load.side_effect = None
        load.return_value = PAYLOAD
        assert await client.refresh_features() is True
        start.assert_awaited_once()
        await client.close()
