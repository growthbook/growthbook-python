#!/usr/bin/env python
"""Bounded exponential retry of a failed feature fetch.

The failed call itself returns at once with the best available features;
retries run in the background (sync thread / asyncio task), so they never
extend startup. Remote-eval preloads retry in place, because their response
is per user and a background retry would have nowhere to deliver it.
"""

import asyncio
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import AsyncMock, patch

import pytest

from growthbook import GrowthBook, feature_repo
from growthbook.common_types import (
    DEFAULT_FETCH_RETRY_MAX_DELAY,
    DEFAULT_MAX_FETCH_RETRIES,
    FeatureRefreshStrategy,
    Options,
    UserContext,
    fetch_retry_delay,
    log_fetch_retry,
)
from growthbook.growthbook_client import EnhancedFeatureRepository, GrowthBookClient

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


@pytest.fixture(autouse=True)
def clean_repo():
    feature_repo.clear_cache()
    EnhancedFeatureRepository._instances = {}
    yield
    feature_repo.clear_cache()
    EnhancedFeatureRepository._instances = {}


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
])
def test_invalid_retry_options_fail_at_construction(kwargs):
    with pytest.raises(ValueError):
        GrowthBook(**kwargs)
    with pytest.raises(ValueError):
        GrowthBookClient(Options(**kwargs))


# --- sync GrowthBook --------------------------------------------------------

def make_gb(**kwargs):
    return GrowthBook(api_host="https://cdn.example.invalid", client_key="k", **kwargs)


def test_failed_load_returns_at_once_and_retries_in_background():
    calls = []
    results = iter([None, None, PAYLOAD])

    def fake_load(*args, **kwargs):
        calls.append(kwargs.get("force_refresh"))
        return next(results)

    with patch.object(feature_repo, "load_features", side_effect=fake_load), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb()
        started = time.monotonic()
        gb.load_features()
        assert time.monotonic() - started < 0.5
        assert gb.get_features() == {}

        assert wait_until(lambda: has_fresh_flag(gb))
        gb._fetch_retry_thread.join(timeout=2)
    assert len(calls) == 3
    gb.destroy()


def test_retries_stop_after_max_attempts(caplog):
    calls = []

    def fake_load(*args, **kwargs):
        calls.append(1)
        return None

    with caplog.at_level(logging.WARNING, logger="growthbook"), \
         patch.object(feature_repo, "load_features", side_effect=fake_load), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=FAST):
        gb = make_gb(max_fetch_retries=3)
        gb.load_features()
        gb._fetch_retry_thread.join(timeout=2)
        assert not gb._fetch_retry_thread.is_alive()

    assert len(calls) == 1 + 3
    retry_lines = [m for m in caplog.messages if "Retry attempt" in m]
    assert [m.split("Retry attempt ")[1].split(" ")[0] for m in retry_lines] == ["1/3", "2/3", "3/3"]
    assert any("failed after 3 retries" in m for m in caplog.messages)
    gb.destroy()


def test_zero_retries_disables_retrying():
    with patch.object(feature_repo, "load_features", return_value=None) as load:
        gb = make_gb(max_fetch_retries=0)
        gb.load_features()
    assert gb._fetch_retry_thread is None
    assert load.call_count == 1
    gb.destroy()


def test_only_one_retry_loop_at_a_time():
    with patch.object(feature_repo, "load_features", return_value=None), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=5):
        gb = make_gb()
        gb.load_features()
        first = gb._fetch_retry_thread
        gb.load_features()
        assert gb._fetch_retry_thread is first
        gb.destroy()
        first.join(timeout=2)


def test_destroy_stops_a_pending_retry():
    with patch.object(feature_repo, "load_features", return_value=None) as load, \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=5):
        gb = make_gb()
        gb.load_features()
        thread = gb._fetch_retry_thread
        gb.destroy()
        thread.join(timeout=2)
        assert not thread.is_alive()
        # No new loop on a destroyed instance.
        gb.load_features()
        assert gb._fetch_retry_thread is thread
    assert load.call_count == 2


def test_lazy_refresh_on_evaluation_does_not_start_retries():
    # Every evaluation without SSE/SWR already re-fetches on a cache miss, so
    # a background loop there would only duplicate it.
    with patch.object(feature_repo, "load_features", return_value=None) as load:
        gb = make_gb()
        gb.get_feature_value("flag", "fallback")
        gb.get_feature_value("flag", "fallback")
    assert load.call_count == 2
    assert gb._fetch_retry_thread is None
    gb.destroy()


def test_remote_eval_retries_with_a_fresh_payload():
    payloads = []
    results = iter([None, PAYLOAD])

    def fake_load(*args, **kwargs):
        payloads.append(kwargs["payload"]["attributes"]["id"])
        return next(results)

    with patch.object(feature_repo, "load_features", side_effect=fake_load), \
         patch("growthbook.growthbook.fetch_retry_delay", return_value=0.2):
        gb = GrowthBook(
            api_host="https://cdn.example.invalid", client_key="k",
            remote_eval=True, attributes={"id": "before"},
        )
        # Attributes changed while the retry was pending: it sends the new ones.
        gb._attributes["id"] = "after"
        assert wait_until(lambda: has_fresh_flag(gb))
    assert payloads == ["before", "after"]
    gb.destroy()


def test_end_to_end_against_an_endpoint_that_recovers():
    state = {"up": False, "hits": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            if not state["up"]:
                self.send_response(500)
                self.end_headers()
                return
            body = b'{"features": {"flag": {"defaultValue": "fresh"}}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with patch("growthbook.growthbook.fetch_retry_delay", return_value=0.1):
            gb = GrowthBook(api_host=f"http://127.0.0.1:{server.server_port}", client_key="k")
            gb.load_features()
            assert gb.get_features() == {}
            state["up"] = True
            assert wait_until(lambda: has_fresh_flag(gb))
        assert state["hits"] == 2
        gb.destroy()
    finally:
        server.shutdown()


# --- async GrowthBookClient --------------------------------------------------

def client_options(**kwargs):
    return Options(
        api_host="https://test.growthbook.io",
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
async def test_async_close_cancels_a_pending_retry():
    with patch.object(EnhancedFeatureRepository, "load_features_async", AsyncMock(return_value=None)), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=30):
        client = GrowthBookClient(client_options())
        await client.initialize()
        task = client._init_retry_task
        await asyncio.wait_for(client.close(), timeout=2)
        assert task.cancelled()


@pytest.mark.asyncio
async def test_preload_remote_eval_retries_in_place():
    fetch = AsyncMock(side_effect=[None, None, PAYLOAD])
    with patch.object(EnhancedFeatureRepository, "fetch_remote_eval", fetch), \
         patch("growthbook.growthbook_client.fetch_retry_delay", return_value=FAST):
        client = GrowthBookClient(Options(
            api_host="https://proxy.example.test", client_key="k",
            remote_eval=True, refresh_strategy=None,
        ))
        await client.preload_remote_eval(UserContext(attributes={"id": "1"}))
        assert fetch.await_count == 3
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
    with patch.object(EnhancedFeatureRepository, "load_features_async", load):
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
        await client.close()
