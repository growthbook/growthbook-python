"""GrowthBookClient recovers when the initial feature load fails.

initialize() used to return before registering the update callback and
starting the refresh loop, so a failed first fetch left the client
uninitialized for the life of the process.
"""
import asyncio
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import pytest
import pytest_asyncio

from growthbook.common_types import Options
from growthbook.growthbook_client import (
    EnhancedFeatureRepository,
    FeatureRefreshStrategy,
    GrowthBookClient,
    UserContext,
)

FEATURES = {"features": {"test-feature": {"defaultValue": True}}, "savedGroups": {}}
LOAD = "growthbook.growthbook_client.EnhancedFeatureRepository.load_features_async"


@pytest_asyncio.fixture(autouse=True)
async def cleanup_singleton():
    yield
    EnhancedFeatureRepository._instances = {}
    await asyncio.sleep(0)


def make_options(strategy: FeatureRefreshStrategy) -> Options:
    return Options(
        api_host="https://test.growthbook.io",
        client_key="test_key",
        refresh_strategy=strategy,
    )


def scripted_load(results: List[Any]) -> Callable[..., Any]:
    """Return each item in turn (raising exceptions); repeat the last one."""
    calls = {"n": 0}

    async def load(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
        item = results[min(calls["n"], len(results) - 1)]
        calls["n"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    return load


async def wait_until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [None, Exception("Network error")], ids=["empty", "raises"])
async def test_http_refresh_recovers_after_failed_initial_load(first):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.STALE_WHILE_REVALIDATE))
    with patch(LOAD, side_effect=scripted_load([first, FEATURES])):
        try:
            assert await client.initialize() is False

            await wait_until(lambda: client._global_context is not None)
            assert await client.is_on("test-feature", UserContext(attributes={})) is True
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_eval_raises_until_features_arrive():
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.STALE_WHILE_REVALIDATE))
    with patch(LOAD, side_effect=scripted_load([None])):
        try:
            assert await client.initialize() is False
            with pytest.raises(RuntimeError, match="not properly initialized"):
                await client.is_on("test-feature", UserContext(attributes={}))
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_repeated_initialize_after_failure_does_not_duplicate_refresh():
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.STALE_WHILE_REVALIDATE))
    repo = client._features_repository
    assert repo is not None
    with patch(LOAD, side_effect=scripted_load([None])):
        try:
            assert await client.initialize() is False
            task = repo._refresh_task
            assert task is not None

            assert await client.initialize() is False
            assert repo._refresh_task is task
            assert repo._callbacks.count(client._feature_update_callback) == 1
        finally:
            await client.close()


@pytest.fixture
def sse_patches():
    with patch(
        "growthbook.growthbook_client.EnhancedFeatureRepository.startAutoRefresh"
    ), patch(
        "growthbook.growthbook_client.EnhancedFeatureRepository.stopAutoRefresh"
    ), patch(
        "growthbook.growthbook_client.BackoffStrategy.next_delay", return_value=0.01
    ):
        yield


@pytest.mark.asyncio
async def test_sse_retries_initial_load_until_it_succeeds(sse_patches):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS))
    repo = client._features_repository
    assert repo is not None
    load = scripted_load([None, Exception("Network error"), None, FEATURES])
    with patch(LOAD, side_effect=load):
        try:
            assert await client.initialize() is False

            await wait_until(lambda: client._global_context is not None)
            assert await client.is_on("test-feature", UserContext(attributes={})) is True
            task = repo._initial_load_task
            assert task is not None
            await wait_until(task.done)
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_sse_event_stops_initial_load_retry(sse_patches):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS))
    repo = client._features_repository
    assert repo is not None
    with patch(LOAD, side_effect=scripted_load([None])) as mock_load:
        try:
            assert await client.initialize() is False

            await repo._handle_sse_event({"type": "features", "data": FEATURES})
            task = repo._initial_load_task
            assert task is not None
            await wait_until(task.done)
            calls = mock_load.call_count
            await asyncio.sleep(0.05)
            assert mock_load.call_count == calls
            assert await client.is_on("test-feature", UserContext(attributes={})) is True
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_sse_retry_not_skipped_by_payload_of_closed_client(sse_patches):
    # Both clients share one repository (same api_host and client_key). A
    # payload that reached it for a client that has since closed must not end
    # B's retry.
    options = make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS)
    client_a = GrowthBookClient(options)
    client_b = GrowthBookClient(options)
    repo = client_a._features_repository
    assert repo is not None and client_b._features_repository is repo
    with patch(LOAD, side_effect=scripted_load([FEATURES, None, FEATURES])):
        try:
            assert await client_a.initialize() is True
            await repo._handle_sse_event({"type": "features", "data": FEATURES})
            await client_a.close()

            assert await client_b.initialize() is False
            await wait_until(lambda: client_b._global_context is not None)
            assert await client_b.is_on("test-feature", UserContext(attributes={})) is True
        finally:
            await client_b.close()


@pytest.mark.asyncio
async def test_late_client_takes_payload_from_shared_repo(sse_patches):
    # A is open and its repository already has features; B's own load fails.
    options = make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS)
    client_a = GrowthBookClient(options)
    client_b = GrowthBookClient(options)
    repo = client_a._features_repository
    assert repo is not None
    with patch(LOAD, side_effect=scripted_load([FEATURES, None])):
        try:
            assert await client_a.initialize() is True
            await repo._handle_sse_event({"type": "features", "data": FEATURES})

            assert await client_b.initialize() is True
            assert await client_b.is_on("test-feature", UserContext(attributes={})) is True
            assert repo._initial_load_task is None
        finally:
            await client_b.close()
            await client_a.close()


@pytest.mark.asyncio
async def test_sse_update_during_pending_initial_load_reaches_late_client(sse_patches):
    # A failed first and has a retry running. While B's initial load is in
    # flight, an SSE payload arrives: only A is registered, so only A gets it.
    # B's load then fails; B must still end up with features.
    options = make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS)
    client_a = GrowthBookClient(options)
    client_b = GrowthBookClient(options)
    repo = client_a._features_repository
    assert repo is not None and client_b._features_repository is repo

    b_load_started = asyncio.Event()
    release_b_load = asyncio.Event()
    calls = {"n": 0}

    async def load(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
        calls["n"] += 1
        if calls["n"] == 2:  # B's initial load
            b_load_started.set()
            await release_b_load.wait()
        return None  # the API stays down for direct fetches

    with patch(LOAD, side_effect=load), patch(
        "growthbook.growthbook_client.BackoffStrategy.next_delay", return_value=0.05
    ):
        try:
            assert await client_a.initialize() is False
            b_init = asyncio.create_task(client_b.initialize())
            await b_load_started.wait()

            await repo._handle_sse_event({"type": "features", "data": FEATURES})
            assert client_a._global_context is not None
            release_b_load.set()
            await b_init

            await wait_until(lambda: client_b._global_context is not None)
            assert await client_b.is_on("test-feature", UserContext(attributes={})) is True
        finally:
            await client_b.close()
            await client_a.close()


def test_backoff_delay_stays_capped_after_many_attempts():
    from growthbook.growthbook_client import BackoffStrategy

    backoff = BackoffStrategy(initial_delay=1.0, max_delay=60.0, jitter=0.1)
    for _ in range(5000):  # 2.0 ** 1024 used to raise OverflowError
        delay = backoff.next_delay()
    assert 1.0 <= delay <= 66.0


@pytest.mark.asyncio
async def test_sse_retry_survives_failing_feature_update(sse_patches):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS))
    malformed = {"features": [1]}  # FeatureCache.update raises on a non-mapping
    with patch(LOAD, side_effect=scripted_load([None, malformed, FEATURES])):
        try:
            assert await client.initialize() is False

            await wait_until(lambda: client._global_context is not None)
            assert await client.is_on("test-feature", UserContext(attributes={})) is True
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_close_cancels_initial_load_retry(sse_patches):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS))
    repo = client._features_repository
    assert repo is not None
    with patch(LOAD, side_effect=scripted_load([None])):
        assert await client.initialize() is False
        task = repo._initial_load_task
        assert task is not None and not task.done()

        await client.close()
        assert task.cancelled()
        assert repo._initial_load_task is None


@pytest.mark.asyncio
async def test_successful_initial_load_does_not_start_retry(sse_patches):
    client = GrowthBookClient(make_options(FeatureRefreshStrategy.SERVER_SENT_EVENTS))
    repo = client._features_repository
    assert repo is not None
    with patch(LOAD, side_effect=scripted_load([FEATURES])):
        try:
            assert await client.initialize() is True
            assert repo._initial_load_task is None
        finally:
            await client.close()
