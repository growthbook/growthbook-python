#!/usr/bin/env python
"""Concurrency regressions for the feature repository.

Each test here fails on the unsynchronized version of the code: the shared
cache dict, the shared callback list, and the un-coalesced fetch path all
misbehave only under real concurrency, so they need real threads/tasks rather
than mocks of them.
"""

import asyncio
import json
import threading
from unittest.mock import patch

import pytest

from growthbook import FeatureRepository


FEATURES = {"features": {"flag": {"defaultValue": True}}}


class SlowHttpResp:
    """Response that takes long enough to fetch for every waiting thread to
    pile up on a cold cache — that's the stampede being tested."""

    def __init__(self, delay: float = 0.05) -> None:
        self.status = 200
        self.data = json.dumps(FEATURES).encode("utf-8")
        self.headers = {}
        self._delay = delay


def test_cache_miss_stampede_is_coalesced_sync():
    repo = FeatureRepository()
    calls = []

    def slow_get(url, headers=None):
        calls.append(url)
        threading.Event().wait(0.05)
        return SlowHttpResp()

    results = []

    def worker():
        results.append(repo.load_features("https://cdn.growthbook.io", "sdk-abc123"))

    with patch.object(repo, "_get", side_effect=slow_get):
        # daemon: a regression that leaves a worker blocked must fail the
        # test, not keep the test process from exiting
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    # One fetch alone doesn't prove the waiters returned: check every worker.
    assert not any(t.is_alive() for t in threads), "a worker is still blocked"
    assert results == [FEATURES] * 10
    # Without per-key coalescing every thread misses the cold cache and fetches.
    assert len(calls) == 1
    repo.clear_cache()


@pytest.mark.asyncio
async def test_cache_miss_stampede_is_coalesced_async():
    repo = FeatureRepository()
    calls = []

    async def slow_fetch(api_host, client_key):
        calls.append(client_key)
        await asyncio.sleep(0.05)
        return dict(FEATURES)

    with patch.object(repo, "_fetch_and_decode_async", side_effect=slow_fetch):
        results = await asyncio.wait_for(asyncio.gather(*[
            repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123")
            for _ in range(10)
        ]), timeout=10)

    assert results == [FEATURES] * 10
    assert len(calls) == 1
    repo.clear_cache()


def test_callbacks_can_be_mutated_during_notification():
    """A callback that unregisters itself must not corrupt the iteration —
    notification iterates a snapshot, not the live list."""
    repo = FeatureRepository()
    seen = []

    def self_removing(data):
        seen.append("self_removing")
        repo.remove_feature_update_callback(self_removing)

    def other(data):
        seen.append("other")

    repo.add_feature_update_callback(self_removing)
    repo.add_feature_update_callback(other)

    repo._notify_feature_update_callbacks(dict(FEATURES))
    assert seen == ["self_removing", "other"]

    # The self-removing one is gone; the other still fires.
    seen.clear()
    repo._notify_feature_update_callbacks(dict(FEATURES))
    assert seen == ["other"]

    repo.remove_feature_update_callback(other)


def test_async_lock_map_does_not_leak_across_event_loops():
    """Each asyncio.run() used to leave a lock — and the closed loop it kept a
    reference to — in the map, since the key carries a loop id and entries were
    never removed. An app driving async code per request grew without bound."""
    repo = FeatureRepository()

    async def fetch(api_host, client_key):
        return dict(FEATURES)

    with patch.object(repo, "_fetch_and_decode_async", side_effect=fetch):
        for _ in range(25):
            asyncio.run(
                repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123")
            )
            repo.clear_cache()  # force a real fetch (and so a lock) every run

    assert repo._async_key_locks == {}, (
        f"leaked {len(repo._async_key_locks)} lock entries"
    )
    repo.clear_cache()


@pytest.mark.asyncio
async def test_async_lock_entry_survives_while_waiters_remain():
    """Refcounting, not just delete-after-use: an entry must outlive the first
    holder while others are still queued on it, or they'd coalesce onto
    different locks and both fetch."""
    repo = FeatureRepository()
    calls = []
    release = asyncio.Event()

    async def slow_fetch(api_host, client_key):
        calls.append(1)
        await release.wait()
        return dict(FEATURES)

    with patch.object(repo, "_fetch_and_decode_async", side_effect=slow_fetch):
        waiters = [
            asyncio.create_task(
                repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123")
            )
            for _ in range(4)
        ]
        await asyncio.sleep(0.05)  # let them all queue on the same key
        assert len(repo._async_key_locks) == 1
        release.set()
        await asyncio.gather(*waiters)

    assert len(calls) == 1          # still coalesced
    assert repo._async_key_locks == {}   # and cleaned up afterwards
    repo.clear_cache()


@pytest.mark.parametrize("force_refresh", [True, False])
def test_feature_update_callback_may_load_the_same_key(mocker, force_refresh):
    """Callbacks are user code and used to run while the per-key lock was
    held, so one that fetched the same key again deadlocked."""
    repo = FeatureRepository()
    seen = []

    def callback(data):
        if len(seen) == 0:
            seen.append("outer")
            # Re-entering for the same key on this thread.
            repo.clear_cache()
            repo.load_features("https://cdn.growthbook.io", "sdk-abc123", force_refresh=force_refresh)
        else:
            seen.append("inner")

    mocker.patch.object(repo, "_get", return_value=SlowHttpResp(delay=0))
    repo.add_feature_update_callback(callback)

    # daemon: if this regresses, the worker is wedged on the lock forever and
    # a non-daemon thread would stop the test process from ever exiting.
    worker = threading.Thread(
        target=repo.load_features,
        args=("https://cdn.growthbook.io", "sdk-abc123"),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "load_features deadlocked on its own key lock"
    assert seen == ["outer", "inner"]

    repo.remove_feature_update_callback(callback)
    repo.clear_cache()


def test_sync_lock_map_is_emptied_when_nobody_needs_a_key():
    """Entries used to stay forever, after failed fetches and clear_cache()
    too, so an app loading changing SDK keys grew the map without bound."""
    repo = FeatureRepository()

    with patch.object(repo, "_fetch_features", return_value=dict(FEATURES)):
        for i in range(50):
            repo.load_features("https://cdn.growthbook.io", f"sdk-key-{i}")
    with patch.object(repo, "_fetch_features", return_value=None):
        for i in range(50, 60):
            repo.load_features("https://cdn.growthbook.io", f"sdk-key-{i}")
    repo.clear_cache()

    assert repo._key_locks == {}, f"leaked {len(repo._key_locks)} lock entries"


def test_sync_lock_entry_survives_while_waiters_remain():
    """The entry must outlive the first holder while other threads still wait
    on it, or they'd take a fresh lock and fetch again."""
    repo = FeatureRepository()
    calls = []
    release = threading.Event()
    results = []

    def slow_fetch(api_host, client_key, decryption_key=""):
        calls.append(1)
        release.wait(10)
        return dict(FEATURES)

    def worker():
        results.append(repo.load_features("https://cdn.growthbook.io", "sdk-abc123"))

    with patch.object(repo, "_fetch_features", side_effect=slow_fetch):
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(4)]
        for t in threads:
            t.start()
        threading.Event().wait(0.05)  # let them all queue on the same key
        assert len(repo._key_locks) == 1
        release.set()
        for t in threads:
            t.join(timeout=10)

    assert not any(t.is_alive() for t in threads), "a worker is still blocked"
    assert results == [FEATURES] * 4
    assert len(calls) == 1          # still coalesced
    assert repo._key_locks == {}    # and cleaned up afterwards
    repo.clear_cache()


def run_in_threads(target, args_list):
    # daemon: a worker left blocked must fail the test, not hang the process
    threads = [threading.Thread(target=target, args=args, daemon=True) for args in args_list]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads), "a worker is still blocked"


def wait_for_callers(entries, count):
    """Wait until `count` callers hold or wait for the only entry."""
    for _ in range(1000):
        if [entry.waiters for entry in list(entries.values())] == [count]:
            return
        threading.Event().wait(0.005)
    raise AssertionError("the callers did not queue on one key")


@pytest.mark.parametrize("error", [None, ValueError("Must specify decryption_key")])
def test_failed_fetch_is_shared_with_waiting_threads(error):
    """A failed fetch caches nothing, so every waiting caller used to repeat it
    in turn and the last one waited for all of them."""
    repo = FeatureRepository()
    calls = []
    outcomes = []

    def failing_fetch(api_host, client_key, decryption_key=""):
        calls.append(1)
        if len(calls) == 1:
            wait_for_callers(repo._key_locks, 5)
        if error:
            raise error
        return None

    def worker():
        try:
            outcomes.append(repo.load_features("https://cdn.growthbook.io", "sdk-abc123"))
        except ValueError as e:
            outcomes.append(e)

    with patch.object(repo, "_fetch_features", side_effect=failing_fetch):
        run_in_threads(worker, [()] * 5)
        assert outcomes == [error] * 5
        assert len(calls) == 1

        # A later call is not served the old failure.
        worker()
        assert len(calls) == 2
    assert repo._key_locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, ValueError("Must specify decryption_key")])
async def test_failed_fetch_is_shared_with_waiting_coroutines(error):
    repo = FeatureRepository()
    calls = []

    async def failing_fetch(api_host, client_key, decryption_key=""):
        calls.append(1)
        await asyncio.sleep(0.05)
        if error:
            raise error
        return None

    def load():
        return repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123")

    with patch.object(repo, "_fetch_features_async", side_effect=failing_fetch):
        outcomes = await asyncio.wait_for(
            asyncio.gather(*[load() for _ in range(5)], return_exceptions=True), timeout=10)
        assert outcomes == [error] * 5
        assert len(calls) == 1

        await asyncio.gather(load(), return_exceptions=True)
        assert len(calls) == 2
    assert repo._async_key_locks == {}


def test_failed_fetch_is_not_shared_with_another_decryption_key():
    """The cache key has no decryption key, so a caller with a wrong one must
    not fail the callers that have the right one."""
    repo = FeatureRepository()
    results = {}
    wrong_key_fetching = threading.Event()

    def fetch(api_host, client_key, decryption_key=""):
        if decryption_key == "wrong":
            wrong_key_fetching.set()
            wait_for_callers(repo._key_locks, 2)
            return None
        return dict(FEATURES)

    def worker(decryption_key):
        if decryption_key == "right":
            wrong_key_fetching.wait(10)
        results[decryption_key] = repo.load_features(
            "https://cdn.growthbook.io", "sdk-abc123", decryption_key)

    with patch.object(repo, "_fetch_features", side_effect=fetch):
        run_in_threads(worker, [("wrong",), ("right",)])

    assert results == {"wrong": None, "right": FEATURES}
    repo.clear_cache()


@pytest.mark.asyncio
async def test_cancelled_fetch_is_not_shared_with_waiting_coroutines():
    """Cancelling the fetching coroutine says nothing about the API, so the
    next one in line fetches."""
    repo = FeatureRepository()
    calls = []

    async def fetch(api_host, client_key, decryption_key=""):
        calls.append(1)
        await asyncio.sleep(10 if len(calls) == 1 else 0)
        return dict(FEATURES)

    with patch.object(repo, "_fetch_features_async", side_effect=fetch):
        first, second = [
            asyncio.create_task(repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123"))
            for _ in range(2)
        ]
        await asyncio.sleep(0.05)
        first.cancel()
        assert await asyncio.wait_for(second, timeout=5) == FEATURES

    assert first.cancelled()
    assert len(calls) == 2
    repo.clear_cache()


def test_forced_refreshes_run_in_parallel_in_threads():
    """Each one fetches anyway, so making them take turns only added up their
    waiting times."""
    repo = FeatureRepository()
    # Opens only when all of them are fetching at the same time.
    all_fetching = threading.Barrier(3, timeout=5)
    results = []

    def fetch(api_host, client_key, decryption_key=""):
        all_fetching.wait()
        return dict(FEATURES)

    def worker():
        results.append(repo.load_features(
            "https://cdn.growthbook.io", "sdk-abc123", force_refresh=True))

    with patch.object(repo, "_fetch_features", side_effect=fetch):
        run_in_threads(worker, [()] * 3)

    assert results == [FEATURES] * 3
    repo.clear_cache()


@pytest.mark.asyncio
async def test_forced_refreshes_run_in_parallel_in_coroutines():
    repo = FeatureRepository()
    fetching = []
    all_fetching = asyncio.Event()

    async def fetch(api_host, client_key, decryption_key=""):
        fetching.append(1)
        if len(fetching) == 3:
            all_fetching.set()
        await all_fetching.wait()
        return dict(FEATURES)

    with patch.object(repo, "_fetch_features_async", side_effect=fetch):
        results = await asyncio.wait_for(asyncio.gather(*[
            repo.load_features_async(
                "https://cdn.growthbook.io", "sdk-abc123", force_refresh=True)
            for _ in range(3)
        ]), timeout=5)

    assert results == [FEATURES] * 3
    repo.clear_cache()


def payload(value):
    return {"features": {"flag": {"defaultValue": value}}}


CACHE_KEY = "https://cdn.growthbook.io::sdk-abc123"


@pytest.mark.parametrize("newer", ["forced refresh", "streamed payload"])
def test_older_fetch_does_not_replace_a_newer_result(newer):
    """The first fetch starts before the flag changes and ends after the newer
    result is in, so its response is out of date."""
    repo = FeatureRepository()
    seen = []
    repo.add_feature_update_callback(seen.append)
    old_started = threading.Event()
    release_old = threading.Event()
    results = []

    def fetch(api_host, client_key, decryption_key=""):
        if not old_started.is_set():
            old_started.set()
            release_old.wait(10)
            return payload("old")
        return payload("new")

    def load(**kwargs):
        return repo.load_features("https://cdn.growthbook.io", "sdk-abc123", **kwargs)

    with patch.object(repo, "_fetch_features", side_effect=fetch):
        worker = threading.Thread(target=lambda: results.append(load()), daemon=True)
        worker.start()
        assert old_started.wait(10)
        if newer == "forced refresh":
            assert load(force_refresh=True) == payload("new")
        else:
            repo.save_in_cache(CACHE_KEY, payload("new"))
        release_old.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert repo.cache.get(CACHE_KEY) == payload("new")
    assert results == [payload("new")]
    assert seen == [payload("new")]
    assert repo._fetch_orders == {}


@pytest.mark.asyncio
async def test_older_async_fetch_does_not_replace_a_newer_result():
    repo = FeatureRepository()
    seen = []
    repo.add_feature_update_callback(seen.append)
    release_old = asyncio.Event()
    calls = []

    async def fetch(api_host, client_key, decryption_key=""):
        calls.append(1)
        if len(calls) == 1:
            await release_old.wait()
            return payload("old")
        return payload("new")

    def load(**kwargs):
        return repo.load_features_async("https://cdn.growthbook.io", "sdk-abc123", **kwargs)

    with patch.object(repo, "_fetch_features_async", side_effect=fetch):
        older = asyncio.create_task(load())
        await asyncio.sleep(0.05)
        assert await load(force_refresh=True) == payload("new")
        release_old.set()
        assert await asyncio.wait_for(older, timeout=5) == payload("new")

    assert repo.cache.get(CACHE_KEY) == payload("new")
    assert seen == [payload("new")]
    assert repo._fetch_orders == {}


def test_older_fetch_is_used_when_the_newer_one_failed():
    repo = FeatureRepository()
    old_started = threading.Event()
    release_old = threading.Event()
    results = []

    def fetch(api_host, client_key, decryption_key=""):
        if not old_started.is_set():
            old_started.set()
            release_old.wait(10)
            return payload("old")
        return None

    def load(**kwargs):
        return repo.load_features("https://cdn.growthbook.io", "sdk-abc123", **kwargs)

    with patch.object(repo, "_fetch_features", side_effect=fetch):
        worker = threading.Thread(target=lambda: results.append(load()), daemon=True)
        worker.start()
        assert old_started.wait(10)
        assert load(force_refresh=True) is None
        release_old.set()
        worker.join(timeout=10)

    assert results == [payload("old")]
    assert repo.cache.get(CACHE_KEY) == payload("old")


def test_callbacks_end_with_the_newest_result():
    """The newer result arrives while callbacks still run for the older one:
    callbacks later in the list must not be left with the old flags."""
    repo = FeatureRepository()
    old_notifying = threading.Event()
    release_old = threading.Event()
    seen = []

    def slow_callback(data):
        if data == payload("old"):
            old_notifying.set()
            release_old.wait(10)

    repo.add_feature_update_callback(slow_callback)
    repo.add_feature_update_callback(seen.append)
    results = []

    def load():
        results.append(repo.load_features(
            "https://cdn.growthbook.io", "sdk-abc123", force_refresh=True))

    with patch.object(repo, "_fetch_features", side_effect=[payload("old"), payload("new")]):
        worker = threading.Thread(target=load, daemon=True)
        worker.start()
        assert old_notifying.wait(10)
        load()  # returns although callbacks still run in the other thread
        release_old.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert seen[-1] == payload("new")
    assert results == [payload("new")] * 2
    assert repo._fetch_orders == {}
