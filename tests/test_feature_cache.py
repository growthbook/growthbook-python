import inspect
import sys
import threading
from unittest.mock import patch

import pytest

from growthbook import InMemoryFeatureCache
from growthbook.growthbook import CacheEntry


@pytest.mark.parametrize(
    "initial_ttl, updated_ttl, update_delay",
    [
        (600, 5, 10),
        (5, 600, 1),
        (5, 600, 10),
        (600, 0, 10),
        (0, 600, 10),
        (600, 600, 10),
    ],
)
def test_cache_overwrite_uses_new_ttl(initial_ttl, updated_ttl, update_delay):
    cache = InMemoryFeatureCache()
    original = {"features": {"flag": {"defaultValue": False}}}
    updated = {"features": {"flag": {"defaultValue": True}}}

    with patch("growthbook.growthbook.time", return_value=100) as clock:
        cache.set("sdk-key", original, initial_ttl)
        clock.return_value += update_delay
        cache.set("sdk-key", updated, updated_ttl)
        assert cache.get("sdk-key") == updated

        clock.return_value += updated_ttl
        assert cache.get("sdk-key") == updated

        clock.return_value += 1
        assert cache.get("sdk-key") is None


def test_cache_overwrite_does_not_change_other_keys():
    cache = InMemoryFeatureCache()
    original = {"features": {"flag": {"defaultValue": False}}}
    updated = {"features": {"flag": {"defaultValue": True}}}

    with patch("growthbook.growthbook.time", return_value=100) as clock:
        cache.set("first", original, 600)
        cache.set("second", original, 600)
        clock.return_value = 110
        cache.set("first", updated, 5)
        clock.return_value = 116
        assert cache.get("first") is None
        assert cache.get("second") == original


def test_concurrent_overwrites_keep_value_and_ttl_together():
    cache = InMemoryFeatureCache()
    short = {"writer": "short"}
    long = {"writer": "long"}
    paused = threading.Event()
    resume = threading.Event()

    # Recreate the interleaving that allowed an overwritten entry to mix TTLs.
    source, start_line = inspect.getsourcelines(CacheEntry.update)
    value_line = start_line + next(
        index for index, line in enumerate(source) if line.strip() == "self.value = value"
    )

    def trace(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is CacheEntry.update.__code__
            and frame.f_lineno == value_line
            and frame.f_locals.get("value") is short
        ):
            paused.set()
            if not resume.wait(5):
                raise TimeoutError("short writer was not resumed")
        return trace

    def write_short():
        sys.settrace(trace)
        try:
            cache.set("shared", short, 5)
        finally:
            sys.settrace(None)
            paused.set()

    with patch("growthbook.growthbook.time", return_value=100) as clock:
        cache.set("shared", {"writer": "initial"}, 60)
        writer = threading.Thread(target=write_short)
        writer.start()
        try:
            assert paused.wait(5), "short writer did not reach overwrite"
            cache.set("shared", long, 600)
        finally:
            resume.set()
            writer.join(5)
        assert not writer.is_alive()

        entry = cache.cache["shared"]
        assert entry.value is short or entry.value is long
        expected_ttl = 5 if entry.value is short else 600
        assert entry.ttl == expected_ttl
        assert entry.expires == 100 + expected_ttl
        clock.return_value = 106
        assert cache.get("shared") == (None if entry.value is short else long)
