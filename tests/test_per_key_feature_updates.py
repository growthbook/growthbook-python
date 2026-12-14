"""Feature updates and SSE streams on the shared feature_repo are scoped to
(api_host, client_key): instances on one key never see another key's payload,
every instance on a key gets streamed updates, and one instance stopping or
being destroyed doesn't end streaming for the others."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from growthbook import GrowthBook
from growthbook.growthbook import feature_repo

HOST = "https://cdn.example.com"


def payload(flag, value=True):
    return {"features": {flag: {"defaultValue": value}}}


class FakeSSE:
    instances = []

    def __init__(self, api_host, client_key, on_event, timeout=30, **kwargs):
        self.api_host = api_host
        self.client_key = client_key
        self.on_event = on_event
        self.connected = False
        self.disconnects = 0
        FakeSSE.instances.append(self)

    def connect(self):
        self.connected = True

    def disconnect(self, timeout=10):
        self.connected = False
        self.disconnects += 1

    def emit(self, event_type, data=None):
        event = {"type": event_type}
        if data is not None:
            event["data"] = json.dumps(data)
        self.on_event(event)


def stream_for(client_key):
    live = [s for s in FakeSSE.instances if s.client_key == client_key and s.connected]
    assert len(live) == 1, f"expected one live stream for {client_key}, got {len(live)}"
    return live[0]


@pytest.fixture
def fetches():
    """Per-key initial payloads; records every CDN fetch."""
    calls = []

    def fetch(api_host, client_key, decryption_key=""):
        calls.append(client_key)
        return payload(f"initial-{client_key}")

    FakeSSE.instances = []
    feature_repo.clear_cache()
    with patch("growthbook.growthbook.SSEClient", FakeSSE), \
            patch.object(feature_repo, "_fetch_features", side_effect=fetch):
        yield calls
    feature_repo.clear_cache()


@pytest.fixture
def make_gb(fetches):
    created = []

    def factory(client_key, **kwargs):
        gb = GrowthBook(api_host=HOST, client_key=client_key, **kwargs)
        created.append(gb)
        return gb

    yield factory
    for gb in created:
        gb.destroy()
    # Anything a pre-fix build left on the process-wide repo
    if getattr(feature_repo, "sse_client", None) is not None:
        feature_repo.sse_client = None


def test_each_client_key_gets_its_own_stream(make_gb):
    make_gb("key-a", streaming=True)
    make_gb("key-b", streaming=True)

    assert stream_for("key-a") is not stream_for("key-b")


def test_streamed_payload_reaches_only_its_key(make_gb):
    gb_a = make_gb("key-a", streaming=True)
    gb_b = make_gb("key-b", streaming=True)

    stream_for("key-a").emit("features", payload("from-a"))

    assert "from-a" in gb_a.get_features()
    assert "from-a" not in gb_b.get_features()


def test_streamed_payload_reaches_every_instance_on_the_key(make_gb):
    first = make_gb("key-a", streaming=True)
    second = make_gb("key-a", streaming=True)

    stream_for("key-a").emit("features", payload("streamed"))

    assert "streamed" in first.get_features()
    assert "streamed" in second.get_features()


def test_features_updated_refetches_once_per_key(make_gb, fetches):
    first = make_gb("key-a", streaming=True)
    second = make_gb("key-a", streaming=True)
    fetches.clear()

    stream_for("key-a").emit("features-updated")

    assert fetches == ["key-a"]
    assert "initial-key-a" in first.get_features()
    assert "initial-key-a" in second.get_features()


def test_remote_eval_instances_each_refetch_their_own_payload(make_gb):
    with patch.object(feature_repo, "_fetch_and_decode_post", return_value=payload("x")):
        first = make_gb("key-a", streaming=True, remote_eval=True)
        second = make_gb("key-a", streaming=True, remote_eval=True)

    with patch.object(first, "load_features") as load_first, \
            patch.object(second, "load_features") as load_second:
        stream_for("key-a").emit("features-updated")

    load_first.assert_called_once_with(force_refresh=True)
    load_second.assert_called_once_with(force_refresh=True)


def test_destroying_a_non_streaming_instance_keeps_streaming(make_gb):
    streaming = make_gb("key-a", streaming=True)
    stream = stream_for("key-a")

    make_gb("key-a").destroy()

    assert stream.connected
    stream.emit("features", payload("after-destroy"))
    assert "after-destroy" in streaming.get_features()


def test_stream_closes_when_its_last_instance_stops(make_gb):
    first = make_gb("key-a", streaming=True)
    second = make_gb("key-a", streaming=True)
    stream = stream_for("key-a")

    first.destroy()
    assert stream.connected

    second.stop_auto_refresh()
    assert not stream.connected


def test_remaining_instance_keeps_receiving_after_the_first_is_destroyed(make_gb):
    first = make_gb("key-a", streaming=True)
    second = make_gb("key-a", streaming=True)

    first.destroy()
    stream_for("key-a").emit("features", payload("for-second"))

    assert "for-second" in second.get_features()


def test_restarted_stream_dispatches_to_the_new_instance(make_gb):
    make_gb("key-a", streaming=True).destroy()
    fresh = make_gb("key-a", streaming=True)

    stream_for("key-a").emit("features", payload("for-fresh"))

    assert "for-fresh" in fresh.get_features()


def test_stopping_one_key_leaves_another_streaming(make_gb):
    gb_a = make_gb("key-a", streaming=True)
    make_gb("key-b", streaming=True)
    stream_b = stream_for("key-b")

    gb_a.stop_auto_refresh()

    assert stream_b.connected


def test_fetch_for_one_key_does_not_reach_another(make_gb):
    gb_a = make_gb("key-a")
    gb_b = make_gb("key-b")
    gb_a.load_features()
    gb_b.load_features()

    assert "initial-key-a" in gb_a.get_features()
    assert "initial-key-b" not in gb_a.get_features()
    assert "initial-key-b" in gb_b.get_features()


@pytest.mark.asyncio
async def test_async_fetch_for_one_key_does_not_reach_another(make_gb):
    gb_a = make_gb("key-a")
    make_gb("key-b")

    with patch.object(
        feature_repo, "_fetch_features_async", new=AsyncMock(return_value=payload("async-b"))
    ):
        await feature_repo.load_features_async(HOST, "key-b")

    assert "async-b" not in gb_a.get_features()


def test_fetch_reaches_other_instances_on_the_same_key(make_gb):
    first = make_gb("key-a")
    second = make_gb("key-a")

    first.load_features()

    assert "initial-key-a" in second.get_features()


def test_unkeyed_callbacks_still_receive_every_update(fetches):
    callback = MagicMock()
    feature_repo.add_feature_update_callback(callback)
    try:
        feature_repo.load_features(HOST, "key-a")
        feature_repo.load_features(HOST, "key-b")
    finally:
        feature_repo.remove_feature_update_callback(callback)

    assert callback.call_count == 2
