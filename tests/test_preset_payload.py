"""Running from features that are passed in. With no client key nothing is
fetched, and loading or initializing is a successful no-op. With a client key,
the passed-in features are served until a fetch succeeds."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from growthbook import GrowthBook, GrowthBookClient, Options, UserContext, feature_repo

FEATURES = {
    "limit": {"defaultValue": 10, "rules": [{"condition": {"plan": "pro"}, "force": 20}]},
    "beta": {"defaultValue": False, "rules": [{"condition": {"id": {"$inGroup": "testers"}}, "force": True}]},
}
PAYLOAD = {"features": FEATURES, "savedGroups": {"testers": ["1"]}}


def pro():
    # A fresh dict each time: GrowthBook.destroy() empties the dict it was given.
    return {"id": "1", "plan": "pro"}


# The "Valid feature" vector from the decrypt section of cases.json
ENCRYPTED_FEATURES = "m5ylFM6ndyOJA2OPadubkw==.Uu7ViqgKEt/dWvCyhI46q088PkAEJbnXKf3KPZjf9IEQQ+A8fojNoxw4wIbPX3aj"
DECRYPTION_KEY = "Zvwv/+uhpFDznZ6SX28Yjg=="

FETCH = "growthbook.growthbook_client.EnhancedFeatureRepository.load_features_async"
REFRESH = "growthbook.growthbook_client.EnhancedFeatureRepository.start_feature_refresh"


@pytest.fixture
def no_http(mocker):
    """Fails the test if the sync client makes an HTTP request."""
    return mocker.patch.object(feature_repo, "_get", side_effect=AssertionError("unexpected HTTP request"))


def test_sync_load_features_is_a_noop_without_a_client_key(no_http):
    gb = GrowthBook(attributes=pro(), features=FEATURES)
    try:
        gb.load_features()
        assert gb.get_feature_value("limit", 0) == 20
    finally:
        gb.destroy()
    no_http.assert_not_called()


@pytest.mark.asyncio
async def test_sync_load_features_async_is_a_noop_without_a_client_key(no_http):
    gb = GrowthBook(attributes=pro(), features=FEATURES)
    try:
        await gb.load_features_async()
        assert gb.get_feature_value("limit", 0) == 20
    finally:
        gb.destroy()
    no_http.assert_not_called()


@pytest.mark.asyncio
async def test_sync_still_raises_with_neither_a_client_key_nor_features():
    gb = GrowthBook(attributes=pro())
    try:
        with pytest.raises(ValueError, match="client_key"):
            gb.load_features()
        with pytest.raises(ValueError, match="client_key"):
            await gb.load_features_async()
    finally:
        gb.destroy()


def test_sync_keeps_preset_features_when_the_fetch_fails(mocker):
    feature_repo.clear_cache()
    mocker.patch.object(feature_repo, "_get", side_effect=OSError("network down"))
    gb = GrowthBook(attributes=pro(), features=FEATURES, client_key="sdk-abc", api_host="https://example.test")
    try:
        gb.load_features()
        assert gb.get_feature_value("limit", 0) == 20
    finally:
        gb.destroy()


@pytest.mark.asyncio
async def test_async_evaluates_from_the_payload_option():
    with patch(FETCH, new_callable=AsyncMock) as fetch:
        client = GrowthBookClient(Options(payload=PAYLOAD))
        try:
            # Usable straight after construction, and initialize() succeeds
            assert await client.get_feature_value("limit", 0, UserContext(attributes=pro())) == 20
            assert await client.initialize() is True
            assert await client.get_feature_value("limit", 0, UserContext(attributes={"id": "2"})) == 10
            # savedGroups come from the same payload
            assert await client.is_on("beta", UserContext(attributes={"id": "1"})) is True
            assert await client.is_on("beta", UserContext(attributes={"id": "2"})) is False
        finally:
            await client.close()
    fetch.assert_not_called()


@pytest.mark.asyncio
async def test_async_decrypts_the_payload_option():
    client = GrowthBookClient(
        Options(payload={"encryptedFeatures": ENCRYPTED_FEATURES}, decryption_key=DECRYPTION_KEY)
    )
    try:
        assert await client.is_on("feature", UserContext(attributes={"id": "1"})) is True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_async_initialize_succeeds_after_set_features_without_a_client_key():
    client = GrowthBookClient()
    try:
        await client.set_features(FEATURES)
        assert await client.initialize() is True
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_async_initialize_still_fails_with_neither_a_client_key_nor_features():
    client = GrowthBookClient()
    try:
        assert await client.initialize() is False
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_async_an_empty_payload_is_still_a_payload():
    client = GrowthBookClient({"payload": {}})
    try:
        assert await client.initialize() is True
        assert await client.get_feature_value("limit", 5, UserContext(attributes=pro())) == 5
    finally:
        await client.close()


def keyed_client(**options):
    return GrowthBookClient(Options(client_key="sdk-abc", api_host="https://example.test", **options))


async def wait_for(condition, timeout=2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not await condition():
        assert asyncio.get_running_loop().time() < deadline, "timed out"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_async_initialize_does_not_wait_for_a_fetch_when_given_a_payload():
    with patch(FETCH, new_callable=AsyncMock) as fetch, patch(REFRESH, new_callable=AsyncMock) as refresh:
        client = keyed_client(payload=PAYLOAD)
        try:
            assert await client.initialize() is True
            assert await client.get_feature_value("limit", 0, UserContext(attributes=pro())) == 20
        finally:
            await client.close()
    fetch.assert_not_called()
    assert refresh.call_count == 1


@pytest.mark.asyncio
async def test_async_background_refresh_replaces_the_payload():
    fetched = {"features": {"limit": {"defaultValue": 99}}, "savedGroups": {}}
    with patch(FETCH, new_callable=AsyncMock, return_value=fetched):
        client = keyed_client(payload=PAYLOAD)
        try:
            assert await client.initialize() is True

            async def refreshed():
                return await client.get_feature_value("limit", 0, UserContext(attributes=pro())) == 99

            await wait_for(refreshed)
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_async_keeps_the_payload_when_background_refresh_fails():
    with patch(FETCH, new_callable=AsyncMock, side_effect=OSError("network down")) as fetch, \
            patch("traceback.print_exc"):
        client = keyed_client(payload=PAYLOAD)
        try:
            assert await client.initialize() is True

            async def attempted():
                return fetch.call_count >= 1

            await wait_for(attempted)
            assert await client.get_feature_value("limit", 0, UserContext(attributes=pro())) == 20
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_async_fetches_when_the_payload_cannot_be_decrypted():
    fetched = {"features": {"limit": {"defaultValue": 99}}, "savedGroups": {}}
    with patch(FETCH, new_callable=AsyncMock, return_value=fetched) as fetch, patch(REFRESH, new_callable=AsyncMock):
        client = keyed_client(payload={"encryptedFeatures": ENCRYPTED_FEATURES}, decryption_key="bm90IHRoZSBrZXkhISEhIQ==")
        try:
            assert await client.initialize() is True
            assert await client.get_feature_value("limit", 0, UserContext(attributes=pro())) == 99
        finally:
            await client.close()
    assert fetch.call_count == 1
