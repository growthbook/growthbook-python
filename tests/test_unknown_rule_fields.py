"""Feature definitions passed in by the app are checked for fields the SDK
would drop. A dropped `condition` or `coverage` leaves a rule that applies to
everyone, so it is logged. Payloads from the API are not checked."""

import json
import logging
from unittest.mock import AsyncMock, patch

import pytest

from growthbook import Feature, FeatureRule, GrowthBook, GrowthBookClient, Options, UserContext, common_types, feature_repo

FETCH = "growthbook.growthbook_client.EnhancedFeatureRepository.load_features_async"
REFRESH = "growthbook.growthbook_client.EnhancedFeatureRepository.start_feature_refresh"


def misspelled():
    return {"f": {"defaultValue": 1, "rules": [{"conditon": {"plan": "pro"}, "force": 2}]}}


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.fixture(autouse=True)
def capture(caplog):
    caplog.set_level(logging.WARNING, logger="growthbook")
    # Each field name is logged once per process
    common_types._warned_unknown_fields.clear()


class MockHttpResp:
    def __init__(self, data):
        self.status = 200
        self.data = json.dumps(data).encode("utf-8")
        self.headers = {}


def test_sync_constructor_warns(caplog):
    gb = GrowthBook(attributes={"id": "1"}, features=misspelled())
    try:
        assert warnings(caplog) == [
            'Unknown rule field "conditon" in feature "f" is ignored. Did you mean "condition"?'
        ]
        # Why it matters: with the condition dropped, the rule applies to everyone
        assert gb.get_feature_value("f", 0) == 2
    finally:
        gb.destroy()


def test_sync_set_features_warns(caplog):
    gb = GrowthBook(attributes={"id": "1"})
    try:
        gb.set_features(misspelled())
        assert len(warnings(caplog)) == 1
    finally:
        gb.destroy()


@pytest.mark.asyncio
async def test_async_payload_option_warns(caplog):
    client = GrowthBookClient(Options(payload={"features": misspelled()}))
    try:
        assert len(warnings(caplog)) == 1
        assert await client.get_feature_value("f", 0, UserContext(attributes={"id": "1"})) == 2
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_async_set_features_warns(caplog):
    client = GrowthBookClient()
    try:
        await client.set_features(misspelled())
        assert len(warnings(caplog)) == 1
    finally:
        await client.close()


def test_a_field_with_no_close_match_gets_no_suggestion(caplog):
    gb = GrowthBook(features={"f": {"defaultValue": 1, "rules": [{"rollout": 0.5, "force": 2}]}})
    try:
        assert warnings(caplog) == ['Unknown rule field "rollout" in feature "f" is ignored.']
    finally:
        gb.destroy()


def test_one_warning_per_field_name(caplog):
    features = {
        "f%d" % i: {"defaultValue": 1, "rules": [{"conditon": {}, "force": 2}, {"conditon": {}, "force": 3}]}
        for i in range(3)
    }
    gb = GrowthBook(features=features)
    try:
        assert warnings(caplog) == [
            'Unknown rule field "conditon" in feature "f0" and 2 more is ignored. Did you mean "condition"?'
        ]
    finally:
        gb.destroy()


def test_known_fields_do_not_warn(caplog):
    features = {
        "f": {
            "defaultValue": 1,
            # metadata is sent by the API on features and rules
            "metadata": {"projects": ["p"]},
            "rules": [
                {"id": "r", "condition": {"plan": "pro"}, "force": 2, "coverage": 0.5, "hashAttribute": "id",
                 "hashVersion": 2, "metadata": {"projects": ["p"]}},
                {"key": "exp", "variations": [1, 2], "weights": [0.5, 0.5], "meta": [{"key": "a"}, {"key": "b"}]},
            ],
        },
        "objects": Feature(defaultValue=1, rules=[FeatureRule(force=2)]),
        "mixed": {"defaultValue": 1, "rules": [FeatureRule(force=2)]},
        "no_rules": {"defaultValue": 1},
    }
    gb = GrowthBook(features=features)
    try:
        assert warnings(caplog) == []
    finally:
        gb.destroy()


def test_misspelled_feature_fields_warn(caplog):
    gb = GrowthBook(features={"f": {"defaultvalue": 1, "rule": [{"force": 2}], "owner": "me"}})
    try:
        assert warnings(caplog) == [
            'Unknown field "defaultvalue" in feature "f" is ignored. Did you mean "defaultValue"?',
            'Unknown field "rule" in feature "f" is ignored. Did you mean "rules"?',
        ]
    finally:
        gb.destroy()


def test_sync_fetched_features_do_not_warn(caplog, mocker):
    feature_repo.clear_cache()
    mocker.patch.object(feature_repo, "_get", return_value=MockHttpResp({"features": misspelled()}))
    gb = GrowthBook(attributes={"id": "1"}, client_key="sdk-unknown-fields", api_host="https://example.test")
    try:
        gb.load_features()
        assert gb.get_feature_value("f", 0) == 2
        assert warnings(caplog) == []
    finally:
        gb.destroy()
        feature_repo.clear_cache()


def test_sync_set_payload_does_not_warn(caplog):
    gb = GrowthBook(attributes={"id": "1"})
    try:
        gb.set_payload({"features": misspelled()})
        assert gb.get_feature_value("f", 0) == 2
        assert warnings(caplog) == []
    finally:
        gb.destroy()


@pytest.mark.asyncio
async def test_async_fetched_features_do_not_warn(caplog):
    with patch(FETCH, new_callable=AsyncMock, return_value={"features": misspelled()}), \
            patch(REFRESH, new_callable=AsyncMock):
        client = GrowthBookClient(Options(client_key="sdk-abc", api_host="https://example.test"))
        try:
            assert await client.initialize() is True
            assert await client.get_feature_value("f", 0, UserContext(attributes={"id": "1"})) == 2
            assert warnings(caplog) == []
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_async_set_payload_does_not_warn(caplog):
    client = GrowthBookClient()
    try:
        await client.set_payload({"features": misspelled()})
        assert warnings(caplog) == []
    finally:
        await client.close()


def test_a_field_name_is_logged_once_per_process(caplog):
    # Apps that build a GrowthBook per request would otherwise log on every one
    for _ in range(3):
        GrowthBook(features=misspelled()).destroy()
    assert len(warnings(caplog)) == 1


def test_odd_input_is_left_to_the_existing_code_paths(caplog):
    # Not this check's job: it must not raise before the SDK handles them
    common_types.check_feature_fields(None)
    common_types.check_feature_fields({"f": {1: "x", "rules": "nope"}, "g": {"rules": [None, 5, {2: 3}]}})
    assert warnings(caplog) == []


def test_sync_set_features_warns_again_after_a_payload_was_ingested(caplog):
    gb = GrowthBook(attributes={"id": "1"})
    try:
        gb.set_payload({"features": misspelled()})
        with pytest.raises(AttributeError):
            gb.set_payload({"features": {"f": "not a feature"}})
        assert warnings(caplog) == []
        gb.set_features(misspelled())
        assert len(warnings(caplog)) == 1
    finally:
        gb.destroy()


# --- strict_features: raise instead of logging ------------------------------

STRICT_ERROR = 'Unknown rule field "conditon" in feature "f". Did you mean "condition"?'


def test_sync_strict_constructor_raises(caplog):
    with pytest.raises(ValueError) as error:
        GrowthBook(features=misspelled(), strict_features=True)
    assert str(error.value) == STRICT_ERROR
    assert warnings(caplog) == []


def test_sync_strict_set_features_raises_and_keeps_the_previous_features():
    gb = GrowthBook(attributes={"id": "1"}, features={"f": {"defaultValue": 5}}, strict_features=True)
    try:
        # Every call raises: unlike the warning, this is not once per process
        for _ in range(2):
            with pytest.raises(ValueError):
                gb.set_features(misspelled())
        assert gb.get_feature_value("f", 0) == 5
        gb.set_features({"f": {"defaultValue": 6}})
        assert gb.get_feature_value("f", 0) == 6
    finally:
        gb.destroy()


@pytest.mark.asyncio
async def test_async_strict_payload_option_raises():
    with pytest.raises(ValueError) as error:
        GrowthBookClient(Options(payload={"features": misspelled()}, strict_features=True))
    assert str(error.value) == STRICT_ERROR


@pytest.mark.asyncio
async def test_async_strict_set_features_raises_and_keeps_the_previous_features():
    client = GrowthBookClient(Options(payload={"features": {"f": {"defaultValue": 5}}}, strict_features=True))
    try:
        with pytest.raises(ValueError):
            await client.set_features(misspelled())
        assert await client.get_feature_value("f", 0, UserContext(attributes={"id": "1"})) == 5
    finally:
        await client.close()


def test_strict_reports_every_unknown_field():
    features = {
        "a": {"defaultvalue": 1, "rules": [{"conditon": {}, "force": 2}]},
        "b": {"defaultValue": 1, "rules": [{"conditon": {}, "rollout": 0.5, "force": 2}]},
    }
    with pytest.raises(ValueError) as error:
        GrowthBook(features=features, strict_features=True)
    assert str(error.value).split("\n") == [
        'Unknown field "defaultvalue" in feature "a". Did you mean "defaultValue"?',
        'Unknown rule field "conditon" in feature "a" and 1 more. Did you mean "condition"?',
        'Unknown rule field "rollout" in feature "b".',
    ]


def test_sync_strict_leaves_fetched_features_and_set_payload_alone(mocker):
    feature_repo.clear_cache()
    mocker.patch.object(feature_repo, "_get", return_value=MockHttpResp({"features": misspelled()}))
    gb = GrowthBook(
        attributes={"id": "1"}, client_key="sdk-strict", api_host="https://example.test", strict_features=True
    )
    try:
        gb.load_features()
        assert gb.get_feature_value("f", 0) == 2
        gb.set_payload({"features": misspelled()})
    finally:
        gb.destroy()
        feature_repo.clear_cache()


@pytest.mark.asyncio
async def test_async_strict_leaves_fetched_features_and_set_payload_alone():
    with patch(FETCH, new_callable=AsyncMock, return_value={"features": misspelled()}), \
            patch(REFRESH, new_callable=AsyncMock):
        client = GrowthBookClient(
            Options(client_key="sdk-abc", api_host="https://example.test", strict_features=True)
        )
        try:
            assert await client.initialize() is True
            await client.set_payload({"features": misspelled()})
            assert await client.get_feature_value("f", 0, UserContext(attributes={"id": "1"})) == 2
        finally:
            await client.close()
