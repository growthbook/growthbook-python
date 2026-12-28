#!/usr/bin/env python

import decimal
import json
import os
import warnings
from growthbook import (
    FeatureRule,
    GrowthBook,
    GrowthBookClient,
    UserContext,
    Experiment,
    Feature,
    InMemoryStickyBucketService,
    decrypt,
    feature_repo,
    FeatureRepository,
)

from growthbook.growthbook import logger

from growthbook.core import (
    getBucketRanges,
    gbhash,
    chooseVariation,
    paddedVersionString,
    getQueryStringOverride,
    inNamespace,
    getEqualWeights,
    evalCondition,
    getPath,
    pruneCondition,
    reduce_payload,
    _saved_groups_on_cycles,
    _js_number_to_string,
)

from time import perf_counter, time
import asyncio
import pytest
from unittest.mock import MagicMock,AsyncMock,patch
from growthbook.growthbook import SSEClient

logger.setLevel("DEBUG")


def pytest_generate_tests(metafunc):
    folder = os.path.abspath(os.path.dirname(__file__))
    jsonfile = os.path.join(folder, "cases.json")
    with open(jsonfile) as file:
        data = json.load(file)

    for func, cases in data.items():
        key = func + "_data"

        if (func == "versionCompare"):
            for method, cases in cases.items():
                key = func + "_" + method + "_data"
                if (key in metafunc.fixturenames):
                    metafunc.parametrize(key, cases)
        elif key in metafunc.fixturenames:
            metafunc.parametrize(key, cases)


def test_hash(hash_data):
    seed, value, version, expected = hash_data
    assert gbhash(seed, value, version) == expected


def round_list(item):
    is_tuple = type(item) is tuple

    if is_tuple:
        item = list(item)

    for i, value in enumerate(item):
        item[i] = round(value, 6)

    return item


def round_list_of_lists(item):
    for i, value in enumerate(item):
        item[i] = round_list(value)
    return item


def test_get_bucket_range(getBucketRange_data):
    _, args, expected = getBucketRange_data
    numVariations, coverage, weights = args

    actual = getBucketRanges(numVariations, coverage, weights)

    assert round_list_of_lists(actual) == round_list_of_lists(expected)


def test_choose_variation(chooseVariation_data):
    _, n, ranges, expected = chooseVariation_data
    assert chooseVariation(n, ranges) == expected


def test_get_qs_override(getQueryStringOverride_data):
    _, id, url, numVariations, expected = getQueryStringOverride_data
    assert getQueryStringOverride(id, url, numVariations) == expected


@pytest.mark.parametrize("first", ["my-test=", "my-test"])
def test_get_qs_override_keeps_empty_first_occurrence(first):
    url = f"https://example.com/?{first}&my-test=1"
    gb = GrowthBook(attributes={"id": "1"}, url=url)
    result = gb.run(Experiment(key="my-test", variations=[0, 1]))
    assert result.hashUsed is True
    gb.destroy()


@pytest.mark.parametrize(
    "value",
    [
        "%C2%B2",  # superscript two: str.isdigit() is True but int() raises
        "%E2%91%A0",  # circled digit one: same
        "%D9%A1",  # Arabic-Indic digit one: int() accepts it, the JS SDK does not
        "1" * 5000,  # past Python's int string conversion limit: int() raises
    ],
    ids=["superscript", "circled", "arabic-indic", "too-many-digits"],
)
def test_get_qs_override_ignores_invalid_values(value):
    url = "https://example.com/?my-test=" + value
    assert getQueryStringOverride("my-test", url, 2) is None

    gb = GrowthBook(attributes={"id": "1"}, url=url)
    result = gb.run(Experiment(key="my-test", variations=[0, 1]))
    assert result.inExperiment is True
    assert result.hashUsed is True
    gb.destroy()


def test_get_qs_override_ignores_malformed_url():
    # urlparse() raises "Invalid IPv6 URL" for this host
    url = "https://[::1/?my-test=1"
    assert getQueryStringOverride("my-test", url, 2) is None

    gb = GrowthBook(attributes={"id": "1"}, url=url)
    result = gb.run(Experiment(key="my-test", variations=[0, 1]))
    assert result.inExperiment is True
    assert result.hashUsed is True
    gb.destroy()


def test_namespace(inNamespace_data):
    _, id, namespace, expected = inNamespace_data
    assert inNamespace(id, namespace) == expected


def test_equal_weights(getEqualWeights_data):
    numVariations, expected = getEqualWeights_data
    weights = getEqualWeights(numVariations)
    assert round_list(weights) == round_list(expected)


def test_prune_condition(pruneCondition_data):
    _, condition, attributes, expected, savedGroups = (pruneCondition_data + [None]*5)[:5]
    assert pruneCondition(attributes, condition, savedGroups or {}) == expected


@pytest.mark.asyncio
async def test_reduce_payload(reducePayload_data):
    _, args, expected = reducePayload_data
    # This SDK has no client-level global attributes, so they're merged into
    # the user's here, with the user's taking precedence as in the JS client
    attributes = {**(args.get("globalAttributes") or {}), **(args.get("attributes") or {})}
    client = GrowthBookClient()
    try:
        await client.set_payload(args["payload"])
        reduced = client.reduce_payload(
            UserContext(attributes=attributes),
            include=args.get("include"),
            exclude=args.get("exclude"),
            prerequisites=args.get("prerequisites") or "keep",
        )
        assert reduced == expected
    finally:
        await client.close()


def test_reduce_payload_many_groups_sharing_a_large_list():
    # Each group's references are collected once, so many condition groups
    # that share one large list group stay cheap. Groups that aren't on a
    # cycle are still reduced.
    big = {"type": "list", "attributeKey": "id", "values": [f"u{i}" for i in range(20000)]}
    groups = {
        f"g{i}": {"type": "condition", "condition": {"id": {"$inGroup": "big"}, "country": "US"}}
        for i in range(300)
    }
    payload = {
        "features": {"f": {"defaultValue": 0, "rules": [
            {"condition": {"$or": [{"$savedGroup": {"id": g}} for g in groups]}, "force": 1},
        ]}},
        "savedGroups": {"big": big, **groups},
    }
    assert _saved_groups_on_cycles(payload["savedGroups"]) == set()
    reduced = reduce_payload(payload, {"country": "US"})
    assert reduced["savedGroups"]["big"] == big
    for g in groups:
        assert reduced["savedGroups"][g] == {"type": "condition", "condition": {"id": {"$inGroup": "big"}}}


def test_saved_groups_on_cycles():
    groups = {
        "a": {"type": "condition", "condition": {"$savedGroup": {"id": "b"}}},
        "b": {"type": "condition", "condition": {"$or": [{"$savedGroup": {"id": "a"}}, {"x": 1}]}},
        "c": {"type": "condition", "condition": {"$not": {"$savedGroup": {"id": "c"}}}},
        "d": {"type": "condition", "condition": {"$savedGroup": {"id": "a"}}},
        "e": {"type": "list", "attributeKey": "id", "values": ["a", "d", "e"]},
        "f": {"type": "condition", "condition": {"id": {"$inGroup": "g"}}},
        "g": {"type": "list", "attributeKey": "id", "values": ["f"]},
        "h": ["h"],
    }
    # A list's values (or a legacy bare array's) are attribute values that
    # happen to be group ids, not references, so e, f, g and h aren't on cycles
    assert _saved_groups_on_cycles(groups) == {"a", "b", "c"}


def test_reduce_payload_never_walks_list_group_values():
    # The list's values name other groups, but are attribute values
    lst = {"type": "list", "attributeKey": "id", "values": ["a", "b", "c"]}
    payload = {
        "features": {"f": {"defaultValue": 0, "rules": [
            {"condition": {"$savedGroup": {"id": "a"}}, "force": 1},
            {"condition": {"items": {"$elemMatch": {"id": {"$inGroup": "l"}}}}, "force": 2},
            {"condition": {"$savedGroup": {"id": "c"}}, "force": 3},
        ]}},
        "savedGroups": {
            "a": {"type": "condition", "condition": {"country": "US", "id": {"$inGroup": "l"}}},
            "b": {"type": "condition", "condition": {"x": 1}},
            "c": {"type": "condition", "condition": {"country": "US", "y": 1}},
            "l": lst,
        },
    }
    # a isn't on a cycle through l, c isn't kept as written because l is
    # under $elemMatch, and b isn't kept just because l names it
    assert reduce_payload(payload, {"country": "US"})["savedGroups"] == {
        "a": {"type": "condition", "condition": {"id": {"$inGroup": "l"}}},
        "l": lst,
        "c": {"type": "condition", "condition": {"y": 1}},
    }


class _NotWalked(dict):
    """A dict that fails the test when the saved group walks iterate it"""

    def items(self):  # type: ignore[override]
        raise AssertionError("walked")

    def values(self):  # type: ignore[override]
        raise AssertionError("walked")


def test_reduce_payload_skips_group_walks_without_saved_groups():
    payload = {"features": {"f": {"defaultValue": 0, "rules": [
        {"force": 1, "meta": _NotWalked(x=1)},
    ]}}}
    reduced = reduce_payload(payload, {})
    assert reduced["savedGroups"] == {}
    assert reduced["features"]["f"]["rules"][0]["force"] == 1


@pytest.mark.parametrize("bandits, expected", [
    (None, None),
    ({}, {}),
    ({"cb": {"contexts": []}}, {}),
])
def test_reduce_payload_leaves_out_missing_contextual_bandits(bandits, expected):
    payload = {"features": {"f": {"defaultValue": 0}}, "contextualBandits": bandits}
    reduced = reduce_payload(payload, {})
    if expected is None:
        assert "contextualBandits" not in reduced
    else:
        assert reduced["contextualBandits"] == expected
    assert "contextualBandits" not in reduce_payload({"features": {}}, {})


def test_saved_groups_on_long_chains():
    # No recursion, so long chains don't hit the recursion limit
    n = 5000
    chain = {f"g{i}": {"type": "condition", "condition": {"$savedGroup": {"id": f"g{i + 1}"}, "x": i}}
             for i in range(n - 1)}
    chain[f"g{n - 1}"] = {"type": "condition", "condition": {"x": 1}}
    assert _saved_groups_on_cycles(chain) == set()
    ring = {**chain, f"g{n - 1}": {"type": "condition", "condition": {"$savedGroup": {"id": "g0"}}}}
    assert _saved_groups_on_cycles(ring) == set(ring)

    # Referenced through $elemMatch, the whole chain is kept as written
    payload = {
        "features": {"f": {"defaultValue": 0, "rules": [
            {"condition": {"items": {"$elemMatch": {"$savedGroup": {"id": "g0"}}}}, "force": 1},
        ]}},
        "savedGroups": chain,
    }
    assert reduce_payload(payload, {"x": 1})["savedGroups"] == chain


def test_get_path_reads_array_own_keys():
    # Like JS, an array's own keys are its canonical indices and "length"
    assert getPath([5, 6], "1") == 6
    assert getPath({"a": [1, 2]}, "a.length") == 2
    assert getPath({"a": [[1, 2]]}, "a.0.1") == 2
    for path in ("2", "01", "-0", "-1", "+1", " 1", "1.0", "", "len", "count"):
        assert getPath([5, 6], path) is None


@pytest.mark.parametrize("condition, expected", [
    ({"$or": [{"0": 1}]}, True),
    ({"$and": [{"0": 1}, {"length": 1}]}, True),
    ({"$or": [{"length": 2}]}, False),
    ({"$or": [{"1": 1}]}, False),
    ({"$or": [{"01": 1}]}, False),
    ({"$nor": [{"0": 2}]}, True),
    ({"0": 1}, True),
])
def test_logical_elem_match_reads_nested_array_indices(condition, expected):
    attributes = {"x": [[1]]}
    assert evalCondition(attributes, {"x": {"$elemMatch": condition}}) is expected
    # Once x is known, the reducer drops a passing condition and keeps a failing one
    payload = {"features": {"f": {"defaultValue": False, "rules": [
        {"condition": {"x": {"$elemMatch": condition}}, "force": True},
    ]}}}
    rule = reduce_payload(payload, attributes)["features"]["f"]["rules"][0]
    assert rule == ({"force": True} if expected else {"condition": {"$not": {}}, "force": None})


@pytest.mark.parametrize("fields, included, excluded", [
    # A missing field is undefined in JS, which never matches null
    ({}, False, True),
    ({"region": None}, True, False),
    ({"region": "eu"}, False, True),
])
def test_reduce_payload_custom_field_missing_vs_null(fields, included, excluded):
    payload = {"features": {"f": {"defaultValue": True, "metadata": {"customFields": fields}}}}
    flt = {"customFields": {"region": [None]}}
    assert ("f" in reduce_payload(payload, {}, include=flt)["features"]) is included
    assert ("f" in reduce_payload(payload, {}, exclude=flt)["features"]) is excluded


def test_reduce_payload_missing_tags_and_projects_never_match_null():
    payload = {"features": {"f": {"defaultValue": True}}}
    for key in ("tags", "projects"):
        assert "f" not in reduce_payload(payload, {}, include={key: [None]})["features"]
        assert "f" in reduce_payload(payload, {}, exclude={key: [None]})["features"]


@pytest.mark.parametrize("value, expected", [
    (1, "1"),
    (1.0, "1"),
    (1.5, "1.5"),
    (-1.5, "-1.5"),
    (100, "100"),
    (1e21, "1e+21"),
    (10**21, "1e+21"),
    (123456789012345680000.0, "123456789012345680000"),
    (1e-7, "1e-7"),
    (0.000002, "0.000002"),
    (123e-20, "1.23e-18"),
    (1e23, "1e+23"),
    (-0.0, "0"),
    (0, "0"),
    (2**53 + 1, "9007199254740992"),
    (float("nan"), "NaN"),
    (float("inf"), "Infinity"),
    (float("-inf"), "-Infinity"),
    (10**400, "Infinity"),
])
def test_js_number_to_string(value, expected):
    assert _js_number_to_string(value) == expected


@pytest.mark.parametrize("attributes, condition, expected", [
    ({"a": 1.0}, {"a": {"$veq": 1}}, True),
    ({"a": 1}, {"a": {"$veq": 1.0}}, True),
    ({"a": 0.000002}, {"a": {"$vgt": 1.5}}, False),
])
def test_numeric_versions_format_like_js(attributes, condition, expected):
    assert evalCondition(attributes, condition) is expected


@pytest.mark.parametrize("rounding, trap", [
    (decimal.ROUND_HALF_EVEN, None),
    (decimal.ROUND_DOWN, None),
    (decimal.ROUND_HALF_EVEN, decimal.Inexact),
    (decimal.ROUND_HALF_EVEN, decimal.Rounded),
])
def test_numeric_versions_ignore_decimal_context(rounding, trap):
    # The application's decimal context must not change number formatting
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = rounding
        if trap:
            ctx.traps[trap] = True
        assert evalCondition({"a": 1.21}, {"a": {"$veq": 1.24}}) is False
        assert evalCondition({"a": 1.21}, {"a": {"$veq": 1.21}}) is True
        assert _js_number_to_string(123456789.123) == "123456789.123"
        assert _js_number_to_string(1.5e-7) == "1.5e-7"


@pytest.mark.parametrize("attribute, condition, expected", [
    # JS compares JSON.stringify output, so key order matters
    ({"y": 2, "x": 1}, {"x": 1, "y": 2}, False),
    ({"x": 1, "y": 2}, {"x": 1, "y": 2}, True),
    ([{"y": 1, "x": 2}], [{"x": 2, "y": 1}], False),
    # 1.0 and -0.0 serialize as 1 and 0
    ({"x": 1.0}, {"x": 1}, True),
    ([1.0, {"b": -0.0}], [1, {"b": 0}], True),
    # Booleans and numbers serialize differently
    ({"x": True}, {"x": 1}, False),
    ([1], [True], False),
    # Non-finite numbers serialize as null
    ([float("nan")], [None], True),
    ({"x": float("inf")}, {"x": None}, True),
    ({"x": [{}]}, {"x": [{}]}, True),
    # JS orders array-index keys numerically before other keys
    ({"2": "b", "1": "a"}, {"1": "a", "2": "b"}, True),
    ({"10": 1, "9": 2}, {"9": 2, "10": 1}, True),
    ({"x": 1, "1": "a"}, {"1": "a", "x": 1}, True),
    ({"o": {"2": "b", "1": "a"}}, {"o": {"1": "a", "2": "b"}}, True),
    ({"4294967294": 1, "0": 2}, {"0": 2, "4294967294": 1}, True),
    # Keys that aren't canonical indices keep insertion order
    ({"01": 1, "1": 2}, {"1": 2, "01": 1}, True),
    ({"02": 1, "01": 2}, {"01": 2, "02": 1}, False),
    ({"4294967296": 1, "4294967295": 2}, {"4294967295": 2, "4294967296": 1}, False),
    ({"-1": 1, "x": 2}, {"x": 2, "-1": 1}, False),
    ({"\u0661": 1, "x": 2}, {"x": 2, "\u0661": 1}, False),
    # Past Python's int() digit limit, a numeric key is still an ordinary key
    ({"1" * 5000: 1}, {"1" * 5000: 1}, True),
])
def test_literal_object_equality_matches_json_stringify(attribute, condition, expected):
    assert evalCondition({"a": attribute}, {"a": condition}) is expected
    payload = {"features": {"f": {"defaultValue": False, "rules": [
        {"condition": {"a": condition}, "force": True},
    ]}}}
    rule = reduce_payload(payload, {"a": attribute})["features"]["f"]["rules"][0]
    assert rule == ({"force": True} if expected else {"condition": {"$not": {}}, "force": None})


def test_conditions(evalCondition_data):
    _, condition, attributes, expected, savedGroups = (evalCondition_data + [None]*5)[:5]
    assert evalCondition(attributes, condition, savedGroups) == expected


def test_nan_attribute_obeys_ieee_754():
    # JSON can't represent NaN, so this can't live in cases.json. Without
    # the explicit NaN guard in compare(), compare(NaN, NaN) returns 0
    # because both > and < are False — wrongly reporting $eq match.
    # IEEE 754: every comparison involving NaN is False except !=.
    nan = float("nan")
    cond_nan = {"x": nan}

    assert evalCondition({"x": nan}, {"x": {"$eq": nan}}) is False
    assert evalCondition({"x": nan}, {"x": {"$ne": nan}}) is True
    assert evalCondition({"x": nan}, {"x": {"$lt": nan}}) is False
    assert evalCondition({"x": nan}, {"x": {"$lte": nan}}) is False
    assert evalCondition({"x": nan}, {"x": {"$gt": nan}}) is False
    assert evalCondition({"x": nan}, {"x": {"$gte": nan}}) is False
    # NaN attribute vs concrete number: every comparison is False.
    assert evalCondition({"x": nan}, {"x": {"$eq": 5}}) is False
    assert evalCondition({"x": nan}, {"x": {"$lt": 5}}) is False
    assert evalCondition({"x": nan}, {"x": {"$gt": 5}}) is False
    # NaN condition vs concrete attribute: same.
    assert evalCondition({"x": 5}, {"x": {"$eq": nan}}) is False
    assert evalCondition({"x": 5}, {"x": {"$ne": nan}}) is True


def test_padded_version_string_strips_build_metadata():
    plain = paddedVersionString("1.2.3")
    assert paddedVersionString("v1.2.3+build+more.1-2") == plain
    assert paddedVersionString("1.2.3+") == plain
    # Build metadata is everything after the first `+`, even across a newline
    assert paddedVersionString("1.2.3+build\nx") == plain
    assert paddedVersionString("1.2.3+build\n") == plain
    assert paddedVersionString("vv1.2.3") == "v1-    2-    3-~"
    assert paddedVersionString("+build") == ""


def test_padded_version_string_pads_only_ascii_digits():
    assert paddedVersionString("1.0.0-١") == "    1-    0-    0-١"
    assert paddedVersionString("１.２.３") == "１-２-３-~"
    # A non-numeric tag sorts after a numeric one, as in JS
    assert evalCondition({"v": "1.0.0-١"}, {"v": {"$vgt": "1.0.0-10"}}) is True


def test_padded_version_string_is_linear_on_many_pluses():
    # The old `(^v|\+.*$)` regex took several seconds on this input
    input = "+" * 100_000 + "\nx"
    start = perf_counter()
    assert paddedVersionString(input) == ""
    assert perf_counter() - start < 1


def test_version_comparison_normalizes_unhashable_values():
    assert paddedVersionString(["1.2.3"]) == paddedVersionString("0")
    assert paddedVersionString({"version": "1.2.3"}) == paddedVersionString("0")

    assert evalCondition(
        {"version": ["1.2.3"]},
        {"version": {"$vgt": "1.0.0"}},
    ) is False
    # An object condition value is not a version, so it never matches
    assert evalCondition(
        {"version": "1.0.0"},
        {"version": {"$vgt": {"version": "0.9.0"}}},
    ) is False


def test_decrypt(decrypt_data):
    _, encrypted, key, expected = decrypt_data
    try:
        assert (decrypt(encrypted, key)) == expected
    except Exception:
        assert (expected) is None


def test_feature(feature_data):
    _, ctx, key, expected = feature_data
    gb = GrowthBook(**ctx)
    res = gb.eval_feature(key)

    if "experiment" in expected:
        expected["experiment"] = Experiment(**expected["experiment"]).to_dict()

    actual = res.to_dict()

    assert actual == expected
    gb.destroy()


def test_contextual_bandit(contextualBandit_data):
    _, ctx, key, expected = contextualBandit_data
    gb = GrowthBook(**ctx)
    res = gb.eval_feature(key)

    if "experiment" in expected:
        expected["experiment"] = Experiment(**expected["experiment"]).to_dict()

    actual = res.to_dict()

    assert actual == expected
    gb.destroy()


def test_tracking_calls(trackingCalls_data):
    # trackingCalls is a Python-local cases.json extension pending upstream
    # adoption — no SDK's shared spec asserts tracking/usage callbacks today.
    # The corpus freshness checker lists it in KEYS_TO_DIFF: its cases show
    # up as never-failing extras now, and get drift-checked automatically
    # once the JS corpus adopts the section.
    _, ctx, key, expected_tracking, expected_usage = trackingCalls_data
    tracked, usage = [], []
    gb = GrowthBook(
        on_experiment_viewed=lambda experiment, result, user_context: tracked.append(
            [experiment.key, result.variationId]
        ),
        on_feature_usage=lambda k, result, user_context: usage.append(k),
        **ctx,
    )
    gb.eval_feature(key)
    assert tracked == expected_tracking
    assert usage == expected_usage
    gb.destroy()


def test_run(run_data):
    _, ctx, exp, value, inExperiment, hashUsed = run_data
    gb = GrowthBook(**ctx)

    res = gb.run(Experiment(**exp))
    assert res.value == value
    assert res.inExperiment == inExperiment
    assert res.hashUsed == hashUsed

    gb.destroy()


def test_stickyBucket(stickyBucket_data):
    _, ctx, initial_docs, key, expected_result, expected_docs = stickyBucket_data
    # Just use the interface directly, which passes and doesn't persist anywhere
    service = InMemoryStickyBucketService()

    for doc in initial_docs:
        service.save_assignments(doc)

    ctx['sticky_bucket_service'] = service

    if 'stickyBucketIdentifierAttributes' in ctx:
        ctx['sticky_bucket_identifier_attributes'] = ctx['stickyBucketIdentifierAttributes']
        ctx.pop('stickyBucketIdentifierAttributes')

    if 'stickyBucketAssignmentDocs' in ctx:
        service.docs = ctx['stickyBucketAssignmentDocs']
        ctx.pop('stickyBucketAssignmentDocs')

    gb = GrowthBook(**ctx)
    res = gb.eval_feature(key)
    
    if not res.experimentResult:
      assert None == expected_result
    else:
        assert res.experimentResult.to_dict() == expected_result

    # Ignore extra docs in service, just make sure each expected one matches
    for key, value in expected_docs.items():
        assert service.docs[key] == value

    service.destroy()
    gb.destroy()


def getTrackingMock(gb: GrowthBook):
    calls = []

    def track(experiment, result, user_context):
        return calls.append([experiment, result, user_context])

    gb._trackingCallback = track
    return lambda: calls


def test_tracking():
    gb = GrowthBook(attributes={"id": "1"})

    getMockedCalls = getTrackingMock(gb)

    exp1 = Experiment(
        key="my-tracked-test",
        variations=[0, 1],
    )
    exp2 = Experiment(
        key="my-other-tracked-test",
        variations=[0, 1],
    )

    res1 = gb.run(exp1)
    gb.run(exp1)
    gb.run(exp1)
    res4 = gb.run(exp2)
    gb._attributes = {"id": "2"}
    res5 = gb.run(exp2)

    calls = getMockedCalls()
    assert len(calls) == 3
    # validate experiment and result only
    assert calls[0][0] == exp1 and calls[0][1] == res1
    assert calls[1][0] == exp2 and calls[1][1] == res4
    assert calls[2][0] == exp2 and calls[2][1] == res5

    gb.destroy()


def test_tracking_callback_arg_deprecated():
    def track(experiment, result, user_context):
        pass

    with pytest.warns(DeprecationWarning, match="trackingCallback is deprecated"):
        gb = GrowthBook(trackingCallback=track)
    assert gb._trackingCallback is track
    gb.destroy()

    # The replacement argument must not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        gb2 = GrowthBook(on_experiment_viewed=track)
    assert gb2._trackingCallback is track
    gb2.destroy()


def test_feature_usage_callback():
    """Test that feature usage callback is called correctly"""
    calls = []
    
    def feature_usage_cb(key, result, user_context):
        calls.append([key, result, user_context])
    
    gb = GrowthBook(
        attributes={"id": "1"},
        on_feature_usage=feature_usage_cb,
        features={
            "feature-1": Feature(defaultValue=True),
            "feature-2": Feature(defaultValue=False),
            "feature-3": Feature(
                defaultValue="blue",
                rules=[
                    FeatureRule(force="red", condition={"id": "1"})
                ]
            ),
        }
    )
    
    # Test eval_feature
    result1 = gb.eval_feature("feature-1")
    assert len(calls) == 1
    assert calls[0][0] == "feature-1"
    assert calls[0][1].value is True
    assert calls[0][1].source == "defaultValue"
    assert calls[0][2].attributes == {"id": "1"}
    
    # Test is_on
    gb.is_on("feature-2")
    assert len(calls) == 2
    assert calls[1][0] == "feature-2"
    assert calls[1][1].value is False
    assert calls[1][2].attributes == {"id": "1"}
    
    # Test get_feature_value
    value = gb.get_feature_value("feature-3", "blue")
    assert len(calls) == 3
    assert calls[2][0] == "feature-3"
    assert calls[2][1].value == "red"
    assert value == "red"
    assert calls[2][2].attributes == {"id": "1"}
    
    # Test is_off
    gb.is_off("feature-1")
    assert len(calls) == 4
    assert calls[3][0] == "feature-1"
    assert calls[3][2].attributes == {"id": "1"}
    
    # Calling same feature multiple times should trigger callback each time
    gb.eval_feature("feature-1")
    gb.eval_feature("feature-1")
    assert len(calls) == 6
    
    gb.destroy()


def test_feature_usage_callback_error_handling():
    """Test that feature usage callback errors are handled gracefully"""
    
    def failing_callback(key, result, user_context):
        raise Exception("Callback error")
    
    gb = GrowthBook(
        attributes={"id": "1"},
        on_feature_usage=failing_callback,
        features={
            "feature-1": Feature(defaultValue=True),
        }
    )
    
    # Should not raise an error even if callback fails
    result = gb.eval_feature("feature-1")
    assert result.value is True
    
    # Should work with is_on as well
    assert gb.is_on("feature-1") is True
    
    gb.destroy()


@pytest.mark.parametrize("user_id", [True, False, 0, 0.0, "", None, [], ["1"], {}, {"a": 1}, float("inf"), 10**400])
def test_unhashable_ids_use_the_fallback_attribute(user_id):
    # Only non-empty strings and finite non-zero numbers identify a user (as
    # in JS); anything else counts as missing and the fallback is used
    exp = Experiment(key="my-test", variations=[0, 1], fallbackAttribute="deviceId")
    # destroy() clears the attributes dict it was given, so each instance gets a copy
    attributes = {"id": user_id, "deviceId": "d1"}

    # Without sticky bucketing, experiments ignore the fallback attribute
    gb = GrowthBook(attributes=dict(attributes))
    res = gb.run(exp)
    assert (res.inExperiment, res.hashUsed) == (False, False)
    gb.destroy()

    gb = GrowthBook(attributes=dict(attributes), sticky_bucket_service=InMemoryStickyBucketService())
    res = gb.run(exp)
    assert (res.inExperiment, res.hashAttribute, res.hashValue) == (True, "deviceId", "d1")
    gb.destroy()

    # Rollouts use the rule's fallback attribute only with sticky bucketing on, like JS
    features = {"f": {"defaultValue": "off", "rules": [
        {"force": "on", "coverage": 1, "hashAttribute": "id", "fallbackAttribute": "deviceId"},
    ]}}
    gb = GrowthBook(attributes=dict(attributes), features=features)
    assert gb.eval_feature("f").source == "defaultValue"
    gb.destroy()
    gb = GrowthBook(
        attributes=dict(attributes), features=features, sticky_bucket_service=InMemoryStickyBucketService()
    )
    assert gb.eval_feature("f").source == "force"
    gb.destroy()
    gb = GrowthBook(attributes={"id": user_id}, features=features)
    assert gb.eval_feature("f").source == "defaultValue"
    gb.destroy()


def test_numeric_ids_hash_like_js_strings():
    # A number hashes like JS String(number): 1.0 like "1", 1.5 like "1.5"
    def bucket(user_id):
        gb = GrowthBook(attributes={"id": user_id})
        res = gb.run(Experiment(key="k", variations=[0, 1]))
        gb.destroy()
        return res.bucket
    assert bucket(1.0) == bucket(1) == bucket("1")
    assert bucket(1.5) == bucket("1.5")


def test_hash_uses_utf16_code_units():
    # JS hashes UTF-16 code units, so an astral character is two units
    # Expected values from the JS SDK
    assert gbhash("", "😀", 2) == 0.4971
    assert gbhash("", "josé", 1) == 0.586


def test_filters_exclude_users_without_a_hash_value():
    # Like JS, a user with no hash value is filtered out of a filtered experiment
    exp = Experiment(key="k", variations=[0, 1],
                     filters=[{"attribute": "company", "seed": "s", "ranges": [[0, 1]]}])
    gb = GrowthBook(attributes={"id": "1"})
    assert gb.run(exp).inExperiment is False
    gb.destroy()


def test_string_ordering_uses_utf16_code_units():
    # "😀" is the surrogate pair D83D DE00, which sorts below U+FFFF in JS
    assert evalCondition({"x": "😀"}, {"x": {"$lt": "￿"}}) is True
    assert evalCondition({"x": "￿"}, {"x": {"$gt": "😀"}}) is True


@pytest.mark.parametrize("value, on", [
    ([], True), ({}, True), ("off", True), ("0", True), (0.0, False), (0, False),
    ("", False), (False, False), (None, False), (float("nan"), False),
])
def test_feature_on_follows_js_truthiness(value, on):
    gb = GrowthBook(features={"f": {"defaultValue": value}})
    res = gb.eval_feature("f")
    assert (res.on, res.off) == (on, not on)
    gb.destroy()


def test_handles_weird_experiment_values():
    gb = GrowthBook(attributes={"id": "1"})

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
                include=lambda: 1 / 0,
            )
        ).inExperiment
        is False
    )

    # Should fail gracefully
    gb._trackingCallback = lambda experiment, result: 1 / 0
    assert gb.run(Experiment(key="my-test", variations=[0, 1])).value == 1

    gb.subscribe(lambda: 1 / 0)
    assert gb.run(Experiment(key="my-new-test", variations=[0, 1])).value == 0

    gb.destroy()


def test_empty_variations_rule_serves_default():
    """A rule with an empty variations list is a malformed payload: the JS SDK
    reads `undefined` as the clamped variation's value, marks the result not
    in-experiment, and serves the feature default. Python used to raise an
    uncaught IndexError instead."""
    gb = GrowthBook(
        attributes={"id": "1"},
        features={"f": {"defaultValue": "x", "rules": [{"key": "exp", "variations": []}]}},
    )
    res = gb.eval_feature("f")
    assert res.value == "x"
    assert res.source == "defaultValue"

    # Same guard for the public run() API.
    result = gb.run(Experiment(key="direct", variations=[]))
    assert result.inExperiment is False
    assert result.value is None
    gb.destroy()


def test_empty_contextual_variations_rule_serves_default():
    """Same malformed shape through the contextual bandit door
    (`contextualVariations: []`)."""
    gb = GrowthBook(
        attributes={"id": "1"},
        features={"f": {"defaultValue": "x", "rules": [{
            "key": "exp", "seed": "s", "hashVersion": 2, "hashAttribute": "id",
            "contextualVariations": [], "weights": [], "contextualBanditRef": "cb1",
        }]}},
        contextualBandits={"cb1": {"contexts": []}},
    )
    res = gb.eval_feature("f")
    assert res.value == "x"
    assert res.source == "defaultValue"
    gb.destroy()


def test_meta_shorter_than_variations_does_not_crash():
    """A meta list shorter than the variations list is a malformed payload:
    the missing entry reads as absent (result key falls back to the variation
    id) instead of raising IndexError. Deliberately stricter than the JS SDK,
    which crashes reading `.key` off undefined here."""
    gb = GrowthBook(
        attributes={"id": "1"},
        features={"m": {"defaultValue": "x", "rules": [{
            "key": "exp-meta", "variations": ["a", "b"], "weights": [0, 1],
            "meta": [{"key": "control"}],
        }]}},
    )
    res = gb.eval_feature("m")
    assert res.value == "b"
    assert res.experimentResult.variationId == 1
    assert res.experimentResult.key == "1"
    gb.destroy()


def test_experiment_to_dict_preserves_explicit_zero_coverage():
    # `or 1` would coerce a real coverage of 0 to 1; None still reads as
    # full coverage. Serialized dicts are forwarded (deferred tracking),
    # so the distinction is externally visible.
    assert Experiment(key="e", variations=[0, 1], coverage=0).to_dict()["coverage"] == 0
    assert Experiment(key="e", variations=[0, 1]).to_dict()["coverage"] == 1


def test_feature_rule_to_dict_preserves_null_force():
    # cases.json covers evaluating a rule that forces null; this covers the
    # object form, which must not turn into a rule with no `force` when dumped.
    assert FeatureRule(force=None).to_dict()["force"] is None
    assert FeatureRule(**FeatureRule(force=None).to_dict()).is_force_rule
    assert "force" not in FeatureRule(variations=[0, 1]).to_dict()


def test_custom_fields_parsed_from_api_dict():
    # The API delivers experiment Custom Fields as a flat dict.
    exp = Experiment(
        **{
            "key": "my-experiment",
            "variations": ["control", "variant"],
            "customFields": {"cfl_abc123": "My custom field", "cfl_def456": 42},
        }
    )
    assert exp.customFields == {"cfl_abc123": "My custom field", "cfl_def456": 42}
    assert exp.to_dict()["customFields"] == {
        "cfl_abc123": "My custom field",
        "cfl_def456": 42,
    }


def test_custom_fields_default_when_absent():
    exp = Experiment(key="my-experiment", variations=["control", "variant"])
    assert exp.customFields == {}
    # Empty custom fields are omitted from the serialized dict.
    assert "customFields" not in exp.to_dict()


def test_custom_fields_public_init():
    exp = Experiment(
        key="my-experiment",
        variations=["control", "variant"],
        customFields={"cfl_xyz": "hello"},
    )
    assert exp.customFields == {"cfl_xyz": "hello"}


def test_skip_all_experiments_flag():
    """Test that skip_all_experiments flag prevents users from being put into experiments"""
    
    # Test with skip_all_experiments=True
    gb_skip = GrowthBook(
        attributes={"id": "1"},
        skip_all_experiments=True,
        features={
            "feature-with-experiment": Feature(
                defaultValue="control",
                rules=[
                    FeatureRule(
                        key="exp-123",
                        variations=["control", "variation"],
                        weights=[0.5, 0.5]
                    )
                ]
            )
        }
    )
    
    # User should NOT be in experiment due to skip_all_experiments flag
    result = gb_skip.eval_feature("feature-with-experiment")
    assert result.value == "control"  # Should get default value
    assert result.source == "defaultValue"
    assert result.experiment is None  # No experiment should be assigned
    assert result.experimentResult is None
    
    # Test running experiment directly
    exp = Experiment(key="direct-exp", variations=["a", "b"])
    exp_result = gb_skip.run(exp)
    assert exp_result.inExperiment is False
    assert exp_result.value == "a"  # Should get first variation (control)
    
    gb_skip.destroy()
    
    # Test with skip_all_experiments=False (default behavior)
    gb_normal = GrowthBook(
        attributes={"id": "1"},
        skip_all_experiments=False,  # explicit False
        features={
            "feature-with-experiment": Feature(
                defaultValue="control",
                rules=[
                    FeatureRule(
                        key="exp-123",
                        variations=["control", "variation"],
                        weights=[0.5, 0.5]
                    )
                ]
            )
        }
    )
    
    # User SHOULD be in experiment normally
    result_normal = gb_normal.eval_feature("feature-with-experiment")
    # With id="1", this user should be assigned a variation
    assert result_normal.value in ["control", "variation"]
    assert result_normal.source == "experiment"
    
    gb_normal.destroy()

def test_force_variation():
    gb = GrowthBook(attributes={"id": "6"})
    exp = Experiment(key="forced-test", variations=[0, 1])
    assert gb.run(exp).value == 0

    getMockedCalls = getTrackingMock(gb)

    gb._overrides = {
        "forced-test": {
            "force": 1,
        },
    }
    assert gb.run(exp).value == 1

    calls = getMockedCalls()
    assert len(calls) == 0

    gb.destroy()


def test_uses_overrides():
    gb = GrowthBook(
        attributes={"id": "1"},
        overrides={
            "my-test": {
                "coverage": 0.01,
            },
        },
    )

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
            )
        ).inExperiment
        is False
    )

    gb._overrides = {
        "my-test": {
            "url": r"^\\/path",
        },
    }

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
            )
        ).inExperiment
        is False
    )

    gb.destroy()


def test_filters_user_groups():
    gb = GrowthBook(
        attributes={"id": "123"},
        groups={
            "alpha": True,
            "beta": True,
            "internal": False,
            "qa": False,
        },
    )

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
                groups=["internal", "qa"],
            )
        ).inExperiment
        is False
    )

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
                groups=["internal", "qa", "beta"],
            )
        ).inExperiment
        is True
    )

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
            )
        ).inExperiment
        is True
    )

    gb.destroy()


@pytest.mark.parametrize("user_groups, experiment_groups, expected", [
    ({}, ["internal"], False),
    ({"beta": True}, ["internal"], False),
    ({"beta": True}, ["internal", "beta"], True),
    ({"beta": True}, ["beta", "internal"], True),
])
def test_user_without_an_entry_for_a_group_is_not_in_it(user_groups, experiment_groups, expected):
    gb = GrowthBook(attributes={"id": "123"}, groups=user_groups)
    try:
        result = gb.run(Experiment(key="my-test", variations=[0, 1], groups=experiment_groups))
        assert result.inExperiment is expected
    finally:
        gb.destroy()


def test_runs_custom_include_callback():
    gb = GrowthBook(user={"id": "1"})
    assert (
        gb.run(
            Experiment(key="my-test", variations=[0, 1], include=lambda: False)
        ).inExperiment
        is False
    )

    gb.destroy()


def test_supports_custom_user_hash_keys():
    gb = GrowthBook(attributes={"id": "1", "company": "abc"})

    exp = Experiment(key="my-test", variations=[0, 1], hashAttribute="company")

    res = gb.run(exp)

    assert res.hashAttribute == "company"
    assert res.hashValue == "abc"

    gb.destroy()


def test_querystring_force_disabled_tracking():
    gb = GrowthBook(
        attributes={"id": "1"},
        url="http://example.com?forced-test-qs=1",
    )
    getMockedCalls = getTrackingMock(gb)

    exp = Experiment(
        key="forced-test-qs",
        variations=[0, 1],
    )
    gb.run(exp)

    calls = getMockedCalls()
    assert len(calls) == 0


def test_url_targeting():
    gb = GrowthBook(
        attributes={"id": "1"},
        url="http://example.com",
    )

    exp = Experiment(
        key="my-test",
        variations=[0, 1],
        url="^\\/post\\/[0-9]+",
    )

    res = gb.run(exp)
    assert res.inExperiment is False
    assert res.value == 0

    gb._url = "http://example.com/post/123"
    res = gb.run(exp)
    assert res.inExperiment is True
    assert res.value == 1

    exp.url = "http:\\/\\/example.com\\/post\\/[0-9]+"
    res = gb.run(exp)
    assert res.inExperiment is True
    assert res.value == 1

    gb.destroy()


def test_invalid_url_regex():
    gb = GrowthBook(
        attributes={"id": "1"},
        overrides={
            "my-test": {
                "url": "???***[)",
            },
        },
        url="http://example.com",
    )

    assert (
        gb.run(
            Experiment(
                key="my-test",
                variations=[0, 1],
            )
        ).value
        == 1
    )

    gb.destroy()


def test_ignores_draft_experiments():
    gb = GrowthBook(attributes={"id": "1"})
    exp = Experiment(
        key="my-test",
        status="draft",
        variations=[0, 1],
    )

    res1 = gb.run(exp)
    gb._url = "http://example.com/?my-test=1"
    res2 = gb.run(exp)

    assert res1.inExperiment is False
    assert res1.hashUsed is False
    assert res1.value == 0
    assert res2.inExperiment is True
    assert res2.hashUsed is False
    assert res2.value == 1

    gb.destroy()


def test_ignores_stopped_experiments_unless_forced():
    gb = GrowthBook(attributes={"id": "1"})
    expLose = Experiment(
        key="my-test",
        status="stopped",
        variations=[0, 1, 2],
    )
    expWin = Experiment(
        key="my-test",
        status="stopped",
        variations=[0, 1, 2],
        force=2,
    )

    res1 = gb.run(expLose)
    res2 = gb.run(expWin)

    assert res1.value == 0
    assert res1.inExperiment is False
    assert res2.value == 2
    assert res2.inExperiment is True

    gb.destroy()


fired = {}


def flagSubscription(experiment, result):
    fired["value"] = True


def hasFired():
    return fired.get("value", False)


def resetFiredFlag():
    fired["value"] = False


def test_destroy_removes_subscriptions():
    gb = GrowthBook(user={"id": "1"})

    resetFiredFlag()
    gb.subscribe(flagSubscription)

    gb.run(
        Experiment(
            key="my-test",
            variations=[0, 1],
        )
    )

    assert hasFired() is True

    resetFiredFlag()
    gb.destroy()

    gb.run(
        Experiment(
            key="my-other-test",
            variations=[0, 1],
        )
    )

    assert hasFired() is False

    gb.destroy()


def test_fires_subscriptions_correctly():
    gb = GrowthBook(
        user={
            "id": "1",
        },
    )

    resetFiredFlag()
    unsubscriber = gb.subscribe(flagSubscription)

    assert hasFired() is False

    exp = Experiment(
        key="my-test",
        variations=[0, 1],
    )

    # Should fire when user is put in an experiment
    gb.run(exp)
    assert hasFired() is True

    # Does not fire if nothing has changed
    resetFiredFlag()
    gb.run(exp)
    assert hasFired() is False

    # Does not fire after unsubscribed
    unsubscriber()
    gb.run(
        Experiment(
            key="other-test",
            variations=[0, 1],
        )
    )

    assert hasFired() is False

    gb.destroy()


def test_subscription_can_unsubscribe_itself():
    gb = GrowthBook(attributes={"id": "user-1"})
    calls = []
    observed = []

    def once(experiment, result):
        calls.append((experiment.key, result))
        unsubscribe()

    unsubscribe = gb.subscribe(once)
    gb.subscribe(lambda experiment, result: observed.append((experiment.key, result)))
    try:
        first = gb.run(Experiment(key="first", variations=[0, 1]))
        second = gb.run(Experiment(key="second", variations=[0, 1]))

        assert first.inExperiment is True
        assert second.inExperiment is True
        assert calls == [("first", first)]
        assert observed == [("first", first), ("second", second)]
    finally:
        gb.destroy()


def test_subscription_can_destroy_growthbook():
    gb = GrowthBook(attributes={"id": "user-1"})
    calls = []

    def destroy(experiment, result):
        calls.append((experiment.key, result))
        gb.destroy()

    gb.subscribe(destroy)
    try:
        result = gb.run(Experiment(key="first", variations=[0, 1]))
        gb.run(Experiment(key="second", variations=[0, 1]))

        assert result.inExperiment is True
        assert calls == [("first", result)]
    finally:
        gb.destroy()


def test_subscription_added_during_notification_waits_for_next_change():
    gb = GrowthBook(attributes={"id": "user-1"})
    calls = []

    def added(experiment, result):
        calls.append(experiment.key)

    gb.subscribe(lambda experiment, result: gb.subscribe(added))
    try:
        first = Experiment(key="first", variations=[0, 1])
        assert gb.run(first).inExperiment is True
        assert calls == []

        gb.run(first)
        assert calls == []

        assert gb.run(Experiment(key="second", variations=[0, 1])).inExperiment is True
        assert calls == ["second"]
    finally:
        gb.destroy()


def test_subscription_error_does_not_prevent_other_notifications():
    gb = GrowthBook(attributes={"id": "user-1"})
    calls = []

    def raises(experiment, result):
        raise ValueError("subscriber failed")

    gb.subscribe(raises)
    gb.subscribe(lambda experiment, result: calls.append(result))
    try:
        result = gb.run(Experiment(key="first", variations=[0, 1]))
        assert result.inExperiment is True
        assert calls == [result]
    finally:
        gb.destroy()


def test_stores_assigned_variations_in_the_user():
    gb = GrowthBook(
        attributes={
            "id": "1",
        },
    )

    gb.run(Experiment(key="my-test", variations=[0, 1]))
    gb.run(Experiment(key="my-test-3", variations=[0, 1]))

    assigned = gb.get_all_results()
    assignedArr = []

    for e in assigned:
        assignedArr.append({"key": e, "variation": assigned[e]["result"].variationId})

    assert len(assignedArr) == 2
    assert assignedArr[0]["key"] == "my-test"
    assert assignedArr[0]["variation"] == 1
    assert assignedArr[1]["key"] == "my-test-3"
    assert assignedArr[1]["variation"] == 0

    gb.destroy()


def test_getters_setters():
    gb = GrowthBook()

    feat = Feature(defaultValue="yes", rules=[FeatureRule(force="no")])
    featuresInput = {"feature-1": feat.to_dict()}
    attributes = {"id": "123", "url": "/"}

    gb.set_features(featuresInput)
    gb.set_attributes(attributes)

    featuresOutput = {k: v.to_dict() for (k, v) in gb.get_features().items()}

    assert featuresOutput == featuresInput
    assert attributes == gb.get_attributes()

    newAttrs = {"url": "/hello"}
    gb.set_attributes(newAttrs)
    assert newAttrs == gb.get_attributes()

    gb.destroy()


def test_return_ruleid_when_evaluating_a_feature():
    gb = GrowthBook(
        features={"feature": {"defaultValue": 0, "rules": [{"force": 1, "id": "foo"}]}}
    )
    assert gb.eval_feature("feature").ruleId == "foo"
    gb.destroy()


def test_feature_methods():
    gb = GrowthBook(
        features={
            "featureOn": {"defaultValue": 12},
            "featureNone": {"defaultValue": None},
            "featureOff": {"defaultValue": 0},
        }
    )

    assert gb.is_on("featureOn") is True
    assert gb.is_off("featureOn") is False
    assert gb.get_feature_value("featureOn", 15) == 12

    assert gb.is_on("featureOff") is False
    assert gb.is_off("featureOff") is True
    assert gb.get_feature_value("featureOff", 10) == 0

    assert gb.is_on("featureNone") is False
    assert gb.is_off("featureNone") is True
    assert gb.get_feature_value("featureNone", 10) == 10

    gb.destroy()


class MockHttpResp:
    def __init__(self, status: int, data: str) -> None:
        self.status = status
        self.data = data.encode("utf-8")
        self.headers = {}  # Add headers attribute for ETag support


def test_feature_repository(mocker):
    m = mocker.patch.object(feature_repo, "_get")
    expected = {"features": {"feature": {"defaultValue": 5}}}
    m.return_value = MockHttpResp(200, json.dumps(expected))
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")

    # Updated assertion to account for headers parameter
    assert m.call_count == 1
    call_args = m.call_args[0]
    assert call_args[0] == "https://cdn.growthbook.io/api/features/sdk-abc123"
    assert features == expected

    # Uses in-memory cache for the 2nd call
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")
    assert m.call_count == 1
    assert features == expected

    # Does a new request if cache entry is expired
    feature_repo.cache.cache["https://cdn.growthbook.io::sdk-abc123"].expires = (
        time() - 10
    )
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")
    assert m.call_count == 2
    assert features == expected

    feature_repo.clear_cache()


def test_feature_repository_error(mocker):
    m = mocker.patch.object(feature_repo, "_get")
    m.return_value = MockHttpResp(400, "400 Error")
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")

    # Updated assertion to account for headers parameter
    assert m.call_count == 1
    call_args = m.call_args[0]
    assert call_args[0] == "https://cdn.growthbook.io/api/features/sdk-abc123"
    assert features is None

    # Does not cache errors
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")
    assert m.call_count == 2
    assert features is None

    # Handles broken JSON response
    m.return_value = MockHttpResp(200, "{'corrupted':6('4")
    features = feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")
    assert m.call_count == 3
    assert features is None

    feature_repo.clear_cache()


def test_feature_repository_encrypted(mocker):
    m = mocker.patch.object(feature_repo, "_get")
    m.return_value = MockHttpResp(
        200,
        json.dumps(
            {
                "features": {},
                "encryptedFeatures": "m5ylFM6ndyOJA2OPadubkw==.Uu7ViqgKEt/dWvCyhI46q088PkAEJbnXKf3KPZjf9IEQQ+A8fojNoxw4wIbPX3aj",
            }
        ),
    )
    features = feature_repo.load_features(
        "https://cdn.growthbook.io", "sdk-abc123", "Zvwv/+uhpFDznZ6SX28Yjg=="
    )

    # Updated assertion to account for headers parameter
    assert m.call_count == 1
    call_args = m.call_args[0]
    assert call_args[0] == "https://cdn.growthbook.io/api/features/sdk-abc123"
    assert features == {"features": {"feature": {"defaultValue": True}}}

    feature_repo.clear_cache()

    # Raises exception if missing decryption key
    with pytest.raises(Exception):
        feature_repo.load_features("https://cdn.growthbook.io", "sdk-abc123")


def test_load_features(mocker):
    m = mocker.patch.object(feature_repo, "_get")
    m.return_value = MockHttpResp(
        200, json.dumps({"features": {"feature": {"defaultValue": 5}}})
    )

    gb = GrowthBook(api_host="https://cdn.growthbook.io", client_key="sdk-abc123")

    assert m.call_count == 0

    gb.load_features()
    # Updated assertion to account for headers parameter
    assert m.call_count == 1
    call_args = m.call_args[0]
    assert call_args[0] == "https://cdn.growthbook.io/api/features/sdk-abc123"

    assert gb.get_features()["feature"].to_dict() == {"defaultValue": 5, "rules": []}

    feature_repo.clear_cache()
    gb.destroy()


def test_loose_unmarshalling(mocker):
    m = mocker.patch.object(feature_repo, "_get")
    m.return_value = MockHttpResp(200, json.dumps({
        "features": {
            "feature": {
                "defaultValue": 5,
                "rules": [
                    {
                        "condition": {"country": "US"},
                        "force": 3,
                        "hashVersion": 1,
                        "unknown": "foo"
                    },
                    {
                        "key": "my-exp",
                        "hashVersion": 2,
                        "variations": [0, 1],
                        "meta": [
                            {
                                "key": "control",
                                "unknown": "foo"
                            },
                            {
                                "key": "variation1",
                                "unknown": "foo"
                            }
                        ],
                        "filters": [
                            {
                                "seed": "abc123",
                                "ranges": [[0, 0.0001]],
                                "hashVersion": 2,
                                "attribute": "id",
                                "unknown": "foo"
                            }
                        ]
                    },
                    {
                        "unknownRuleType": "foo"
                    }
                ],
                "unknown": "foo"
            }
        },
        "unknown": "foo"
    }))

    gb = GrowthBook(api_host="https://cdn.growthbook.io", client_key="sdk-abc123")

    assert m.call_count == 0

    gb.load_features()
    # Updated assertion to account for headers parameter
    assert m.call_count == 1
    call_args = m.call_args[0]
    assert call_args[0] == "https://cdn.growthbook.io/api/features/sdk-abc123"

    assert gb.get_features()["feature"].to_dict() == {
        "defaultValue": 5,
        "rules": [
            {
                "condition": {"country": "US"},
                "force": 3,
                "hashVersion": 1
            },
            {
                "key": "my-exp",
                "hashVersion": 2,
                "variations": [0, 1],
                "meta": [
                    {
                        "key": "control",
                        "unknown": "foo"
                    },
                    {
                        "key": "variation1",
                        "unknown": "foo"
                    }
                ],
                "filters": [
                    {
                        "seed": "abc123",
                        "ranges": [[0, 0.0001]],
                        "hashVersion": 2,
                        "attribute": "id",
                        "unknown": "foo"
                    }
                ]
            },
            {
                "hashVersion": 1
            }
        ]
    }

    value = gb.get_feature_value("feature", -1)
    assert value == 5

    feature_repo.clear_cache()
    gb.destroy()


def test_async_sticky_bucket_service_rejected_by_sync_client():
    from growthbook import AbstractAsyncStickyBucketService

    class AsyncService(AbstractAsyncStickyBucketService):
        async def get_assignments(self, attributeName, attributeValue):
            return None

        async def save_assignments(self, doc):
            pass

    with pytest.raises(ValueError, match="GrowthBookClient"):
        GrowthBook(sticky_bucket_service=AsyncService())


def test_sticky_bucket_service(mocker):
    # Start forcing everyone to variation1
    features = {
        "feature": {
            "defaultValue": 5,
            "rules": [{
                "key": "exp",
                "variations": [0, 1],
                "weights": [0, 1],
                "meta": [
                    {"key": "control"},
                    {"key": "variation1"}
                ]
            }]
        },
    }

    service = InMemoryStickyBucketService()
    gb = GrowthBook(
        sticky_bucket_service=service,
        attributes={
            "id": "1"
        },
        features=features
    )

    assert gb.get_feature_value("feature", -1) == 1
    assert service.get_assignments("id", "1") == {
        "attributeName": "id",
        "attributeValue": "1",
        "assignments": {
            "exp__0": "variation1"
        }
    }

    logger.debug("Change weights and ensure old user still gets variation")
    features["feature"]["rules"][0]["weights"] = [1, 0]
    gb.set_features(features)
    assert gb.get_feature_value("feature", -1) == 1

    logger.debug("New GrowthBook instance should also get variation")
    gb2 = GrowthBook(
        sticky_bucket_service=service,
        attributes={
            "id": "1"
        },
        features=features
    )
    assert gb2.get_feature_value("feature", -1) == 1
    gb2.destroy()

    logger.debug("New users should get control")
    gb.set_attributes({"id": "2"})
    assert gb.get_feature_value("feature", -1) == 0

    logger.debug("Bumping bucketVersion, should reset sticky buckets")
    gb.set_attributes({"id": "1"})
    features["feature"]["rules"][0]["bucketVersion"] = 1
    gb.set_features(features)
    assert gb.get_feature_value("feature", -1) == 0

    assert service.get_assignments("id", "1") == {
        "attributeName": "id",
        "attributeValue": "1",
        "assignments": {
            "exp__0": "variation1",
            "exp__1": "control"
        }
    }
    gb.destroy()
    service.destroy()


def test_ttl_automatic_feature_refresh(mocker):
    """Test that GrowthBook instances automatically get updated features when cache expires during evaluation"""
    # Mock responses to simulate feature flag changes
    mock_responses = [
        {"features": {"test_feature": {"defaultValue": False}}, "savedGroups": {}},
        {"features": {"test_feature": {"defaultValue": True}}, "savedGroups": {}}
    ]
    
    call_count = 0
    def mock_fetch_features(api_host, client_key, decryption_key=""):
        nonlocal call_count
        response = mock_responses[min(call_count, len(mock_responses) - 1)]
        call_count += 1
        return response
    
    # Clear cache and mock the fetch method
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', side_effect=mock_fetch_features)
    
    # Create GrowthBook instance with short TTL
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        cache_ttl=1  # 1 second TTL for testing
    )
    
    try:
        # Initial evaluation - should trigger first load
        assert gb.is_on('test_feature') == False
        assert call_count == 1
        
        # Manually expire the cache by setting expiry time to past
        cache_key = "https://cdn.growthbook.io::test-key"
        if hasattr(feature_repo.cache, 'cache') and cache_key in feature_repo.cache.cache:
            feature_repo.cache.cache[cache_key].expires = time() - 10
        
        # Next evaluation should automatically refresh cache and update features
        assert gb.is_on('test_feature') == True
        assert call_count == 2
        
    finally:
        gb.destroy()
        feature_repo.clear_cache()


def test_sticky_bucket_refresh_does_not_reload_features(mocker):
    """refresh_sticky_buckets() must not trigger redundant feature reloads.

    Regression: _get_sticky_bucket_attributes() used to call _get_eval_context()
    -- which runs _ensure_fresh_features() -> load_features() -- once per
    sticky-bucket identifier attribute. On the set_attributes() path (where the
    _is_updating_features guard is not set) that meant N redundant feature
    reloads, each re-running set_features() + the sticky-bucket service lookup.
    The fix routes sticky-bucket hashing through the side-effect-free
    _build_eval_context(), so no reload happens during the refresh.
    """
    feature_repo.clear_cache()
    response = {
        "features": {
            "exp-feature": {
                "defaultValue": 0,
                "rules": [
                    {
                        "key": "exp1",
                        "hashAttribute": "id",
                        "fallbackAttribute": "deviceId",
                        "variations": [0, 1],
                        "meta": [{"key": "0"}, {"key": "1"}],
                    }
                ],
            }
        },
        "savedGroups": {},
    }
    mocker.patch.object(feature_repo, '_fetch_features', return_value=response)

    service = InMemoryStickyBucketService()
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        sticky_bucket_service=service,
    )
    try:
        # Populate features (lazy load) so multiple sticky-bucket identifier
        # attributes are derived from the rule above.
        gb.get_feature_value("exp-feature", -1)
        assert set(gb.sticky_bucket_identifier_attributes) == {"id", "deviceId"}

        # set_attributes() -> refresh_sticky_buckets() must not reload features.
        spy = mocker.spy(gb, "load_features")
        gb.set_attributes({"id": "user-123", "deviceId": "dev-abc"})
        assert spy.call_count == 0
    finally:
        gb.destroy()
        feature_repo.clear_cache()


def test_multiple_instances_get_updated_on_cache_expiry(mocker):
    """Test that multiple GrowthBook instances all get updated when cache expires during evaluation"""
    mock_responses = [
        {"features": {"test_feature": {"defaultValue": "v1"}}, "savedGroups": {}},
        {"features": {"test_feature": {"defaultValue": "v2"}}, "savedGroups": {}}
    ]
    
    call_count = 0
    def mock_fetch_features(api_host, client_key, decryption_key=""):
        nonlocal call_count
        response = mock_responses[min(call_count, len(mock_responses) - 1)]
        call_count += 1
        return response
    
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', side_effect=mock_fetch_features)
    
    # Create multiple GrowthBook instances
    gb1 = GrowthBook(api_host="https://cdn.growthbook.io", client_key="test-key")
    gb2 = GrowthBook(api_host="https://cdn.growthbook.io", client_key="test-key")
    
    try:
        # Initial evaluation from first instance - should trigger first load
        assert gb1.get_feature_value('test_feature', 'default') == "v1"
        assert call_count == 1
        
        # Second instance should use cached value (no additional API call)
        assert gb2.get_feature_value('test_feature', 'default') == "v1"
        assert call_count == 1  # Still 1, used cache
        
        # Manually expire the cache
        cache_key = "https://cdn.growthbook.io::test-key"
        if hasattr(feature_repo.cache, 'cache') and cache_key in feature_repo.cache.cache:
            feature_repo.cache.cache[cache_key].expires = time() - 10
        
        # Next evaluation should automatically refresh and notify both instances via callbacks
        assert gb1.get_feature_value('test_feature', 'default') == "v2"
        assert call_count == 2
        
        # Second instance should also have the updated value due to callbacks
        assert gb2.get_feature_value('test_feature', 'default') == "v2"
        
    finally:
        gb1.destroy()
        gb2.destroy()
        feature_repo.clear_cache()


def test_stale_while_revalidate_basic_functionality(mocker):
    """Test basic stale-while-revalidate functionality"""
    # Mock responses - first call returns v1, subsequent calls return v2
    mock_responses = [
        {"features": {"test_feature": {"defaultValue": "v1"}}, "savedGroups": {}},
        {"features": {"test_feature": {"defaultValue": "v2"}}, "savedGroups": {}}
    ]
    
    call_count = 0
    def mock_fetch_features(api_host, client_key, decryption_key=""):
        nonlocal call_count
        response = mock_responses[min(call_count, len(mock_responses) - 1)]
        call_count += 1
        return response
    
    # Clear cache and mock the fetch method
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', side_effect=mock_fetch_features)
    
    # Create GrowthBook instance with stale-while-revalidate enabled and short refresh interval
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        cache_ttl=10,  # 10 second TTL
        stale_while_revalidate=True,
        stale_ttl=1  # 1 second refresh interval for testing
    )
    
    try:
        # Initial evaluation - should use initial loaded data
        assert gb.get_feature_value('test_feature', 'default') == "v1"
        assert call_count == 1  # Initial load
        
        # Wait for background refresh to happen
        import time as time_module
        time_module.sleep(1.5)  # Wait longer than refresh interval
        
        # Should have triggered background refresh
        assert call_count >= 2
        
        # Next evaluation should get updated data from background refresh
        assert gb.get_feature_value('test_feature', 'default') == "v2"
        
    finally:
        gb.destroy()
        feature_repo.clear_cache()


def test_stale_while_revalidate_starts_background_task(mocker):
    """Test that stale-while-revalidate starts background refresh task"""
    mock_response = {"features": {"test_feature": {"defaultValue": "fresh"}}, "savedGroups": {}}
    
    call_count = 0
    def mock_fetch_features(api_host, client_key, decryption_key=""):
        nonlocal call_count
        call_count += 1
        return mock_response
    
    # Clear cache and mock the fetch method
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', side_effect=mock_fetch_features)
    
    # Create GrowthBook instance with stale-while-revalidate enabled
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        stale_while_revalidate=True,
        stale_ttl=5
    )
    
    try:
        # Should have started background refresh task
        poller = feature_repo._refresh_threads[("https://cdn.growthbook.io", "test-key")]
        assert poller.is_alive()

        # Initial evaluation should work
        assert gb.get_feature_value('test_feature', 'default') == "fresh"
        assert call_count == 1  # Initial load
        
    finally:
        gb.destroy()
        feature_repo.clear_cache()

def test_stale_while_revalidate_disabled_fallback(mocker):
    """Test that when stale_while_revalidate is disabled, it falls back to normal behavior"""
    mock_response = {"features": {"test_feature": {"defaultValue": "normal"}}, "savedGroups": {}}
    
    call_count = 0
    def mock_fetch_features(api_host, client_key, decryption_key=""):
        nonlocal call_count
        call_count += 1
        return mock_response
    
    # Clear cache and mock the fetch method
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', side_effect=mock_fetch_features)
    
    # Create GrowthBook instance with stale-while-revalidate disabled (default)
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        cache_ttl=1,  # Short TTL
        stale_while_revalidate=False  # Explicitly disabled
    )
    
    try:
        # Should NOT have started background refresh task
        assert feature_repo._refresh_threads == {}
        
        # Initial evaluation
        assert gb.get_feature_value('test_feature', 'default') == "normal"
        assert call_count == 1
        
        # Manually expire the cache
        cache_key = "https://cdn.growthbook.io::test-key"
        if hasattr(feature_repo.cache, 'cache') and cache_key in feature_repo.cache.cache:
            feature_repo.cache.cache[cache_key].expires = time() - 10
        
        # Next evaluation should fetch synchronously (normal behavior)
        assert gb.get_feature_value('test_feature', 'default') == "normal"
        assert call_count == 2  # Should have fetched again
        
    finally:
        gb.destroy()
        feature_repo.clear_cache()


def test_stale_while_revalidate_cleanup(mocker):
    """Test that background refresh is properly cleaned up"""
    mock_response = {"features": {"test_feature": {"defaultValue": "test"}}, "savedGroups": {}}
    
    # Mock the fetch method
    feature_repo.clear_cache()
    m = mocker.patch.object(feature_repo, '_fetch_features', return_value=mock_response)
    
    # Create GrowthBook instance with stale-while-revalidate enabled
    gb = GrowthBook(
        api_host="https://cdn.growthbook.io",
        client_key="test-key",
        stale_while_revalidate=True
    )
    
    try:
        # Should have started background refresh task
        poller_key = ("https://cdn.growthbook.io", "test-key")
        assert feature_repo._refresh_threads[poller_key].is_alive()

        # Destroy should clean up the background task
        gb.destroy()

        # Background task should be stopped
        assert poller_key not in feature_repo._refresh_threads

    finally:
        # Ensure cleanup even if test fails
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


# --- Background refresh pollers ---------------------------------------------

def test_each_client_key_gets_its_own_poller():
    # A single shared thread meant the second SDK connection in a process got
    # no refreshes at all: the call returned early because *a* thread was
    # already running, whatever key it was polling for.
    try:
        feature_repo.start_background_refresh("https://cdn.growthbook.io", "key-a", "", 600, 300)
        feature_repo.start_background_refresh("https://cdn.growthbook.io", "key-b", "", 600, 300)

        threads = feature_repo._refresh_threads
        assert set(threads) == {
            ("https://cdn.growthbook.io", "key-a"),
            ("https://cdn.growthbook.io", "key-b"),
        }
        assert threads[("https://cdn.growthbook.io", "key-a")] is not threads[
            ("https://cdn.growthbook.io", "key-b")
        ]
        assert all(t.is_alive() for t in threads.values())

        # Same key twice is still one poller.
        feature_repo.start_background_refresh("https://cdn.growthbook.io", "key-a", "", 600, 300)
        assert len(feature_repo._refresh_threads) == 2
    finally:
        feature_repo.stop_background_refresh()


def test_stopping_one_poller_leaves_the_others_running():
    try:
        feature_repo.start_background_refresh("https://cdn.growthbook.io", "key-a", "", 600, 300)
        feature_repo.start_background_refresh("https://cdn.growthbook.io", "key-b", "", 600, 300)

        feature_repo.stop_background_refresh("https://cdn.growthbook.io", "key-a")

        assert set(feature_repo._refresh_threads) == {("https://cdn.growthbook.io", "key-b")}
        assert feature_repo._refresh_threads[("https://cdn.growthbook.io", "key-b")].is_alive()
    finally:
        feature_repo.stop_background_refresh()

    # No arguments stops everything.
    assert feature_repo._refresh_threads == {}


SWR_HOST = "https://cdn.growthbook.io"
SWR_PAYLOAD = {"features": {}, "savedGroups": {}}


def _swr_instance(client_key="shared-key", **kwargs):
    return GrowthBook(api_host=SWR_HOST, client_key=client_key, stale_while_revalidate=True, **kwargs)


def test_destroying_one_instance_keeps_the_shared_poller_for_the_others(mocker):
    # One instance per request plus a long-lived one on the same key is the
    # documented pattern; destroying the short-lived one used to stop the
    # poller they share.
    mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    poller_key = (SWR_HOST, "shared-key")
    try:
        long_lived = _swr_instance()
        poller = feature_repo._refresh_threads[poller_key]
        per_request = _swr_instance()

        per_request.destroy()

        assert feature_repo._refresh_threads.get(poller_key) is poller
        assert poller.is_alive()

        long_lived.destroy()

        assert poller_key not in feature_repo._refresh_threads
        assert not poller.is_alive()
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


def test_destroy_twice_releases_the_poller_only_once(mocker):
    mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    poller_key = (SWR_HOST, "shared-key")
    try:
        a = _swr_instance()
        b = _swr_instance()

        a.destroy()
        a.destroy()

        assert feature_repo._refresh_threads[poller_key].is_alive()
        b.destroy()
        assert poller_key not in feature_repo._refresh_threads
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


def test_a_released_lease_cannot_stop_a_replacement_poller(mocker):
    # After a hard stop a new poller may start on the same key. The instance
    # that held a share of the old one must not stop the new one on destroy.
    mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    poller_key = (SWR_HOST, "shared-key")
    try:
        old = _swr_instance()
        feature_repo.stop_background_refresh()
        new = _swr_instance()
        replacement = feature_repo._refresh_threads[poller_key]

        old.destroy()

        assert feature_repo._refresh_threads.get(poller_key) is replacement
        assert replacement.is_alive()
        new.destroy()
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


def test_direct_start_keeps_the_poller_past_instance_destroy(mocker):
    # A caller that started the poller itself owns a share until it calls
    # stop_background_refresh().
    mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    poller_key = (SWR_HOST, "shared-key")
    try:
        feature_repo.start_background_refresh(SWR_HOST, "shared-key", "", 600, 300)
        gb = _swr_instance()

        gb.destroy()

        assert feature_repo._refresh_threads[poller_key].is_alive()
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


@pytest.mark.parametrize("stale_ttl", [-1, 0, 10 ** 9])
def test_invalid_stale_ttl_does_not_start_a_poller(mocker, caplog, stale_ttl):
    # stale_ttl is the sync poller's interval. Event.wait() returns at once on
    # a non-positive delay, so -1 used to be a tight request loop.
    fetch = mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    try:
        with caplog.at_level("WARNING", logger="growthbook"):
            gb = _swr_instance(stale_ttl=stale_ttl)
        assert feature_repo._refresh_threads == {}
        assert "stale_ttl" in caplog.text
        assert fetch.call_count == 1  # the initial load only
        gb.destroy()
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


@pytest.mark.parametrize("interval", [-1, 0])
def test_start_background_refresh_rejects_a_non_positive_interval(mocker, caplog, interval):
    fetch = mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    try:
        with caplog.at_level("WARNING", logger="growthbook"):
            feature_repo.start_background_refresh(SWR_HOST, "shared-key", "", 600, interval)
        assert feature_repo._refresh_threads == {}
        assert "refresh_interval" in caplog.text
        assert fetch.call_count == 0
    finally:
        feature_repo.stop_background_refresh()


def test_background_refresh_backs_off_after_failures(mocker):
    # Without backoff an unreachable CDN is retried at the configured interval
    # forever. Waits are asserted on the stop event, which is what the worker
    # sleeps on.
    waits = []

    class RecordingEvent:
        def is_set(self):
            return len(waits) >= 4  # stop after four cycles

        def wait(self, timeout=None):
            waits.append(timeout)
            return False

    mocker.patch.object(feature_repo, "_fetch_features", return_value=None)
    feature_repo._background_refresh_worker(
        "https://cdn.growthbook.io", "k", "", 600, 10, RecordingEvent()
    )

    # First wait is the plain interval; later ones grow and carry jitter.
    assert waits[0] == 10
    assert 10 <= waits[1] <= 20      # base 10, attempt 1 -> 10 * (1..2)
    assert 20 <= waits[2] <= 40      # attempt 2 -> 20 * (1..2)
    assert waits[1] < waits[3]


def test_backoff_never_waits_less_than_the_interval():
    # With an interval above the cap, clipping to the cap would retry a failing
    # CDN more often than a healthy one is polled.
    from growthbook.growthbook import backoff_delay, MAX_REFRESH_BACKOFF_SECONDS

    for base in (MAX_REFRESH_BACKOFF_SECONDS + 1, 600, 3600):
        for attempt in range(1, 10):
            delay = backoff_delay(base, attempt)
            assert base <= delay <= base * 2, (base, attempt, delay)


def test_backoff_does_not_overflow_after_many_failures():
    # Failures keep counting through a long outage (e.g. a wrong client key
    # answering 404 forever). base * 2**n used to raise OverflowError once n
    # reached 1024, which made the sync worker spin and ended async polling.
    from growthbook.growthbook import backoff_delay, MAX_REFRESH_BACKOFF_SECONDS

    for attempt in (1025, 5000, 10**6):
        delay = backoff_delay(60.0, attempt)
        assert MAX_REFRESH_BACKOFF_SECONDS <= delay <= MAX_REFRESH_BACKOFF_SECONDS * 2


def test_each_connection_only_receives_its_own_pollers_payload(mocker):
    # The update callback list is shared by every connection in the process.
    # Each key's poller used to broadcast to all of them, so two connections
    # kept overwriting each other's flags with their own values.
    payloads = {
        "conn-a": {"features": {"flag": {"defaultValue": "a"}}},
        "conn-b": {"features": {"flag": {"defaultValue": "b"}}},
    }
    mocker.patch.object(
        feature_repo, "_fetch_features",
        side_effect=lambda api_host, client_key, decryption_key="": payloads[client_key],
    )

    class OneCycle:
        def __init__(self):
            self.cycles = 0

        def is_set(self):
            return self.cycles >= 1

        def wait(self, timeout=None):
            self.cycles += 1
            return False

    try:
        # Pollers only run with stale_while_revalidate, which also skips the
        # per-evaluation cache reload that would mask the cross-talk.
        gb_a = _swr_instance("conn-a")
        gb_b = _swr_instance("conn-b")
        assert gb_a.get_feature_value("flag", None) == "a"
        assert gb_b.get_feature_value("flag", None) == "b"

        # One poll cycle for each connection, as their pollers would run.
        payloads["conn-a"] = {"features": {"flag": {"defaultValue": "a2"}}}
        feature_repo._background_refresh_worker(SWR_HOST, "conn-a", "", 600, 10, OneCycle())
        feature_repo._background_refresh_worker(SWR_HOST, "conn-b", "", 600, 10, OneCycle())

        assert gb_a.get_feature_value("flag", None) == "a2"
        assert gb_b.get_feature_value("flag", None) == "b"
        gb_a.destroy()
        gb_b.destroy()
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


def test_unkeyed_feature_update_callback_still_hears_every_connection():
    repo = FeatureRepository()
    heard = []
    repo.add_feature_update_callback(heard.append)
    repo._notify_feature_update_callbacks({"features": {}}, SWR_HOST, "any-key")
    repo._notify_feature_update_callbacks({"features": {"x": {}}})
    assert len(heard) == 2


def test_unhashable_feature_update_callback_still_works():
    # A non-frozen dataclass with __call__ is unhashable. Routing callbacks
    # through a dict made it raise and stopped every later callback too.
    from dataclasses import dataclass

    @dataclass
    class Sink:
        # Distinct names: dataclass equality compares fields, and equal
        # callbacks count as the same one, as with the original `in` check.
        name: str
        seen: list

        def __call__(self, data):
            self.seen.append(data)

    repo = FeatureRepository()
    unkeyed, keyed, after = Sink("unkeyed", []), Sink("keyed", []), []
    repo.add_feature_update_callback(unkeyed)
    repo.add_feature_update_callback(keyed, SWR_HOST, "key-a")
    repo.add_feature_update_callback(after.append)
    repo.add_feature_update_callback(unkeyed)  # re-adding doesn't duplicate

    repo._notify_feature_update_callbacks({"features": {}}, SWR_HOST, "key-b")
    assert len(unkeyed.seen) == 1 and keyed.seen == [] and len(after) == 1

    repo._notify_feature_update_callbacks({"features": {}}, SWR_HOST, "key-a")
    assert len(keyed.seen) == 1

    repo.remove_feature_update_callback(keyed)
    repo._notify_feature_update_callbacks({"features": {}}, SWR_HOST, "key-a")
    assert len(keyed.seen) == 1 and len(unkeyed.seen) == 3


def test_concurrent_callback_removals_keep_live_callbacks():
    # remove finds an index and then deletes it. Two instances destroyed from
    # different threads used to shift the list in between, so the wrong entry
    # (a live client's callback) was deleted or the delete hit IndexError.
    import threading
    import time as time_module

    class Cb:
        def __init__(self, name, slow=False):
            self.name, self.slow = name, slow

        def __eq__(self, other):
            match = isinstance(other, Cb) and other.name == self.name
            if match and self.slow:
                time_module.sleep(0.1)  # gap between finding and deleting
            return match

        __hash__ = None

        def __call__(self, data):
            pass

    repo = FeatureRepository()
    first, live, target = Cb("first"), Cb("live"), Cb("target", slow=True)
    for cb in (first, live, target):
        repo.add_feature_update_callback(cb, SWR_HOST, cb.name)

    # An equal but distinct object, like a fresh bound method on destroy().
    remover = threading.Thread(target=repo.remove_feature_update_callback, args=(Cb("target"),))
    remover.start()
    time_module.sleep(0.03)
    repo.remove_feature_update_callback(first)
    remover.join()

    assert [cb.name for cb, _ in repo._feature_update_callbacks] == ["live"]


def test_joining_a_poller_with_another_interval_warns(mocker, caplog):
    mocker.patch.object(feature_repo, "_fetch_features", return_value=SWR_PAYLOAD)
    poller_key = (SWR_HOST, "mixed-key")
    try:
        a = _swr_instance("mixed-key", stale_ttl=3600)
        with caplog.at_level("WARNING", logger="growthbook"):
            b = _swr_instance("mixed-key", stale_ttl=30)
        assert any("already runs every 3600.0s" in r.getMessage() for r in caplog.records)
        # The running poller keeps the first instance's interval.
        assert feature_repo._refresh_intervals[poller_key] == 3600.0

        caplog.clear()
        with caplog.at_level("WARNING", logger="growthbook"):
            c = _swr_instance("mixed-key", stale_ttl=3600)
        assert not [r for r in caplog.records if "already runs" in r.getMessage()]
        for gb in (a, b, c):
            gb.destroy()
        assert poller_key not in feature_repo._refresh_intervals
    finally:
        feature_repo.stop_background_refresh()
        feature_repo.clear_cache()


def test_background_refresh_backoff_is_capped_and_resets():
    from growthbook.growthbook import backoff_delay, MAX_REFRESH_BACKOFF_SECONDS

    # Proportional jitter keeps the delay within [cap, 2*cap] at the ceiling.
    for attempt in range(1, 40):
        assert backoff_delay(60, attempt) <= MAX_REFRESH_BACKOFF_SECONDS * 2
    assert backoff_delay(60, 30) >= MAX_REFRESH_BACKOFF_SECONDS

    # A successful refresh clears the failure count, so the next wait is the
    # plain interval again.
    waits = []

    class Event:
        def __init__(self):
            self.results = iter([False, False, False, True])

        def is_set(self):
            return False

        def wait(self, timeout=None):
            waits.append(timeout)
            return next(self.results)

    responses = iter([None, {"features": {}}, None])
    feature_repo._fetch_features = lambda *a, **k: next(responses)  # type: ignore[assignment]
    try:
        feature_repo._background_refresh_worker(
            "https://cdn.growthbook.io", "k", "", 600, 10, Event()
        )
    finally:
        del feature_repo._fetch_features

    assert waits[0] == 10          # first cycle: plain interval
    assert waits[1] > 10           # after the failure: backed off
    assert waits[2] == 10          # after the success: reset


def make_repo() -> FeatureRepository:
    repo=FeatureRepository()
    repo.cache.clear()
    return repo

FEATURES_RESPONSE={
    "features":{"dark-mode":{"defaultValue":False}},
    "savedGroups":[{"id":"g1","values":["a"]}],
}

@pytest.mark.asyncio
async def test_repo_cache_miss_fetches_and_stores():
    """Cache miss → calls _fetch_features_async, stores result, returns it."""
    repo=make_repo()
    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=FEATURES_RESPONSE)):
        result=await repo.load_features_async("https://cdn.example.com","sdk-key")

    assert result==FEATURES_RESPONSE
    # Result must be in cache now
    assert repo.cache.get("https://cdn.example.com::sdk-key")==FEATURES_RESPONSE

@pytest.mark.asyncio
async def test_repo_cache_hit_skips_fetch():
    """Cache hit → _fetch_features_async is NOT called."""
    repo=make_repo()
    repo.cache.set("https://cdn.example.com::sdk-key",FEATURES_RESPONSE,ttl=600)

    with patch.object(repo,"_fetch_features_async",new=AsyncMock()) as mock_fetch:
        result=await repo.load_features_async("https://cdn.example.com","sdk-key")

    mock_fetch.assert_not_called()
    assert result==FEATURES_RESPONSE

@pytest.mark.asyncio
async def test_repo_fetch_returns_none_does_not_cache():
    """If fetch returns None (network error etc.) → nothing is cached, None returned."""
    repo=make_repo()
    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=None)):
        result=await repo.load_features_async("https://cdn.example.com","sdk-key")

    assert result is None
    assert repo.cache.get("https://cdn.example.com::sdk-key") is None

@pytest.mark.asyncio
async def test_repo_notifies_callbacks_on_fresh_fetch():
    """Feature-update callbacks are called when features are fetched fresh."""
    repo=make_repo()
    callback=MagicMock()
    repo.add_feature_update_callback(callback)

    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=FEATURES_RESPONSE)):
        await repo.load_features_async("https://cdn.example.com","sdk-key")

    callback.assert_called_once_with(FEATURES_RESPONSE)

@pytest.mark.asyncio
async def test_repo_no_callback_on_cache_hit():
    """Callbacks must NOT fire on a cache hit — features didn't change."""
    repo=make_repo()
    repo.cache.set("https://cdn.example.com::sdk-key",FEATURES_RESPONSE,ttl=600)
    callback=MagicMock()
    repo.add_feature_update_callback(callback)

    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=FEATURES_RESPONSE)):
        await repo.load_features_async("https://cdn.example.com","sdk-key")

    callback.assert_not_called()

@pytest.mark.asyncio
async def test_repo_ttl_passed_to_cache():
    """TTL argument is forwarded to cache.set."""
    repo=make_repo()
    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=FEATURES_RESPONSE)),\
            patch.object(repo.cache,"set") as mock_set:
        await repo.load_features_async("https://cdn.example.com","sdk-key",ttl=1234)

    mock_set.assert_called_once_with("https://cdn.example.com::sdk-key",FEATURES_RESPONSE,1234)

@pytest.mark.asyncio
async def test_repo_cache_key_combines_host_and_key():
    """Cache key = api_host + '::' + client_key."""
    repo=make_repo()
    with patch.object(repo,"_fetch_features_async",new=AsyncMock(return_value=FEATURES_RESPONSE)):
        await repo.load_features_async("https://host-a.io","key-1")
        await repo.load_features_async("https://host-b.io","key-2")

    assert repo.cache.get("https://host-a.io::key-1")==FEATURES_RESPONSE
    assert repo.cache.get("https://host-b.io::key-2")==FEATURES_RESPONSE

@pytest.fixture
def gb_factory():
    """Creates GrowthBook instances and destroys them after the test.

    With a client_key, GrowthBook registers a callback on the shared
    feature_repo; destroy() removes it, so it can't keep the instance alive
    or receive updates from later tests."""
    created=[]

    def factory(**kwargs) -> GrowthBook:
        gb=GrowthBook(**kwargs)
        created.append(gb)
        return gb

    yield factory
    for gb in created:
        gb.destroy()

@pytest.fixture
def make_gb(gb_factory):
    defaults=dict(api_host="https://cdn.example.com",client_key="sdk-abc")
    return lambda **kwargs: gb_factory(**{**defaults,**kwargs})

@pytest.mark.asyncio
async def test_gb_raises_without_client_key(gb_factory):
    gb=gb_factory()  # no client_key
    with pytest.raises(ValueError,match="client_key"):
        await gb.load_features_async()

@pytest.mark.asyncio
async def test_gb_sets_features_from_response(make_gb):
    gb=make_gb()
    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=FEATURES_RESPONSE)):
        await gb.load_features_async()

    assert "dark-mode" in gb.get_features()

@pytest.mark.asyncio
async def test_gb_sets_saved_groups_from_response(make_gb):
    gb=make_gb()
    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=FEATURES_RESPONSE)):
        await gb.load_features_async()

    assert gb._saved_groups==FEATURES_RESPONSE["savedGroups"]

@pytest.mark.asyncio
async def test_gb_handles_none_response_gracefully(make_gb):
    """If repo returns None, GrowthBook should not crash or modify features."""
    gb=make_gb()
    gb.set_features({"existing":{"defaultValue":True}})

    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=None)):
        await gb.load_features_async()  # must not raise

    assert "existing" in gb.get_features()  # unchanged

@pytest.mark.asyncio
async def test_gb_response_without_saved_groups(make_gb):
    """Response may omit savedGroups — should not crash."""
    gb=make_gb()
    response={"features":{"flag":{"defaultValue":1}}}
    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=response)):
        await gb.load_features_async()

    assert "flag" in gb.get_features()

@pytest.mark.asyncio
async def test_gb_passes_correct_args_to_repo(gb_factory):
    """GrowthBook forwards api_host, client_key, decryption_key, cache_ttl to repo."""
    gb=gb_factory(
        api_host="https://my-host.io",
        client_key="sdk-xyz",
        decryption_key="secret",
        cache_ttl=120,
    )
    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=None)) as mock_load:
        await gb.load_features_async()

    mock_load.assert_called_once()
    args, kwargs = mock_load.call_args
    assert args[:4] == ("https://my-host.io", "sdk-xyz", "secret", 120)

@pytest.mark.asyncio
async def test_fetch_features_async_returns_decoded():
    """_fetch_features_async returns data after decryption."""
    repo=make_repo()
    response={"features":{"flag":{"defaultValue":True}}}

    with patch.object(repo,"_fetch_and_decode_async",new=AsyncMock(return_value=response)):
        result=await repo._fetch_features_async("https://cdn.example.com","sdk-key")

    assert result==response
    assert result["features"]["flag"]["defaultValue"] is True

@pytest.mark.asyncio
async def test_fetch_features_async_returns_none_on_empty():
    """_fetch_features_async returns None if _fetch_and_decode_async returned None."""
    repo=make_repo()

    with patch.object(repo,"_fetch_and_decode_async",new=AsyncMock(return_value=None)):
        result=await repo._fetch_features_async("https://cdn.example.com","sdk-key")

    assert result is None

@pytest.mark.asyncio
async def test_fetch_features_async_decrypts_payload():
    """_fetch_features_async calls decrypt_response with decryption_key passed."""
    repo=make_repo()
    raw={"features":{"x":{"defaultValue":1}}}

    with patch.object(repo,"_fetch_and_decode_async",new=AsyncMock(return_value=raw)),\
         patch.object(repo,"decrypt_response",return_value=raw) as mock_decrypt:
        await repo._fetch_features_async("https://cdn.example.com","sdk-key","my-secret")

    mock_decrypt.assert_called_once_with(raw,"my-secret")

@pytest.mark.asyncio
async def test_fetch_and_decode_async_returns_json():
    """_fetch_and_decode_async returns parsed JSON at 200."""
    repo=make_repo()
    payload={"features":{"dark-mode":{"defaultValue":False}}}

    mock_response=AsyncMock()
    mock_response.status=200
    mock_response.json=AsyncMock(return_value=payload)
    mock_response.headers={}
    mock_response.__aenter__=AsyncMock(return_value=mock_response)
    mock_response.__aexit__=AsyncMock(return_value=False)

    mock_session=AsyncMock()
    mock_session.get=MagicMock(return_value=mock_response)
    mock_session.__aenter__=AsyncMock(return_value=mock_session)
    mock_session.__aexit__=AsyncMock(return_value=False)

    with patch("aiohttp.ClientSession",return_value=mock_session):
        result=await repo._fetch_and_decode_async("https://cdn.example.com","sdk-key")

    assert result==payload

@pytest.mark.asyncio
async def test_fetch_and_decode_async_returns_none_on_4xx():
    """_fetch_and_decode_async returns None when HTTP >= 400."""
    repo=make_repo()

    mock_response=AsyncMock()
    mock_response.status=403
    mock_response.headers={}
    mock_response.__aenter__=AsyncMock(return_value=mock_response)
    mock_response.__aexit__=AsyncMock(return_value=False)

    mock_session=AsyncMock()
    mock_session.get=MagicMock(return_value=mock_response)
    mock_session.__aenter__=AsyncMock(return_value=mock_session)
    mock_session.__aexit__=AsyncMock(return_value=False)

    with patch("aiohttp.ClientSession",return_value=mock_session):
        result=await repo._fetch_and_decode_async("https://cdn.example.com","sdk-key")

    assert result is None

@pytest.mark.asyncio
async def test_fetch_and_decode_async_uses_etag_cache():
    """At 304, it returns data from the etag cache without parsing the body."""
    repo=make_repo()
    cached_payload={"features":{"cached":{"defaultValue":True}}}
    url=repo._get_features_url("https://cdn.example.com","sdk-key")
    repo._etag_cache[url]=("etag-abc",cached_payload)

    mock_response=AsyncMock()
    mock_response.status=304
    mock_response.headers={}
    mock_response.__aenter__=AsyncMock(return_value=mock_response)
    mock_response.__aexit__=AsyncMock(return_value=False)

    mock_session=AsyncMock()
    mock_session.get=MagicMock(return_value=mock_response)
    mock_session.__aenter__=AsyncMock(return_value=mock_session)
    mock_session.__aexit__=AsyncMock(return_value=False)

    with patch("aiohttp.ClientSession",return_value=mock_session):
        result=await repo._fetch_and_decode_async("https://cdn.example.com","sdk-key")

    assert result==cached_payload

@pytest.mark.asyncio
async def test_fetch_and_decode_async_stores_new_etag():
    """The new ETag from the response is saved in _etag_cache."""
    repo=make_repo()
    payload={"features":{}}

    mock_response=AsyncMock()
    mock_response.status=200
    mock_response.json=AsyncMock(return_value=payload)
    mock_response.headers={"ETag":"new-etag-123"}
    mock_response.__aenter__=AsyncMock(return_value=mock_response)
    mock_response.__aexit__=AsyncMock(return_value=False)

    mock_session=AsyncMock()
    mock_session.get=MagicMock(return_value=mock_response)
    mock_session.__aenter__=AsyncMock(return_value=mock_session)
    mock_session.__aexit__=AsyncMock(return_value=False)

    with patch("aiohttp.ClientSession",return_value=mock_session):
        await repo._fetch_and_decode_async("https://cdn.example.com","sdk-key")

    url=repo._get_features_url("https://cdn.example.com","sdk-key")
    assert repo._etag_cache[url][0]=="new-etag-123"

@pytest.mark.asyncio
async def test_fetch_and_decode_async_returns_none_on_network_error():
    """_fetch_and_decode_async return None when network error occur."""
    import aiohttp
    repo=make_repo()

    with patch("aiohttp.ClientSession") as mock_cls:
        mock_session=AsyncMock()
        mock_session.__aenter__=AsyncMock(return_value=mock_session)
        mock_session.__aexit__=AsyncMock(return_value=False)
        mock_session.get=MagicMock(side_effect=aiohttp.ClientError("connection failed"))
        mock_cls.return_value=mock_session

        result=await repo._fetch_and_decode_async("https://cdn.example.com","sdk-key")

    assert result is None

def test_start_auto_refresh_creates_sse_client():
    """startAutoRefresh creates SSEClient and calls connect."""
    repo=make_repo()
    cb=MagicMock()

    with patch("growthbook.growthbook.SSEClient") as mock_sse_cls:
        mock_sse=MagicMock()
        mock_sse_cls.return_value=mock_sse
        repo.startAutoRefresh("https://cdn.example.com","sdk-key",cb)

    mock_sse_cls.assert_called_once_with(
        api_host="https://cdn.example.com",
        client_key="sdk-key",
        on_event=cb,
        timeout=30,
    )
    mock_sse.connect.assert_called_once()

def test_start_auto_refresh_reuses_existing_client():
    """startAutoRefresh does not create a new SSEClient if existed."""
    repo=make_repo()
    existing_client=MagicMock()
    repo.sse_client=existing_client

    with patch("growthbook.growthbook.SSEClient") as mock_sse_cls:
        repo.startAutoRefresh("https://cdn.example.com","sdk-key",MagicMock())

    mock_sse_cls.assert_not_called()
    existing_client.connect.assert_called_once()

def test_start_auto_refresh_raises_without_client_key():
    """startAutoRefresh throws ValueError if there is no client_key."""
    repo=make_repo()

    with pytest.raises(ValueError,match="client_key"):
        repo.startAutoRefresh("https://cdn.example.com","",MagicMock())

@pytest.fixture
def make_gb_simple(gb_factory):
    defaults=dict(api_host="https://cdn.example.com", client_key="sdk-key")
    return lambda **kwargs: gb_factory(**{**defaults, **kwargs})

def test_dispatch_sse_event_features_calls_handler(make_gb_simple):
    """Event 'features' pass data into _features_event_handler."""
    gb=make_gb_simple()
    event_data={"type":"features","data":'{"features":{"flag":{"defaultValue":True}}}'}

    with patch.object(gb,"_features_event_handler") as mock_handler:
        gb._dispatch_sse_event(event_data)

    mock_handler.assert_called_once_with('{"features":{"flag":{"defaultValue":True}}}')

def test_dispatch_sse_event_features_updated_calls_load(make_gb_simple):
    """Event 'features-updated' calls load_features."""
    gb=make_gb_simple()
    event_data={"type":"features-updated","data":"{}"}

    with patch.object(gb,"load_features") as mock_load:
        gb._dispatch_sse_event(event_data)

    mock_load.assert_called_once()

def test_dispatch_sse_event_unknown_type_does_nothing(make_gb_simple):
    """An unknown event type does not call either load_features or _features_event_handler."""
    gb=make_gb_simple()
    event_data={"type":"ping","data":"{}"}

    with patch.object(gb,"load_features") as mock_load,\
         patch.object(gb,"_features_event_handler") as mock_handler:
        gb._dispatch_sse_event(event_data)

    mock_load.assert_not_called()
    mock_handler.assert_not_called()

def test_dispatch_sse_event_features_updates_gb_state(make_gb_simple):
    """After 'features' event, it updates features in GrowthBook."""
    gb=make_gb_simple()
    payload={"features":{"dark-mode":{"defaultValue":True}}}
    event_data={"type":"features","data":json.dumps(payload)}

    with patch.object(feature_repo,"decrypt_response",return_value=payload),\
         patch.object(feature_repo,"save_in_cache"):
        gb._dispatch_sse_event(event_data)

    assert "dark-mode" in gb.get_features()

def test_gb_start_auto_refresh_raises_without_client_key(gb_factory):
    """startAutoRefresh throws ValueError if there is no client_key."""
    gb=gb_factory()

    with pytest.raises(ValueError,match="client_key"):
        gb.start_auto_refresh()

def test_gb_start_auto_refresh_delegates_to_feature_repo(gb_factory):
    """startAutoRefresh passes args into feature_repo.startAutoRefresh."""
    gb=gb_factory(
        api_host="https://cdn.example.com",
        client_key="sdk-key",
        streaming_connection_timeout=60,
    )

    with patch.object(feature_repo,"startAutoRefresh") as mock_start:
        gb.start_auto_refresh()

    mock_start.assert_called_once_with(
        api_host="https://cdn.example.com",
        client_key="sdk-key",
        cb=gb._dispatch_sse_event,
        streaming_timeout=60,
    )

def test_gb_start_auto_refresh_passes_dispatch_as_callback(make_gb_simple):
    """Passed callback into feature_repo — it is _dispatch_sse_event."""
    gb=make_gb_simple()
    captured={}

    def fake_start(**kwargs):
        captured["cb"]=kwargs["cb"]

    with patch.object(feature_repo,"startAutoRefresh",side_effect=fake_start):
        gb.start_auto_refresh()

    assert captured["cb"].__func__ is gb._dispatch_sse_event.__func__
    assert captured["cb"].__self__ is gb

@pytest.mark.asyncio
async def test_gb_load_features_async_sets_features(make_gb_simple):
    """load_features_async updates features in GrowthBook via feature_repo."""
    gb=make_gb_simple()
    payload={"features":{"new-flag":{"defaultValue":42}},"savedGroups":[]}

    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=payload)):
        await gb.load_features_async()

    assert "new-flag" in gb.get_features()
    assert gb.get_features()["new-flag"].defaultValue==42

@pytest.mark.asyncio
async def test_gb_load_features_async_sets_saved_groups(make_gb_simple):
    """load_features_async updates savedGroups."""
    gb=make_gb_simple()
    groups=[{"id":"g1","values":["a","b"]}]
    payload={"features":{},"savedGroups":groups}

    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=payload)):
        await gb.load_features_async()

    assert gb._saved_groups==groups

@pytest.mark.asyncio
async def test_gb_load_features_async_none_does_not_reset_features(make_gb_simple):
    """If the repo returns None, the existing features are not reset."""
    gb=make_gb_simple()
    gb.set_features({"existing":{"defaultValue":True}})

    with patch("growthbook.growthbook.feature_repo.load_features_async",
               new=AsyncMock(return_value=None)):
        await gb.load_features_async()

    assert "existing" in gb.get_features()

@pytest.mark.asyncio
async def test_gb_load_features_async_raises_without_client_key(gb_factory):
    """load_features_async throws ValueError if there is no client_key."""
    gb=gb_factory()

    with pytest.raises(ValueError,match="client_key"):
        await gb.load_features_async()

def make_sse_client(**kwargs):
    defaults=dict(api_host="https://cdn.example.com",client_key="sdk-key",on_event=MagicMock())
    return SSEClient(**{**defaults,**kwargs})

def make_fake_response(lines: list[str]):
    """Converts a list of strings into an async byte iterator, like aiohttp does."""
    async def content_iter():
        for line in lines:
            yield line.encode("utf-8")

    response=MagicMock()
    response.content=content_iter()
    return response

@pytest.mark.asyncio
async def test_process_response_fires_on_event():
    """A full SSE message calls on_event once."""
    on_event=MagicMock()
    client=make_sse_client(on_event=on_event)
    client.is_running=True

    response=make_fake_response([
        "event: features\n",
        "data: {\"features\":{}}\n",
        "\n",  # empty line = end of message
    ])

    await client._process_response(response)

    on_event.assert_called_once_with({"type":"features","data":'{"features":{}}'})

@pytest.mark.asyncio
async def test_process_response_no_event_without_empty_line():
    """A message without an empty line separator does not trigger an on_event."""
    on_event=MagicMock()
    client=make_sse_client(on_event=on_event)
    client.is_running=True

    response=make_fake_response([
        "event: features\n",
        "data: {}\n",
        # no empty line
    ])

    await client._process_response(response)

    on_event.assert_called_once()

@pytest.mark.asyncio
async def test_process_response_multiple_events():
    """Multiple messages in one thread."""
    on_event=MagicMock()
    client=make_sse_client(on_event=on_event)
    client.is_running=True

    response=make_fake_response([
        "event: features\n","data: first\n","\n",
        "event: ping\n","data: {}\n","\n",
    ])

    await client._process_response(response)

    assert on_event.call_count==2
    assert on_event.call_args_list[0][0][0]["data"]=="first"
    assert on_event.call_args_list[1][0][0]["type"]=="ping"

@pytest.mark.asyncio
async def test_process_response_stops_when_not_running():
    """If is_running become False — process stops."""
    on_event=MagicMock()
    client=make_sse_client(on_event=on_event)
    client.is_running=False

    response=make_fake_response([
        "event: features\n","data: {}\n","\n",
    ])

    await client._process_response(response)

    on_event.assert_not_called()

@pytest.mark.asyncio
async def test_process_response_handler_exception_does_not_crash():
    """Exception in on_event should not stip processing."""
    on_event=MagicMock(side_effect=RuntimeError("boom"))
    client=make_sse_client(on_event=on_event)
    client.is_running=True

    response=make_fake_response([
        "event: features\n","data: {}\n","\n",
        "event: ping\n","data: {}\n","\n",
    ])

    await client._process_response(
        response)
    assert on_event.call_count==2

@pytest.mark.asyncio
async def test_init_session_connects_and_processes():
    """_init_session calls GET and processes the response."""
    on_event=MagicMock()
    client=make_sse_client(on_event=on_event)
    client.is_running=True

    mock_response=MagicMock()
    mock_response.raise_for_status=MagicMock()

    # _process_response stops the loop, because is_running will be False
    async def fake_process(response):
        client.is_running=False

    with patch.object(client,"_process_response",side_effect=fake_process),\
            patch("aiohttp.ClientSession") as mock_session_cls:
        mock_session=AsyncMock()
        mock_session.__aenter__=AsyncMock(return_value=mock_session)
        mock_session.__aexit__=AsyncMock(return_value=False)
        mock_session.get=MagicMock(return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_response),
            __aexit__=AsyncMock(return_value=False),
        ))
        mock_session_cls.return_value=mock_session

        await client._init_session()

@pytest.mark.asyncio
async def test_init_session_stops_on_4xx():
    """HTTP 4xx stops is_running (not connect)."""
    from aiohttp.client_exceptions import ClientResponseError

    client=make_sse_client(on_event=MagicMock())
    client.is_running=True

    with patch("aiohttp.ClientSession") as mock_session_cls:
        mock_session=AsyncMock()
        mock_session.__aenter__=AsyncMock(return_value=mock_session)
        mock_session.__aexit__=AsyncMock(return_value=False)

        error=ClientResponseError(request_info=MagicMock(),history=(),status=401)
        mock_response=MagicMock()
        mock_response.raise_for_status=MagicMock(side_effect=error)
        mock_session.get=MagicMock(return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_response),
            __aexit__=AsyncMock(return_value=False),
        ))
        mock_session_cls.return_value=mock_session

        await client._init_session()

    assert not client.is_running

def test_connect_starts_thread():
    client=make_sse_client(on_event=MagicMock())

    with patch.object(client,
                      "_run_sse_channel"):
        client.connect()

    assert client.is_running
    assert client._sse_thread is not None

def test_connect_is_idempotent():
    """Calling connect() again does not start a new thread."""
    client=make_sse_client(on_event=MagicMock())
    client.is_running=True

    with patch("threading.Thread") as mock_thread:
        client.connect()

    mock_thread.assert_not_called()

def test_get_sse_url():
    client=make_sse_client(on_event=MagicMock())
    url=client._get_sse_url("https://cdn.growthbook.io","sdk-abc")
    assert url=="https://cdn.growthbook.io/sub/sdk-abc"

def test_get_sse_url_strips_trailing_slash():
    client=make_sse_client(on_event=MagicMock())
    url=client._get_sse_url("https://cdn.growthbook.io/","sdk-abc")
    assert url=="https://cdn.growthbook.io/sub/sdk-abc"

def test_custom_headers_merged():
    client=make_sse_client(on_event=MagicMock(),headers={"X-Custom":"value"})
    assert client.headers["X-Custom"]=="value"
    assert "Accept" in client.headers

@pytest.mark.asyncio
async def test_wait_for_reconnect_sleeps():
    """_wait_for_reconnect waits reconnect_delay s."""
    client=make_sse_client(on_event=MagicMock(),reconnect_delay=7)

    with patch("asyncio.sleep",new=AsyncMock()) as mock_sleep:
        await client._wait_for_reconnect()

    mock_sleep.assert_called_once_with(7)

@pytest.mark.asyncio
async def test_wait_for_reconnect_propagates_cancelled():
    """CanceledError is thrown."""
    client=make_sse_client(on_event=MagicMock())

    with patch("asyncio.sleep",new=AsyncMock(side_effect=asyncio.CancelledError)):
        with pytest.raises(asyncio.CancelledError):
            await client._wait_for_reconnect()

@pytest.mark.asyncio
async def test_stop_session_closes_open_session():
    """_stop_session closes opened session."""
    client=make_sse_client(on_event=MagicMock())
    mock_session=AsyncMock()
    mock_session.closed=False
    client._sse_session=mock_session
    client._loop=None

    await client._stop_session()

    mock_session.close.assert_called_once()

@pytest.mark.asyncio
async def test_stop_session_skips_already_closed():
    """_stop_session does not touch an already closed session."""
    client=make_sse_client(on_event=MagicMock())
    mock_session=AsyncMock()
    mock_session.closed=True
    client._sse_session=mock_session
    client._loop=None

    await client._stop_session()

    mock_session.close.assert_not_called()

@pytest.mark.asyncio
async def test_stop_session_no_session_does_not_crash():
    """_stop_session works when there is no session."""
    client=make_sse_client(on_event=MagicMock())
    client._sse_session=None
    client._loop=None

    await client._stop_session()

def test_disconnect_sets_is_running_false():
    """disconnect always sets is_running = False."""
    client=make_sse_client(on_event=MagicMock())
    client.is_running=True
    client._loop=None
    client._sse_thread=None

    client.disconnect()

    assert client.is_running is False

def test_disconnect_no_loop_no_thread_does_not_crash():
    """disconnect without loop and thread works without exceptions."""
    client=make_sse_client(on_event=MagicMock())
    client._loop=None
    client._sse_thread=None

    client.disconnect()

def test_disconnect_joins_thread():
    """disconnect calls join on the stream with the passed timeout."""
    client=make_sse_client(on_event=MagicMock())
    client._loop=None

    mock_thread=MagicMock()
    mock_thread.is_alive.return_value=False
    client._sse_thread=mock_thread

    client.disconnect(timeout=5)

    mock_thread.join.assert_called_once_with(timeout=5)

def test_disconnect_warns_if_thread_still_alive():
    """disconnect logs a warning if the flow has not ended before the timeout."""
    client=make_sse_client(on_event=MagicMock())
    client._loop=None

    mock_thread=MagicMock()
    mock_thread.is_alive.return_value=True
    client._sse_thread=mock_thread

    with patch("growthbook.growthbook.logger") as mock_logger:
        client.disconnect(timeout=1)

    warning_calls=[str(c) for c in mock_logger.warning.call_args_list]
    assert any("did not terminate" in w for w in warning_calls)

def close_coroutine(future):
    """Stand-in for asyncio.run_coroutine_threadsafe: closes the coroutine it
    gets, so it isn't left unawaited, and returns `future`."""
    def run_coroutine_threadsafe(coro, loop):
        coro.close()
        return future
    return run_coroutine_threadsafe

def test_disconnect_calls_stop_session_when_loop_running():
    """If the loop is running, disconnect sends _stop_session via run_coroutine_threadsafe."""
    client=make_sse_client(on_event=MagicMock())
    client._sse_thread=None

    mock_loop=MagicMock()
    mock_loop.is_running.return_value=True
    client._loop=mock_loop

    mock_future=MagicMock()
    mock_future.result=MagicMock(return_value=None)

    with patch("asyncio.run_coroutine_threadsafe",side_effect=close_coroutine(mock_future)) as mock_rcts:
        client.disconnect(timeout=7)

    mock_rcts.assert_called_once()
    mock_future.result.assert_called_once_with(timeout=7)

def test_disconnect_force_stops_loop_on_future_exception():
    """If future.result threw an exception, the loop is forced to stop."""
    client=make_sse_client(on_event=MagicMock())
    client._sse_thread=None

    mock_loop=MagicMock()
    mock_loop.is_running.return_value=True
    client._loop=mock_loop

    mock_future=MagicMock()
    mock_future.result=MagicMock(side_effect=TimeoutError("timeout"))

    with patch("asyncio.run_coroutine_threadsafe",side_effect=close_coroutine(mock_future)):
        client.disconnect()

    mock_loop.call_soon_threadsafe.assert_called_once_with(mock_loop.stop)

def test_disconnect_skips_stop_session_when_loop_not_running():
    """If the loop is not running, run_coroutine_threadsafe is not called."""
    client=make_sse_client(on_event=MagicMock())
    client._sse_thread=None

    mock_loop=MagicMock()
    mock_loop.is_running.return_value=False
    client._loop=mock_loop

    with patch("asyncio.run_coroutine_threadsafe") as mock_rcts:
        client.disconnect()

    mock_rcts.assert_not_called()

def test_bucket_range_serializes_as_two_element_array():
    rule = FeatureRule(key="exp", variations=[0, 1], range=(0.0, 0.5))
    d = rule.to_dict()
    serialized = json.dumps(d["range"])
    assert json.loads(serialized) == [0.0, 0.5]
    assert len(d["range"]) == 2


def test_bucket_ranges_list_serializes_as_array_of_two_element_arrays():
    rule = FeatureRule(
        key="exp",
        variations=[0, 1],
        ranges=[(0.0, 0.5), (0.5, 1.0)],
    )
    d = rule.to_dict()
    serialized = json.dumps(d["ranges"])
    parsed = json.loads(serialized)
    assert parsed == [[0.0, 0.5], [0.5, 1.0]]
    for bucket_range in parsed:
        assert len(bucket_range) == 2, "each BucketRange must have exactly 2 elements"


def test_namespace_serializes_as_three_element_array():
    rule = FeatureRule(key="exp", variations=[0, 1], namespace=("my-ns", 0.0, 1.0))
    d = rule.to_dict()
    serialized = json.dumps(d["namespace"])
    parsed = json.loads(serialized)
    assert parsed == ["my-ns", 0.0, 1.0]
    assert len(parsed) == 3


def test_bucket_range_distinct_from_namespace_in_serialization():
    rule = FeatureRule(
        key="exp",
        variations=[0, 1],
        ranges=[(0.0, 0.5), (0.5, 1.0)],
        namespace=("pricing", 0.0, 1.0),
    )
    d = rule.to_dict()
    assert len(d["ranges"][0]) == 2, "BucketRange must be 2-element, not 3 like Namespace"
    assert len(d["namespace"]) == 3, "Namespace must be 3-element"


def test_experiment_bucket_ranges_serialization():
    exp = Experiment(
        key="my-exp",
        variations=[0, 1],
        weights=[0.5, 0.5],
        ranges=[(0.0, 0.5), (0.5, 1.0)],
        namespace=("pricing", 0.0, 1.0),
    )
    d = exp.to_dict()
    serialized = json.dumps(d)
    parsed = json.loads(serialized)
    assert parsed["ranges"] == [[0.0, 0.5], [0.5, 1.0]]
    assert parsed["namespace"] == ["pricing", 0.0, 1.0]


def test_feature_with_bucket_ranges_round_trip():
    feature = Feature(
        defaultValue=None,
        rules=[
            FeatureRule(
                key="my-exp",
                variations=["control", "treatment"],
                weights=[0.5, 0.5],
                ranges=[(0.0, 0.5), (0.5, 1.0)],
                namespace=("pricing", 0.0, 0.5),
            )
        ],
    )
    json_str = json.dumps(feature.to_dict())
    parsed = json.loads(json_str)
    rule = parsed["rules"][0]

    assert rule["ranges"] == [[0.0, 0.5], [0.5, 1.0]]
    assert rule["namespace"] == ["pricing", 0.0, 0.5]

    feature2 = Feature(**parsed)
    json_str2 = json.dumps(feature2.to_dict())
    assert json.loads(json_str2) == parsed


def test_get_bucket_ranges_serializes_correctly():
    ranges = getBucketRanges(2, 1.0, [0.5, 0.5])
    serialized = json.dumps(ranges)
    parsed = json.loads(serialized)
    assert parsed == [[0.0, 0.5], [0.5, 1.0]]
    for r in parsed:
        assert len(r) == 2


def test_ranges_three_buckets_round_trip():
    rule = FeatureRule(
        key="exp",
        variations=[0, 1, 2],
        ranges=[(0.0, 0.33), (0.33, 0.66), (0.66, 1.0)],
    )
    restored = Feature(defaultValue=None, rules=[rule.to_dict()])
    d = json.loads(json.dumps(restored.to_dict()))
    assert d["rules"][0]["ranges"] == [[0.0, 0.33], [0.33, 0.66], [0.66, 1.0]]
    for r in d["rules"][0]["ranges"]:
        assert len(r) == 2


def test_ranges_deserialized_from_raw_json():
    from typing import Any, Dict, List
    raw_rules: List[Dict[str, Any]] = [{"key": "exp-raw", "ranges": [[0.0, 0.5], [0.5, 1.0]]}]
    feature = Feature(defaultValue=None, rules=raw_rules)
    d = json.loads(json.dumps(feature.to_dict()))
    assert d["rules"][0]["ranges"] == [[0.0, 0.5], [0.5, 1.0]]
    for r in d["rules"][0]["ranges"]:
        assert len(r) == 2, "BucketRange from raw JSON must remain a 2-element array"


def test_experiment_to_dict_all_scalar_fields():
    exp = Experiment(
        key="full-exp",
        variations=[0, 1],
        active=False,
        coverage=0.5,
        force=1,
        hashVersion=2,
        bucketVersion=3,
        minBucketVersion=1,
        seed="abc",
        name="Full experiment",
        phase="1",
        hashAttribute="id",
        fallbackAttribute="device",
        weights=[0.5, 0.5],
        ranges=[(0.0, 0.5), (0.5, 1.0)],
        namespace=("my-ns", 0.0, 1.0),
    )
    d = exp.to_dict()
    assert d["key"] == "full-exp"
    assert d["active"] is False
    assert d["coverage"] == 0.5
    assert d["force"] == 1
    assert d["hashVersion"] == 2
    assert d["bucketVersion"] == 3
    assert d["minBucketVersion"] == 1
    assert d["seed"] == "abc"
    assert d["name"] == "Full experiment"
    assert d["phase"] == "1"
    assert d["hashAttribute"] == "id"
    assert d["fallbackAttribute"] == "device"
    assert d["weights"] == [0.5, 0.5]
    serialized = json.loads(json.dumps(d))
    assert serialized["ranges"] == [[0.0, 0.5], [0.5, 1.0]]
    assert serialized["namespace"] == ["my-ns", 0.0, 1.0]


def test_experiment_disable_sticky_bucketing_clears_fallback_attribute():
    exp = Experiment(
        key="exp",
        variations=[0, 1],
        disableStickyBucketing=True,
        fallbackAttribute="device",
    )
    d = exp.to_dict()
    assert d["disableStickyBucketing"] is True
    assert "fallbackAttribute" not in d


PRO_FEATURES = {
    "new-checkout": {"defaultValue": False, "rules": [{"condition": {"plan": "pro"}, "force": True}]},
}


def test_destroy_does_not_empty_the_callers_dicts():
    attributes = {"id": "123", "plan": "pro"}
    groups = {"beta": True}
    forced_variations = {"my-test": 1}
    overrides = {"my-test": {"coverage": 0.5}}
    gb = GrowthBook(
        attributes=attributes, groups=groups, forced_variations=forced_variations, overrides=overrides,
    )
    gb.destroy()

    assert attributes == {"id": "123", "plan": "pro"}
    assert groups == {"beta": True}
    assert forced_variations == {"my-test": 1}
    assert overrides == {"my-test": {"coverage": 0.5}}


def test_destroy_does_not_empty_dicts_passed_to_setters():
    attributes = {"id": "123", "plan": "pro"}
    forced_variations = {"my-test": 1}
    gb = GrowthBook()
    gb.set_attributes(attributes)
    gb.set_forced_variations(forced_variations)
    gb.destroy()

    assert attributes == {"id": "123", "plan": "pro"}
    assert forced_variations == {"my-test": 1}


def test_destroy_does_not_affect_another_instance_with_the_same_attributes():
    attributes = {"id": "123", "plan": "pro"}
    first = GrowthBook(attributes=attributes, features=PRO_FEATURES)
    second = GrowthBook(attributes=attributes, features=PRO_FEATURES)
    try:
        first.destroy()
        assert second.is_on("new-checkout") is True
    finally:
        second.destroy()


def test_destroyed_instance_forgets_the_user():
    gb = GrowthBook(
        attributes={"id": "123", "plan": "pro"},
        groups={"beta": True},
        forced_variations={"my-test": 1},
        overrides={"my-test": {"coverage": 0.5}},
    )
    gb.destroy()

    # Not through _get_eval_context(), which would refresh the context first
    user = gb._user_ctx
    assert (user.attributes, user.groups, user.forced_variations, user.overrides) == ({}, {}, {}, {})
