"""Interleaving: the shared spec cases on both clients, then what the spec
can't express (payload updates, reporting, concurrency, item types)."""

import asyncio
import enum
import json
import numbers
import os
import threading
import uuid
from base64 import b64encode
from dataclasses import dataclass
from decimal import Decimal

import pytest
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from growthbook import EVENT_INTERLEAVE_EXPOSURE, GrowthBook, GrowthBookClient, Options, UserContext
from growthbook.common_types import GlobalContext
from growthbook.growthbook import feature_repo
from growthbook.growthbook_client import EnhancedFeatureRepository
from growthbook.interleave import default_item_id, team_draft

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")) as f:
    CASES = json.load(f)

LISTS = {
    "popular": ["a", "b", "c", "d", "e"],
    "buyers": ["a", "x", "c", "y", "z"],
    "fallback": ["f1", "f2", "f3"],
}
FALLBACK = {"list": "fallback"}
FLAG = {
    "defaultValue": "popular",
    "rules": [{
        "id": "$interleave:search", "force": {"interleave": True}, "coverage": 1,
        "hashAttribute": "id", "seed": "search-seed", "hashVersion": 2,
    }],
}
DEFINITION = {
    "trackingKey": "search-tk", "hashAttribute": "id", "seed": "search-seed",
    "variations": [
        {"key": "popular", "config": {"list": "popular"}},
        {"key": "buyers-pick", "config": {"list": "buyers"}},
    ],
}


def payload(**definition):
    return json.loads(json.dumps({
        "features": {"$interleave:search": FLAG},
        "interleavings": {"search": {**DEFINITION, **definition}},
    }))


def get_list(config):
    return LISTS[config["list"]]


def make_gb(data=None, **kwargs):
    kwargs.setdefault("attributes", {"id": "u1"})
    gb = GrowthBook(**kwargs)
    gb.set_payload(payload() if data is None else data)
    return gb


async def make_client(data=None, **options):
    client = GrowthBookClient(Options(**options))
    await client.set_payload(payload() if data is None else data)
    return client


USER = UserContext(attributes={"id": "u1"})


# --- Shared spec -----------------------------------------------------------


@pytest.mark.parametrize("case", CASES["teamDraft"], ids=lambda c: c[0])
def test_team_draft(case):
    _, a, b, order, max_items, expected = case
    lists = (a, b)
    ids = tuple([default_item_id(item) for item in items] for items in lists)
    picks = team_draft(ids, lambda n: order[n % len(order)], max_items)
    assert [lists[r][i] for r, i, _ in picks] == expected["items"]
    assert [
        {"itemId": ids[r][i], "variation": "AB"[r], "position": n, "competitive": competitive}
        for n, (r, i, competitive) in enumerate(picks)
    ] == expected["meta"]


def check_case(expected, result, exposures, events):
    assert result.result == expected["result"]
    assert result.in_experiment is expected["inExperiment"]
    assert result.variation == expected.get("variation")
    assert result.tracking_props == expected["trackingProps"]
    assert (result.reason is None) is expected["inExperiment"]
    for reported in (exposures, events):
        if expected["exposure"] is None:
            assert reported == []
        else:
            [exposure] = reported
            assert isinstance(exposure.pop("timestamp"), int)
            assert exposure == expected["exposure"]


def case_kwargs(call):
    kwargs = {"ranking_id": call["rankingId"], "enabled": call.get("enabled", True)}
    if "maxItems" in call:
        kwargs["max_items"] = call["maxItems"]
    return kwargs


@pytest.mark.parametrize("case", CASES["interleave"], ids=lambda c: c[0])
def test_interleave_sync(case):
    _, ctx, call, expected = case
    exposures, events = [], []
    gb = make_gb(
        ctx["payload"], attributes=ctx["attributes"], enabled=ctx.get("enabled", True),
        qa_mode=ctx.get("qaMode", False), on_interleave_exposure=lambda e, user: exposures.append(e),
    )
    gb.set_event_logger(lambda name, props, user: events.append(props))

    def run():
        return gb.interleave(
            call["key"], lambda c: call["lists"][c["list"]], call["fallbackConfig"], **case_kwargs(call),
        )

    if expected.get("error"):
        with pytest.raises(KeyError):
            run()
        assert exposures == events == []
    else:
        check_case(expected, run(), exposures, events)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES["interleave"], ids=lambda c: c[0])
async def test_interleave_async(case):
    _, ctx, call, expected = case
    exposures, events = [], []

    async def on_exposure(exposure, user):
        exposures.append(exposure)

    async def ranker(config):
        await asyncio.sleep(0)
        return call["lists"][config["list"]]

    client = await make_client(
        ctx["payload"], enabled=ctx.get("enabled", True), qa_mode=ctx.get("qaMode", False),
        on_interleave_exposure=on_exposure, event_logger=lambda name, props, user: events.append(props),
    )
    user = UserContext(attributes=ctx["attributes"])
    run = client.interleave(call["key"], ranker, call["fallbackConfig"], user, **case_kwargs(call))
    if expected.get("error"):
        with pytest.raises(KeyError):
            await run
        await client.close()
        assert exposures == events == []
    else:
        result = await run
        await client.close()  # drains the async callback
        check_case(expected, result, exposures, events)


# --- Results and items -----------------------------------------------------


@pytest.mark.parametrize("kwargs, call, data, reason", [
    ({"enabled": False}, {}, None, "disabled"),
    ({"qa_mode": True}, {}, None, "disabled"),
    ({"skip_all_experiments": True}, {}, None, "disabled"),
    ({}, {"enabled": False}, None, "disabled"),
    ({}, {}, {"features": {}}, "noExperiment"),
    ({}, {}, {"features": {}, "interleavings": {"search": DEFINITION}}, "notTargeted"),
    ({"attributes": {}}, {}, None, "noHashAttribute"),
    ({}, {"get_item_id": lambda item: ""}, None, "noItemId"),
])
def test_reason(kwargs, call, data, reason):
    result = make_gb(data, **kwargs).interleave("search", get_list, FALLBACK, **call)
    assert (result.in_experiment, result.reason, result.tracking_props) == (False, reason, {})
    assert result.result == LISTS["fallback" if reason == "noExperiment" else "popular"]


def test_failed_second_ranker_is_logged(caplog):
    def ranker(config):
        if config["list"] == "buyers":
            raise RuntimeError("ranker down")
        return get_list(config)

    result = make_gb().interleave("search", ranker, FALLBACK, max_items=2)
    assert (result.result, result.reason, result.variation) == (["a", "b"], "rankerFailed", "popular")
    assert "ranker down" in caplog.text


@pytest.mark.asyncio
async def test_unreadable_item_is_the_failure_of_its_ranker(caplog):
    lists = {"popular": [{"sku": "a"}], "buyers": [{"sku": "b"}, {"name": "no sku"}]}
    gb, client = make_gb(), await make_client()

    def sku(item):
        return item["sku"]

    for result in (
        gb.interleave("search", lambda c: lists[c["list"]], FALLBACK, get_item_id=sku),
        await client.interleave("search", lambda c: lists[c["list"]], FALLBACK, USER, get_item_id=sku),
    ):
        assert (result.result, result.reason) == ([{"sku": "a"}], "rankerFailed")
    assert "KeyError: 'sku'" in caplog.text

    lists["popular"], lists["buyers"] = lists["buyers"], lists["popular"]
    with pytest.raises(KeyError):
        gb.interleave("search", lambda c: lists[c["list"]], FALLBACK, get_item_id=sku)


@pytest.mark.asyncio
async def test_async_serves_the_fallback_when_no_payload_was_loaded():
    result = await GrowthBookClient().interleave("search", get_list, FALLBACK, USER)
    assert (result.result, result.reason) == (LISTS["fallback"], "noExperiment")


@pytest.mark.parametrize("definition", [
    None, "junk", {}, {"variations": None}, {"variations": ["a", "b"]}, {"variations": {"a": 1, "b": 2}},
])
def test_malformed_definitions_serve_the_fallback(definition):
    gb = make_gb({"features": {"$interleave:search": FLAG}, "interleavings": {"search": definition}})
    assert gb.interleave("search", get_list, FALLBACK).result == LISTS["fallback"]
    assert gb.get_interleave_rankers() == {}


@pytest.mark.parametrize("interleavings", [None, [], "junk"])
def test_malformed_section(interleavings):
    gb = make_gb({"features": {"$interleave:search": FLAG}, "interleavings": interleavings})
    assert gb.interleave("search", get_list, FALLBACK).reason == "noExperiment"
    assert gb.get_interleave_rankers() == {}


def test_ranking_id_defaults_to_a_uuid_and_replays_the_draft():
    gb = make_gb()
    first = gb.interleave("search", get_list, FALLBACK)
    assert uuid.UUID(first.ranking_id).version == 4
    assert gb.interleave("search", get_list, FALLBACK).ranking_id != first.ranking_id
    assert gb.interleave("search", get_list, FALLBACK, ranking_id=first.ranking_id).result == first.result


@dataclass
class Product:
    id: object


class Category(str, enum.Enum):
    SHOES = "shoes"


@numbers.Integral.register
class NumpyInt:
    """Like numpy.int64: a registered Integral that isn't an int"""
    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value


@pytest.mark.parametrize("item, expected", [
    ("a", "a"), ("", ""), (7, "7"), (0, "0"), (1.0, "1"), (1.5, "1.5"), (Decimal("2.50"), "2.5"),
    # Beyond 2**53, where a JS number would lose digits and merge two items
    (2**53 + 1, "9007199254740993"),
    (Decimal(2**53 + 1), "9007199254740993"), (Decimal("1E+2"), "100"), (Decimal("1e21"), "1e+21"),
    (Decimal("NaN"), "NaN"), (Decimal("-0"), "0"),
    (NumpyInt(2**53 + 1), "9007199254740993"), ({"id": NumpyInt(2**53 + 1)}, "9007199254740993"),
    # What json.dumps writes for the item_id of a click
    (Category.SHOES, "shoes"), ({"id": Category.SHOES}, "shoes"),
    (True, ""), (None, ""), ({}, ""), (object(), ""),
    ({"id": "a"}, "a"), ({"id": 3}, "3"), ({"id": None}, ""),
    (Product("p"), "p"), (Product(4), "4"), (Product(None), ""),
    (Product(uuid.UUID(int=1)), "00000000-0000-0000-0000-000000000001"),
])
def test_default_item_id(item, expected):
    assert default_item_id(item) == expected


def test_any_iterable_of_objects_can_be_ranked():
    products = {k: Product(k) for k in "abcdexyz"}
    result = make_gb().interleave(
        "search", lambda config: (products[k] for k in get_list(config)), FALLBACK, ranking_id="r1",
    )
    assert [p.id for p in result.result] == ["a", "b", "x", "c", "d", "y", "e", "z"]
    assert all(p is products[p.id] for p in result.result)


def test_negative_max_items_returns_nothing():
    gb = make_gb()
    assert gb.interleave("search", get_list, FALLBACK, max_items=-1).result == []
    assert gb.interleave("search", get_list, FALLBACK, max_items=-1, enabled=False).result == []


def test_a_draft_is_fair():
    # Every contested round gives each ranker one item, and the coin is even
    leads = 0
    for i in range(400):
        exposures = []
        gb = make_gb(on_interleave_exposure=lambda e, user: exposures.append(e))
        gb.interleave("search", get_list, FALLBACK, ranking_id=f"r{i}")
        won = [item["variation"] for item in exposures[0]["items"] if item["competitive"]]
        assert won.count("popular") == won.count("buyers-pick") > 0
        leads += won[0] == "popular"
    assert 150 < leads < 250


def test_changing_a_config_does_not_reach_the_payload():
    gb = make_gb()

    def ranker(config):
        items = get_list(config)
        config["list"] = "fallback"
        return items

    gb.interleave("search", ranker, FALLBACK)
    gb.get_interleave_rankers_for_key("search")[0].config["list"] = "fallback"
    assert gb.interleave("search", ranker, FALLBACK, ranking_id="r1").result[:3] == ["a", "b", "x"]


# --- Reporting -------------------------------------------------------------


def test_exposure_is_reported_once_per_call_with_the_user():
    seen = []
    gb = make_gb(on_interleave_exposure=lambda e, user: seen.append((e, user.attributes)))
    gb.set_event_logger(lambda name, props, user: seen.append((name, props, user.attributes)))
    for _ in range(2):
        gb.interleave("search", get_list, FALLBACK, ranking_id="r1")
    assert len(seen) == 4
    exposure, attributes = seen[0]
    assert attributes == {"id": "u1"}
    name, props, attributes = seen[1]
    assert name == EVENT_INTERLEAVE_EXPOSURE == "Interleave Exposure"
    assert props == exposure and props["items"][0] is not exposure["items"][0]
    assert attributes == {"id": "u1"}
    json.dumps(exposure)


def test_failing_consumers_do_not_break_serving(caplog):
    events = []

    def on_exposure(exposure, user):
        exposure["items"].clear()
        raise RuntimeError("callback down")

    gb = make_gb(on_interleave_exposure=on_exposure)
    gb.set_event_logger(lambda name, props, user: events.append(props))
    assert gb.interleave("search", get_list, FALLBACK).in_experiment
    assert "callback down" in caplog.text
    assert len(events[0]["items"]) == 8

    def broken_logger(name, props, user):
        raise RuntimeError("logger down")

    gb.set_event_logger(broken_logger)
    assert gb.interleave("search", get_list, FALLBACK).in_experiment
    assert "logger down" in caplog.text


@pytest.mark.asyncio
async def test_failing_consumers_do_not_break_serving_async(caplog):
    async def fails(*args):
        raise RuntimeError("consumer down")

    client = await make_client(on_interleave_exposure=fails, event_logger=fails)
    assert (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment
    await client.close()
    assert caplog.text.count("RuntimeError: consumer down") == 2


@pytest.mark.asyncio
async def test_missing_consumer_warns_once(caplog):
    gb, client = make_gb(), await make_client()
    for _ in range(3):
        gb.interleave("search", get_list, FALLBACK)
        await client.interleave("search", get_list, FALLBACK, USER)
    assert caplog.text.count("are not being recorded") == 2  # one per client


@pytest.mark.asyncio
async def test_exposure_describes_the_user_the_call_was_made_for():
    seen = []
    client = await make_client(on_interleave_exposure=lambda e, user: seen.append((e["hashValue"], user.attributes)))
    user = UserContext(attributes={"id": "u1"})

    async def ranker(config):
        user.attributes["id"] = "someone-else"
        return get_list(config)

    await client.interleave("search", ranker, FALLBACK, user)
    assert seen == [("u1", {"id": "u1"})]


# --- Async concurrency -----------------------------------------------------


@pytest.mark.asyncio
async def test_async_rankers_run_concurrently():
    client = await make_client()
    both = []
    started = asyncio.Event()

    async def ranker(config):
        both.append(config["list"])
        if len(both) == 2:
            started.set()
        await asyncio.wait_for(started.wait(), 5)
        return get_list(config)

    assert (await client.interleave("search", ranker, FALLBACK, USER)).in_experiment


@pytest.mark.asyncio
async def test_first_ranker_failing_cancels_the_second():
    client = await make_client()
    cancelled = []

    async def ranker(config):
        if config["list"] == "popular":
            await asyncio.sleep(0)
            raise RuntimeError("ranker down")
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    with pytest.raises(RuntimeError, match="ranker down"):
        await client.interleave("search", ranker, FALLBACK, USER)
    assert cancelled == [True]


@pytest.mark.asyncio
async def test_second_ranker_being_cancelled_is_its_own_failure():
    client = await make_client()

    async def ranker(config):
        if config["list"] == "buyers":
            shared = asyncio.get_running_loop().create_future()
            shared.cancel()
            await shared
        return get_list(config)

    result = await client.interleave("search", ranker, FALLBACK, USER)
    assert (result.result, result.reason) == (LISTS["popular"], "rankerFailed")


@pytest.mark.asyncio
@pytest.mark.parametrize("fast", ["popular", None])
async def test_cancelling_the_call_cancels_both_rankers(fast):
    client = await make_client()
    running = set()

    async def ranker(config):
        name = config["list"]
        if name != fast:
            running.add(name)
            try:
                await asyncio.sleep(60)
            finally:
                running.discard(name)
        return get_list(config)

    task = asyncio.ensure_future(client.interleave("search", ranker, FALLBACK, USER))
    for _ in range(5):
        await asyncio.sleep(0)
    assert running
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert running == set()


def test_sync_calls_rankers_on_the_calling_thread():
    threads = []
    make_gb().interleave("search", lambda c: threads.append(threading.get_ident()) or get_list(c), FALLBACK)
    assert threads == [threading.get_ident()] * 2


# --- Payloads --------------------------------------------------------------


KEY = b64encode(b"0123456789abcdef").decode()


def encrypt(value):
    iv = b"\0" * 16
    padder = padding.PKCS7(128).padder()
    data = padder.update(json.dumps(value).encode()) + padder.finalize()
    encryptor = Cipher(algorithms.AES(b"0123456789abcdef"), modes.CBC(iv)).encryptor()
    return b64encode(iv).decode() + "." + b64encode(encryptor.update(data) + encryptor.finalize()).decode()


def encrypted_payload():
    data = payload()
    return {
        "features": {},
        "encryptedFeatures": encrypt(data["features"]),
        "encryptedInterleavings": encrypt(data["interleavings"]),
    }


@pytest.mark.asyncio
async def test_encrypted_interleavings():
    gb = make_gb(encrypted_payload(), decryption_key=KEY)
    client = await make_client(encrypted_payload(), decryption_key=KEY)
    assert gb.interleave("search", get_list, FALLBACK).in_experiment
    assert (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment


def test_undecryptable_interleavings_do_not_block_the_payload(caplog):
    data = feature_repo.decrypt_payload_sections(
        {"features": {"f": {"defaultValue": 1}}, "encryptedInterleavings": "bad"}, KEY,
    )
    assert data == {"features": {"f": {"defaultValue": 1}}}
    assert "Failed to decrypt interleavings" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("update, active", [
    # The server leaves the section out once no experiment is running
    ({"features": {"$interleave:search": FLAG}}, False),
    ({"features": {"$interleave:search": FLAG}, "interleavings": None}, False),
    ({"interleavings": {}}, False),
    ({"savedGroups": {}}, True),
])
async def test_payload_updates(update, active):
    gb, client = make_gb(), await make_client()
    gb.set_payload(update)
    await client.set_payload(update)
    assert gb.interleave("search", get_list, FALLBACK).in_experiment is active
    assert (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment is active
    assert bool(client.reduce_payload(USER).get("interleavings")) is active


@pytest.mark.asyncio
async def test_set_features_keeps_interleavings():
    gb, client = make_gb(), await make_client()
    gb.set_features({"$interleave:search": FLAG, "f": {"defaultValue": 1}})
    await client.set_features({"$interleave:search": FLAG, "f": {"defaultValue": 1}})
    assert gb.interleave("search", get_list, FALLBACK).in_experiment
    assert (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment


@pytest.mark.asyncio
async def test_repository_refreshes_reach_the_client():
    repo = EnhancedFeatureRepository("https://api.invalid", f"sdk-{uuid.uuid4()}", KEY)
    client = GrowthBookClient()
    repo.add_callback(client._feature_update_callback)

    async def active():
        return (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment

    await repo._handle_sse_event({"type": "features", "data": json.dumps(encrypted_payload())})
    assert await active()
    # Plaintext features next to an encrypted section are decrypted too
    await repo._handle_sse_event({"type": "features", "data": json.dumps({
        "features": payload()["features"], "encryptedInterleavings": encrypt(payload()["interleavings"]),
    })})
    assert await active()
    await repo._handle_sse_event({"type": "features", "data": json.dumps({"features": payload()["features"]})})
    assert not await active()


@pytest.mark.asyncio
async def test_remote_eval_reads_the_users_payload(monkeypatch):
    # The proxy replaces the rule with the value it forces
    data = {**payload(), "features": {"$interleave:search": {"defaultValue": {"interleave": True}}}}
    client = GrowthBookClient(Options(
        api_host="https://proxy.invalid", client_key=f"sdk-{uuid.uuid4()}", remote_eval=True, refresh_strategy=None,
    ))

    async def fetch(*args, **kwargs):
        return data

    monkeypatch.setattr(client._features_repository, "fetch_remote_eval", fetch)
    client._global_context = GlobalContext(options=client.options)
    assert (await client.interleave("search", get_list, FALLBACK, USER)).in_experiment


# --- Rankers ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_interleave_rankers():
    data = payload()
    data["features"]["$interleave:one"] = FLAG
    data["interleavings"]["one"] = {**DEFINITION, "variations": DEFINITION["variations"][:1]}
    data["interleavings"]["no-flag"] = DEFINITION
    # Targeting is ignored: a background job has no user
    for source in (make_gb(data, attributes={}), await make_client(data)):
        rankers = source.get_interleave_rankers()
        assert list(rankers) == ["search"]
        assert [(r.key, r.config) for r in rankers["search"]] == [
            ("popular", {"list": "popular"}), ("buyers-pick", {"list": "buyers"}),
        ]
        assert source.get_interleave_rankers_for_key("search") == rankers["search"]
        for key in ("one", "no-flag", "unknown"):
            assert source.get_interleave_rankers_for_key(key) == []


def test_no_rankers_before_a_payload():
    assert GrowthBook().get_interleave_rankers() == {}
    assert GrowthBookClient().get_interleave_rankers() == {}
    assert GrowthBookClient().get_interleave_rankers_for_key("search") == []
