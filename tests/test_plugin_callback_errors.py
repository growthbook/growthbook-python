"""Plugin callback failures must not prevent other tracking callbacks."""

from functools import partial

import pytest

from growthbook import (
    Experiment,
    GrowthBook,
    GrowthBookClient,
    Options,
    UserContext,
    growthbook_tracking_plugin,
)


def failing_callback(*args, **kwargs):
    raise RuntimeError("additional tracking failed")


class FailingCallback:
    def __call__(self, *args, **kwargs):
        return failing_callback(*args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_kind", ["sync", "async"])
@pytest.mark.parametrize(
    "additional_callback, callback_name",
    [
        (failing_callback, "failing_callback"),
        (partial(failing_callback), "partial"),
        (FailingCallback(), "FailingCallback"),
    ],
)
async def test_failing_additional_callback_preserves_original_tracking(
    client_kind, additional_callback, callback_name, caplog
):
    tracked = []

    def on_experiment_viewed(experiment, result, user_context):
        tracked.append((experiment.key, result.inExperiment, user_context.attributes["id"]))

    plugin = growthbook_tracking_plugin(additional_callback=additional_callback)
    experiment = Experiment(key="callback-errors", variations=[0, 1])
    if client_kind == "sync":
        client = GrowthBook(
            attributes={"id": "user"},
            on_experiment_viewed=on_experiment_viewed,
            plugins=[plugin],
        )
        try:
            assert client.run(experiment).inExperiment
        finally:
            client.destroy()
    else:
        client = GrowthBookClient(Options(
            on_experiment_viewed=on_experiment_viewed, tracking_plugins=[plugin],
        ))
        try:
            await client.set_features({})
            assert (await client.run(experiment, UserContext(attributes={"id": "user"}))).inExperiment
        finally:
            await client.close()

    assert tracked == [("callback-errors", True, "user")]
    assert f"Error in {callback_name}: additional tracking failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [None, "additional", "original"])
async def test_async_callbacks_run_with_tracking_plugin(failing, caplog):
    """The async client accepts coroutine callbacks; the plugin must not drop them."""
    calls = []

    async def additional(experiment, result, user_context):
        calls.append("additional")
        if failing == "additional":
            raise RuntimeError("collector down")

    async def original(experiment, result, user_context):
        calls.append(user_context.attributes["id"])
        if failing == "original":
            raise RuntimeError("collector down")

    client = GrowthBookClient(Options(
        on_experiment_viewed=original,
        tracking_plugins=[growthbook_tracking_plugin(additional_callback=additional)],
    ))
    try:
        await client.set_features({})
        await client.run(Experiment(key="exp", variations=[0, 1]), UserContext(attributes={"id": "user"}))
    finally:
        await client.close()

    assert sorted(calls) == ["additional", "user"]
    assert ("collector down" in caplog.text) == bool(failing)
