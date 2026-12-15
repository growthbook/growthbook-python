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
