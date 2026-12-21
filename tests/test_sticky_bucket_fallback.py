import copy
from typing import Any, Dict, List
from unittest.mock import AsyncMock, patch

import pytest

from growthbook import Experiment, GrowthBook, InMemoryStickyBucketService
from growthbook.common_types import Options, UserContext
from growthbook.growthbook_client import EnhancedFeatureRepository, GrowthBookClient


class RecordingService(InMemoryStickyBucketService):
    """Hands out and stores copies, like a service backed by a database."""

    def __init__(self) -> None:
        super().__init__()
        self.saves: List[Dict[str, Any]] = []

    def get_assignments(self, attributeName: str, attributeValue: str) -> Any:
        return copy.deepcopy(super().get_assignments(attributeName, attributeValue))

    def save_assignments(self, doc: Dict[str, Any]) -> None:
        self.saves.append(copy.deepcopy(doc))
        super().save_assignments(copy.deepcopy(doc))


def make_service() -> RecordingService:
    service = RecordingService()
    for name, value, assignments in (
        ("deviceId", "d1", {"checkout__0": "1"}),
        ("id", "1", {"other__0": "0"}),
    ):
        service.docs[service.get_key(name, value)] = {
            "attributeName": name, "attributeValue": value, "assignments": assignments,
        }
    return service


def make_experiment() -> Experiment:
    # The weights send every user without a sticky bucket to "old".
    return Experiment(
        key="checkout",
        variations=["old", "new"],
        weights=[1, 0],
        meta=[{"key": "0"}, {"key": "1"}],
        hashAttribute="id",
        fallbackAttribute="deviceId",
    )


SAVED = {
    "attributeName": "id",
    "attributeValue": "1",
    "assignments": {"other__0": "0", "checkout__0": "1"},
}


def test_fallback_assignment_is_saved_to_an_existing_doc():
    service = make_service()

    def run(device: str) -> Any:
        gb = GrowthBook(
            attributes={"id": "1", "deviceId": device},
            sticky_bucket_service=service,
            sticky_bucket_identifier_attributes=["id", "deviceId"],
        )
        gb.refresh_sticky_buckets()
        try:
            return gb.run(make_experiment())
        finally:
            gb.destroy()

    assert run("d1").value == "new"
    assert service.saves == [SAVED]

    # The same user on another device keeps the variation.
    second = run("d2")
    assert second.value == "new"
    assert second.stickyBucketUsed is True


@pytest.mark.asyncio
async def test_fallback_assignment_is_saved_to_an_existing_doc_async():
    service = make_service()
    EnhancedFeatureRepository._instances = {}
    repository = "growthbook.growthbook_client.EnhancedFeatureRepository"
    options = Options(
        api_host="https://localhost.growthbook.io",
        client_key="test-key",
        sticky_bucket_service=service,
    )

    with patch("growthbook.FeatureRepository.load_features_async",
               new_callable=AsyncMock, return_value={"features": {}, "savedGroups": {}}), \
            patch(f"{repository}.start_feature_refresh", new_callable=AsyncMock), \
            patch(f"{repository}.stop_refresh", new_callable=AsyncMock):
        async with GrowthBookClient(options) as client:
            first = await client.run(
                make_experiment(), UserContext(attributes={"id": "1", "deviceId": "d1"}))
            await client.flush_sticky_bucket_saves()

    assert first.value == "new"
    assert service.saves == [SAVED]
