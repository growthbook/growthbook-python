import logging

import pytest

from growthbook import Experiment, GrowthBook, GrowthBookClient, UserContext
from growthbook.common_types import Options


CASES = [
    ("???***[)", True, True),
    (r"^/pricing$", True, False),
    (r"^/other$", False, False),
]


def assert_warning(caplog, pattern, invalid):
    records = [
        record for record in caplog.records
        if record.name == "growthbook.core" and record.levelno >= logging.WARNING
    ]
    assert len(records) == (1 if invalid else 0)
    if invalid:
        assert "Invalid experiment URL regex" in records[0].getMessage()
        assert pattern in records[0].getMessage()


@pytest.mark.parametrize("pattern,included,invalid", CASES)
def test_sync_url_regex_warning_preserves_targeting(caplog, pattern, included, invalid):
    gb = GrowthBook(attributes={"id": "1"}, url="https://example.com/pricing")
    try:
        with caplog.at_level(logging.WARNING, logger="growthbook.core"):
            result = gb.run(Experiment(key="url-logging", variations=[0, 1], url=pattern))
        assert result.inExperiment is included
        assert_warning(caplog, pattern, invalid)
    finally:
        gb.destroy()


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern,included,invalid", CASES)
async def test_async_url_regex_warning_preserves_targeting(caplog, pattern, included, invalid):
    client = GrowthBookClient(Options(url="https://example.com/pricing"))
    try:
        await client.set_features({})
        with caplog.at_level(logging.WARNING, logger="growthbook.core"):
            result = await client.run(
                Experiment(key="url-logging", variations=[0, 1], url=pattern),
                UserContext(attributes={"id": "1"}),
            )
        assert result.inExperiment is included
        assert_warning(caplog, pattern, invalid)
    finally:
        await client.close()
