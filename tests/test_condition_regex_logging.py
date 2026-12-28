import logging

import pytest

from growthbook import GrowthBook, GrowthBookClient, UserContext
from growthbook.common_types import Options


# Valid in JavaScript, "bad character range" in Python
EMAIL = r"^[\w-\.]+@([\w-]+\.)+[\w-]{2,4}$"
CASES = [
    # operator, pattern, email, rule applies, pattern is invalid
    ("$regex", EMAIL, "ann@example.com", False, True),
    ("$regexi", EMAIL, "ann@example.com", False, True),
    ("$notRegex", EMAIL, "ann@example.com", True, True),
    ("$notRegexi", EMAIL, "ann@example.com", True, True),
    ("$regex", r"@example\.com$", "ann@example.com", True, False),
    ("$regexi", r"@EXAMPLE\.com$", "ann@example.com", True, False),
    ("$notRegex", r"@EXAMPLE\.com$", "ann@example.com", True, False),
    ("$notRegexi", r"@EXAMPLE\.com$", "ann@example.com", False, False),
    # Not a string, which is no fault of the pattern
    ("$regex", "5", 5, False, False),
    ("$regex", "^ann", None, False, False),
    ("$notRegex", "^ann", None, True, False),
]


def features(operator, pattern):
    rule = {"condition": {"email": {operator: pattern}}, "force": True}
    return {"flag": {"defaultValue": False, "rules": [rule]}}


def assert_warning(caplog, operator, pattern, invalid):
    messages = [
        record.getMessage() for record in caplog.records
        if record.name == "growthbook.core" and record.levelno >= logging.WARNING
    ]
    assert len(messages) == (1 if invalid else 0)
    if invalid:
        assert f"Invalid {operator} pattern" in messages[0]
        assert repr(pattern) in messages[0]
        assert "bad character range" in messages[0]


@pytest.mark.parametrize("operator,pattern,email,applies,invalid", CASES)
def test_sync_condition_regex_warning(caplog, operator, pattern, email, applies, invalid):
    gb = GrowthBook(attributes={"id": "1", "email": email}, features=features(operator, pattern))
    try:
        with caplog.at_level(logging.WARNING, logger="growthbook.core"):
            assert gb.is_on("flag") is applies
        assert_warning(caplog, operator, pattern, invalid)
    finally:
        gb.destroy()


@pytest.mark.asyncio
@pytest.mark.parametrize("operator,pattern,email,applies,invalid", CASES)
async def test_async_condition_regex_warning(caplog, operator, pattern, email, applies, invalid):
    client = GrowthBookClient(Options())
    try:
        await client.set_features(features(operator, pattern))
        user = UserContext(attributes={"id": "1", "email": email})
        with caplog.at_level(logging.WARNING, logger="growthbook.core"):
            assert await client.is_on("flag", user) is applies
        assert_warning(caplog, operator, pattern, invalid)
    finally:
        await client.close()
