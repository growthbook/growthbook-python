"""default_hash_version: the hash version for rollouts and experiments that
don't set their own. Mirrors the JS SDK's default-hash-version.test.ts."""

from typing import Any, Dict, List, Optional

import pytest

from growthbook import Experiment, FeatureRule, GrowthBook, GrowthBookClient, Options, UserContext

IDS = ["user%d" % i for i in range(200)]


def rollout(hash_version: Optional[int] = None) -> Dict[str, Any]:
    rule: Dict[str, Any] = {"force": True, "coverage": 0.5, "hashAttribute": "id"}
    if hash_version is not None:
        rule["hashVersion"] = hash_version
    return {"f": {"defaultValue": False, "rules": [rule]}}


def new_gb(user_id: str, default_hash_version: Optional[int], **kwargs: Any) -> GrowthBook:
    if default_hash_version is not None:
        kwargs["default_hash_version"] = default_hash_version
    return GrowthBook(attributes={"id": user_id}, **kwargs)


def eval_all(features: Dict[str, Any], default_hash_version: Optional[int] = None) -> List[bool]:
    results = []
    for user_id in IDS:
        gb = new_gb(user_id, default_hash_version, features=features)
        results.append(gb.is_on("f"))
        gb.destroy()
    return results


def run_all(default_hash_version: Optional[int] = None, hash_version: Optional[int] = None) -> List[int]:
    results = []
    for user_id in IDS:
        gb = new_gb(user_id, default_hash_version)
        results.append(gb.run(Experiment(key="exp", variations=[0, 1], hashVersion=hash_version)).value)
        gb.destroy()
    return results


V1 = eval_all(rollout(1))
V2 = eval_all(rollout(2))


def test_versions_differ():
    assert V1 != V2


def test_defaults_to_version_1():
    assert eval_all(rollout()) == V1


def test_applies_to_rollouts_without_a_hash_version():
    assert eval_all(rollout(), 2) == V2


def test_does_not_override_a_rules_own_hash_version():
    assert eval_all(rollout(1), 2) == V1


def test_applies_to_inline_experiments():
    assert run_all(2) == run_all(None, 2)
    assert run_all(2) != run_all()


@pytest.mark.asyncio
async def test_applies_to_growthbook_client():
    client = GrowthBookClient(Options(default_hash_version=2))
    try:
        await client.set_features(rollout())
        results = [
            await client.is_on("f", UserContext(attributes={"id": user_id}))
            for user_id in IDS
        ]
    finally:
        await client.close()
    assert results == V2


def test_an_unset_hash_version_stays_unset():
    # The default belongs to the client, not the definition: serializing a rule
    # must not pin it to a version the evaluating SDK may not be using.
    assert FeatureRule(force=True, coverage=0.5).hashVersion is None
    assert "hashVersion" not in FeatureRule(force=True, coverage=0.5).to_dict()
    assert FeatureRule(force=True, hashVersion=1).to_dict()["hashVersion"] == 1
    assert Experiment(key="exp", variations=[0, 1]).hashVersion is None
