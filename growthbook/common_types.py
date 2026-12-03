#!/usr/bin/env python

import json
import logging
import math
import threading
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    List,
    NoReturn,
    Optional,
    Protocol,
    TypedDict,
    TypeVar,
    Union,
    Set,
    Tuple,
)
from enum import Enum
from abc import ABC, abstractmethod
from urllib.parse import urlparse as _urlparse

from typing_extensions import Required

# Runtime import (not TYPE_CHECKING): Options is a dataclass with a
# `tracking_plugins: Optional[List["PluginLike"]]` field, so the name must be
# resolvable at runtime for typing.get_type_hints(Options) and any dataclass
# introspection (pydantic, dacite, ...). plugins.base only imports stdlib at
# runtime, so this is cycle-free.
from .plugins.base import PluginLike

logger = logging.getLogger("growthbook")

# Seconds. Finite so a hung endpoint can't block startup forever; generous
# enough to survive a cold TLS handshake on a slow link. Stricter by design
# than SDKs that leave requests unbounded unless the caller sets a timeout.
DEFAULT_REQUEST_TIMEOUT = 2.0

# Bounded retry of a failed feature fetch: 1s, 2s, 4s, 8s, 16s, then stop and
# keep the best available features (cache or inline payload). Retries run in
# the background — the first attempt alone bounds startup.
DEFAULT_MAX_FETCH_RETRIES = 5
DEFAULT_FETCH_RETRY_MAX_DELAY = 16.0
FETCH_RETRY_INITIAL_DELAY = 1.0


def validate_fetch_retry_options(max_retries: Any, max_delay: Any) -> None:
    """Raise ValueError for an unusable retry configuration. 0 retries is
    valid and disables retrying."""
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(
            f"max_fetch_retries must be a non-negative integer, got {max_retries!r}"
        )
    if (
        isinstance(max_delay, bool)
        or not isinstance(max_delay, (int, float))
        or not math.isfinite(max_delay)
        or max_delay <= 0
    ):
        raise ValueError(
            f"fetch_retry_max_delay must be a positive number of seconds, got {max_delay!r}"
        )


def is_retryable_status(status: int) -> bool:
    """429 and 5xx are worth retrying. Any other 4xx (a wrong or revoked
    client key, an unknown endpoint) gets the same answer next time, so
    retrying it only adds requests and log lines."""
    return status == 429 or status >= 500


def fetch_retry_delay(attempt: int, max_delay: float) -> float:
    """Seconds to wait before retry number `attempt` (1-based): doubles from
    FETCH_RETRY_INITIAL_DELAY, capped at `max_delay`. Deterministic, so the
    logged delay is the delay actually waited."""
    return float(min(FETCH_RETRY_INITIAL_DELAY * (2 ** (attempt - 1)), max_delay))


def log_fetch_retry(attempt: int, total: int, delay: float) -> None:
    logger.warning(
        "Feature fetch failed. Retry attempt %d/%d in %dms.", attempt, total, round(delay * 1000)
    )


def log_fetch_retries_exhausted(total: int) -> None:
    logger.error(
        "Feature fetch failed after %d retries; keeping the best available "
        "features (cache or inline payload).", total
    )


class _Unset(Enum):
    """Sentinel type for "argument not passed", where None is itself a
    meaningful value (e.g. request_timeout=None waits indefinitely)."""
    TOKEN = 0


UNSET = _Unset.TOKEN

# Generic feature/experiment value type. Deliberately unbounded: a JSONValue
# bound would reject TypedDict/dataclass-shaped fallbacks (see JS SDK issue #1729,
# where the equivalent bound was shipped and then reverted).
T = TypeVar("T")

# The shape of a JSON-serializable value, mirroring the JS SDK's JSONValue.
# Used to annotate payload data; NOT used as a TypeVar bound (see note on T).
# bool precedes int because bool is an int subclass; int and float together
# cover the JS `number`.
JSONValue = Union[None, bool, int, float, str, List["JSONValue"], Dict[str, "JSONValue"]]

# Wire shapes: real payloads routinely omit keys, hence total=False.
class VariationMeta(TypedDict, total=False):
    key: str
    name: str
    passthrough: bool


class Filter(TypedDict, total=False):
    seed: str
    # A filter without ranges is meaningless; the eval loop indexes it directly.
    ranges: Required[List[Tuple[float, float]]]
    hashVersion: int
    attribute: str


# Contextual bandit payload types. The server ships a top-level
# "contextualBandits" map keyed by bandit id; each entry holds per-leaf
# weight vectors computed server-side (Thompson sampling within decision-tree
# leaves). The SDK only picks the first leaf whose condition matches and
# buckets with that leaf's weights — no model evaluation happens client-side.

class PayloadFilters(TypedDict, total=False):
    """Filters for reduce_payload. Each list matches when any one of its values
    does, and every listed filter has to match."""
    projects: List[str]
    tags: List[str]
    # Custom field id -> values to match
    customFields: Dict[str, List[Any]]


class ContextualBanditContext(TypedDict, total=False):
    leafId: Required[int]
    condition: Dict[str, Any]
    weights: Required[List[float]]


class ContextualBanditDefinition(TypedDict, total=False):
    banditVersion: int
    contexts: List[ContextualBanditContext]


# Assignment metadata attached to an Experiment/Result for a contextual
# bandit rule. banditVersion is omitted (never None) when the definition
# doesn't carry one — serialization must match the JS SDK byte-for-byte.
class ContextualBanditAssignment(TypedDict, total=False):
    leafId: Required[int]
    variationWeights: Required[List[float]]
    banditVersion: int


class Experiment(Generic[T]):
    def __init__(
        self,
        key: str,
        variations: List[T],
        weights: Optional[List[float]] = None,
        active: bool = True,
        status: str = "running",
        coverage: Optional[float] = None,
        condition: Optional[Dict[str, Any]] = None,
        namespace: Optional[Tuple[str, float, float]] = None,
        url: str = "",
        include: Optional[Any] = None,
        groups: Optional[List[Any]] = None,
        force: Optional[int] = None,
        hashAttribute: str = "id",
        fallbackAttribute: Optional[str] = None,
        hashVersion: Optional[int] = None,
        ranges: Optional[List[Tuple[float, float]]] = None,
        meta: Optional[List[VariationMeta]] = None,
        filters: Optional[List[Filter]] = None,
        seed: Optional[str] = None,
        name: Optional[str] = None,
        phase: Optional[str] = None,
        disableStickyBucketing: bool = False,
        bucketVersion: Optional[int] = None,
        minBucketVersion: Optional[int] = None,
        parentConditions: Optional[List[Dict[str, Any]]] = None,
        customFields: Optional[Dict[str, Any]] = None,
        contextualBandit: Optional[ContextualBanditAssignment] = None,
        # NoReturn makes literal unknown kwargs a checker error (like TS excess
        # property checks) while **dict payload splats (typed Any) still pass;
        # at runtime unknown payload keys are swallowed as before.
        **_ignored: NoReturn,
    ) -> None:
        self.key = key
        self.variations = variations
        self.weights = weights
        self.active = active
        self.coverage = coverage
        self.condition = condition
        self.namespace = namespace
        self.force = force
        self.hashAttribute = hashAttribute
        self.hashVersion = hashVersion or 1
        self.ranges = ranges
        self.meta = meta
        self.filters = filters
        self.seed = seed
        self.name = name
        self.phase = phase
        self.disableStickyBucketing = disableStickyBucketing
        self.bucketVersion = bucketVersion or 0
        self.minBucketVersion = minBucketVersion or 0
        self.parentConditions = parentConditions
        # Custom Fields defined for the experiment in the GrowthBook UI.
        # Arrives from the API as a flat dict (e.g. {"cfl_abc123": "value"}).
        self.customFields = customFields or {}
        self.contextualBandit = contextualBandit

        self.fallbackAttribute = None
        if not self.disableStickyBucketing:
            self.fallbackAttribute = fallbackAttribute

        # Deprecated properties
        self.status = status
        self.url = url
        self.include = include
        self.groups = groups

    def to_dict(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {
            "key": self.key,
            "variations": self.variations,
            "weights": self.weights,
            "active": self.active,
            # None means "no coverage set" and reads as full coverage, but an
            # explicit 0 must survive serialization (`or` would coerce it to 1).
            "coverage": self.coverage if self.coverage is not None else 1,
            "condition": self.condition,
            "namespace": self.namespace,
            "force": self.force,
            "hashAttribute": self.hashAttribute,
            "hashVersion": self.hashVersion,
            "ranges": self.ranges,
            "meta": self.meta,
            "filters": self.filters,
            "seed": self.seed,
            "name": self.name,
            "phase": self.phase,
        }

        if self.fallbackAttribute:
            obj["fallbackAttribute"] = self.fallbackAttribute
        if self.disableStickyBucketing:
            obj["disableStickyBucketing"] = True
        if self.bucketVersion:
            obj["bucketVersion"] = self.bucketVersion
        if self.minBucketVersion:
            obj["minBucketVersion"] = self.minBucketVersion
        if self.parentConditions:
            obj["parentConditions"] = self.parentConditions
        if self.customFields:
            obj["customFields"] = self.customFields
        if self.contextualBandit is not None:
            obj["contextualBandit"] = self.contextualBandit

        return obj

    def update(self, data: Dict[str, Any]) -> None:
        weights = data.get("weights", None)
        status = data.get("status", None)
        coverage = data.get("coverage", None)
        url = data.get("url", None)
        groups = data.get("groups", None)
        force = data.get("force", None)

        if weights is not None:
            self.weights = weights
        if status is not None:
            self.status = status
        if coverage is not None:
            self.coverage = coverage
        if url is not None:
            self.url = url
        if groups is not None:
            self.groups = groups
        if force is not None:
            self.force = force


class Result(Generic[T]):
    def __init__(
        self,
        variationId: int,
        inExperiment: bool,
        value: T,
        hashUsed: bool,
        hashAttribute: str,
        hashValue: str,
        featureId: Optional[str],
        meta: Optional[VariationMeta] = None,
        bucket: Optional[float] = None,
        stickyBucketUsed: bool = False,
        leafId: Optional[int] = None,
        variationWeights: Optional[List[float]] = None,
        banditVersion: Optional[int] = None,
    ) -> None:
        self.variationId = variationId
        self.inExperiment = inExperiment
        self.value = value
        self.hashUsed = hashUsed
        self.hashAttribute = hashAttribute
        self.hashValue = hashValue
        self.featureId = featureId or None
        self.bucket = bucket
        self.stickyBucketUsed = stickyBucketUsed
        # Contextual bandit exposure metadata; set only for real hashed
        # exposures of a contextual bandit rule.
        self.leafId = leafId
        self.variationWeights = variationWeights
        self.banditVersion = banditVersion

        self.key = str(variationId)
        self.name = ""
        self.passthrough = False

        if meta:
            if "name" in meta:
                self.name = meta["name"]
            if "key" in meta:
                self.key = meta["key"]
            if "passthrough" in meta:
                self.passthrough = meta["passthrough"]

    def to_dict(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {
            "featureId": self.featureId,
            "variationId": self.variationId,
            "inExperiment": self.inExperiment,
            "value": self.value,
            "hashUsed": self.hashUsed,
            "hashAttribute": self.hashAttribute,
            "hashValue": self.hashValue,
            "key": self.key,
            "stickyBucketUsed": self.stickyBucketUsed,
        }

        if self.bucket is not None:
            obj["bucket"] = self.bucket
        if self.name:
            obj["name"] = self.name
        if self.passthrough:
            obj["passthrough"] = True
        # The fallback leafId is -1, so these must be gated on None, not
        # truthiness.
        if self.leafId is not None:
            obj["leafId"] = self.leafId
        if self.variationWeights is not None:
            obj["variationWeights"] = self.variationWeights
        if self.banditVersion is not None:
            obj["banditVersion"] = self.banditVersion

        return obj

def _js_truthy(value: Any) -> bool:
    """JS truthiness: only None, False, 0, NaN and "" are falsy; [] and {} are truthy."""
    if value is None or value is False or value == "":
        return False
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == value and value != 0
    return True


class FeatureResult(Generic[T]):
    def __init__(
        self,
        value: Optional[T],
        source: str,
        experiment: Optional[Experiment[T]] = None,
        experimentResult: Optional[Result[T]] = None,
        ruleId: Optional[str] = None,
    ) -> None:
        self.value = value
        self.source = source
        self.ruleId = ruleId
        self.experiment = experiment
        self.experimentResult = experimentResult
        self.on = _js_truthy(value)
        self.off = not self.on

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "value": self.value,
            "source": self.source,
            "on": self.on,
            "off": self.off,
            "ruleId": self.ruleId or "",
        }
        if self.experiment:
            data["experiment"] = self.experiment.to_dict()
        if self.experimentResult:
            data["experimentResult"] = self.experimentResult.to_dict()

        return data

class Feature(object):
    def __init__(self, defaultValue: Any = None, rules: Optional[List[Union["FeatureRule", Dict[str, Any]]]] = None) -> None:
        if rules is None:
            rules = []
        self.defaultValue = defaultValue
        self.rules: List[FeatureRule] = [
            r if isinstance(r, FeatureRule) else FeatureRule(**r) for r in rules
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "defaultValue": self.defaultValue,
            "rules": [rule.to_dict() for rule in self.rules],
        }


# Default for FeatureRule's `force`, so that a rule forcing null can be told
# apart from a rule with no `force` at all.
_NO_FORCE: Any = object()


class FeatureRule(object):
    def __init__(
        self,
        id: Optional[str] = None,
        key: str = "",
        variations: Optional[List[Any]] = None,
        weights: Optional[List[float]] = None,
        coverage: Optional[float] = None,
        condition: Optional[Dict[str, Any]] = None,
        namespace: Optional[Tuple[str, float, float]] = None,
        force: Optional[Any] = _NO_FORCE,
        hashAttribute: str = "id",
        fallbackAttribute: Optional[str] = None,
        hashVersion: Optional[int] = None,
        range: Optional[Tuple[float, float]] = None,
        ranges: Optional[List[Tuple[float, float]]] = None,
        meta: Optional[List[VariationMeta]] = None,
        filters: Optional[List[Filter]] = None,
        seed: Optional[str] = None,
        name: Optional[str] = None,
        phase: Optional[str] = None,
        disableStickyBucketing: bool = False,
        bucketVersion: Optional[int] = None,
        minBucketVersion: Optional[int] = None,
        parentConditions: Optional[List[Dict[str, Any]]] = None,
        tracks: Optional[List[Dict[str, Any]]] = None,
        contextualBanditRef: Optional[str] = None,
        contextualVariations: Optional[List[Any]] = None,
        # See Experiment.__init__: checker-strict, runtime-permissive.
        **_ignored: NoReturn,
    ) -> None:

        if disableStickyBucketing:
            fallbackAttribute = None

        self.id = id
        self.key = key
        self.variations = variations
        self.weights = weights
        self.coverage = coverage
        self.condition = condition
        self.namespace = namespace
        # A rule given `force` is a force rule even when the value is null, as
        # in the JS SDK (`"force" in rule`): null is a valid JSON feature value.
        self._forces_null = force is None
        self.force = None if force is _NO_FORCE else force
        self.hashAttribute = hashAttribute
        self.fallbackAttribute = fallbackAttribute
        self.hashVersion = hashVersion or 1
        self.range = range
        self.ranges = ranges
        self.meta = meta
        self.filters = filters
        self.seed = seed
        self.name = name
        self.phase = phase
        self.disableStickyBucketing = disableStickyBucketing
        self.bucketVersion = bucketVersion or 0
        self.minBucketVersion = minBucketVersion or 0
        self.parentConditions = parentConditions
        # Remote-eval rules carry pre-evaluated experiment tracking events on
        # the force branch; see _fireRuleTracks in core.py.
        self.tracks = tracks
        # Contextual bandit rules carry their variations under
        # contextualVariations (capability-gated key) so bandit-unaware SDKs
        # skip the rule instead of bucketing on stale weights.
        self.contextualBanditRef = contextualBanditRef
        self.contextualVariations = contextualVariations

    @property
    def is_force_rule(self) -> bool:
        """Whether the rule serves `force` (which may be null) instead of running an experiment."""
        return self.force is not None or self._forces_null

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        if self.id:
            data["id"] = self.id
        if self.key:
            data["key"] = self.key
        if self.variations is not None:
            data["variations"] = self.variations
        if self.weights is not None:
            data["weights"] = self.weights
        # 0 is kept: a rule with no coverage includes nobody
        if self.coverage is not None and self.coverage != 1:
            data["coverage"] = self.coverage
        if self.condition is not None:
            data["condition"] = self.condition
        if self.namespace is not None:
            data["namespace"] = self.namespace
        if self.is_force_rule:
            data["force"] = self.force
        if self.hashAttribute != "id":
            data["hashAttribute"] = self.hashAttribute
        if self.hashVersion:
            data["hashVersion"] = self.hashVersion
        if self.range is not None:
            data["range"] = self.range
        if self.ranges is not None:
            data["ranges"] = self.ranges
        if self.meta is not None:
            data["meta"] = self.meta
        if self.filters is not None:
            data["filters"] = self.filters
        if self.seed is not None:
            data["seed"] = self.seed
        if self.name is not None:
            data["name"] = self.name
        if self.phase is not None:
            data["phase"] = self.phase
        if self.fallbackAttribute:
            data["fallbackAttribute"] = self.fallbackAttribute
        if self.disableStickyBucketing:
            data["disableStickyBucketing"] = True
        if self.bucketVersion:
            data["bucketVersion"] = self.bucketVersion
        if self.minBucketVersion:
            data["minBucketVersion"] = self.minBucketVersion
        if self.parentConditions:
            data["parentConditions"] = self.parentConditions
        if self.tracks:
            data["tracks"] = self.tracks
        if self.contextualBanditRef:
            data["contextualBanditRef"] = self.contextualBanditRef
        if self.contextualVariations is not None:
            data["contextualVariations"] = self.contextualVariations

        return data

class AbstractStickyBucketService(ABC):
    # Assignment docs are Dict[str, Any] with a fixed shape:
    #   {"attributeName": str, "attributeValue": str, "assignments": Dict[str, str]}
    # Kept as plain dicts (not TypedDict) so third-party implementations
    # annotated with Dict stay compatible under type checking.
    @abstractmethod
    def get_assignments(self, attributeName: str, attributeValue: str) -> Optional[Dict[str, Any]]:
        pass

    @abstractmethod
    def save_assignments(self, doc: Dict[str, Any]) -> None:
        pass

    def get_key(self, attributeName: str, attributeValue: str) -> str:
        return f"{attributeName}||{attributeValue}"

    # By default, just loop through all attributes and call get_assignments
    # Override this method in subclasses to perform a multi-query instead
    def get_all_assignments(self, attributes: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        docs: Dict[str, Dict[str, Any]] = {}
        for attributeName, attributeValue in attributes.items():
            doc = self.get_assignments(attributeName, attributeValue)
            if doc:
                docs[self.get_key(attributeName, attributeValue)] = doc
        return docs


class AbstractAsyncStickyBucketService(ABC):
    """Async twin of AbstractStickyBucketService for network-backed stores
    (Redis, DynamoDB, ...). Only usable with the async GrowthBookClient;
    the sync GrowthBook class rejects it at construction."""

    @abstractmethod
    async def get_assignments(self, attributeName: str, attributeValue: str) -> Optional[Dict[str, Any]]:
        pass

    @abstractmethod
    async def save_assignments(self, doc: Dict[str, Any]) -> None:
        pass

    def get_key(self, attributeName: str, attributeValue: str) -> str:
        return f"{attributeName}||{attributeValue}"

    # By default, just loop through all attributes and call get_assignments
    # Override this method in subclasses to perform a multi-query instead
    async def get_all_assignments(self, attributes: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        docs = {}
        for attributeName, attributeValue in attributes.items():
            doc = await self.get_assignments(attributeName, attributeValue)
            if doc:
                docs[self.get_key(attributeName, attributeValue)] = doc
        return docs

@dataclass
class StackContext:
    id: Optional[str] = None
    evaluated_features: Set[str] = field(default_factory=set)

class FeatureRefreshStrategy(Enum):
    STALE_WHILE_REVALIDATE = 'HTTP_REFRESH'
    SERVER_SENT_EVENTS = 'SSE'
@dataclass
class UserContext:
    # user_id: Optional[str] = None
    url: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)
    groups: Dict[str, str] = field(default_factory=dict)
    forced_variations: Dict[str, Any] = field(default_factory=dict)
    # Caller-supplied forced feature values. Sent to the proxy in remote-eval
    # mode (wire format: list of [key, value] tuples, matches JS SDK).
    forced_features: Dict[str, Any] = field(default_factory=dict)
    overrides: Dict[str, Any] = field(default_factory=dict)
    sticky_bucket_assignment_docs: Dict[str, Any] = field(default_factory=dict)
    skip_all_experiments: bool = False
    # The remote saved groups the user is in, resolved by the app. None means
    # unresolved, which is not the same as no groups: rules using remote groups
    # then fail, "not in group" included. Evaluation reads them as the
    # __gb_remoteGroupIds attribute, over any value the attributes set for it.
    remote_group_ids: Optional[List[str]] = None


class TrackingCallback(Protocol):
    """Callback invoked when a user is assigned to an experiment variation.

    The parameter names are part of the contract: both the sync and async
    clients invoke this callback with keyword arguments (experiment=...,
    result=..., user_context=...), so implementations must use these exact
    names. Positional-only parameters cannot satisfy this contract.
    """

    def __call__(
        self,
        *,
        experiment: Experiment[Any],
        result: Result[Any],
        user_context: UserContext,
    ) -> None: ...


# Invoked positionally: (feature_key, feature_result, user_context).
FeatureUsageCallback = Callable[[str, "FeatureResult[Any]", UserContext], None]

# Invoked positionally: (event_name, properties, user_context). The sync
# GrowthBook client neither awaits nor schedules a returned value, so its
# event logger must be synchronous (an async def would produce a coroutine
# that is silently dropped).
EventLogger = Callable[[str, Dict[str, Any], UserContext], None]

# Async-client callback contracts (Options is consumed by GrowthBookClient):
# the async client schedules returned awaitables on the running loop, so
# implementations may be sync (return None) or async (return a coroutine).
# The sync GrowthBook client accepts the sync-only contracts above.
class AsyncTrackingCallback(Protocol):
    """Tracking callback for the async client. Same keyword-invocation
    contract as TrackingCallback (parameter names are part of the contract);
    additionally may be async — a returned awaitable is scheduled on the
    running loop, fire-and-forget."""

    def __call__(
        self,
        *,
        experiment: Experiment[Any],
        result: Result[Any],
        user_context: UserContext,
    ) -> Union[None, Awaitable[None]]: ...


AsyncFeatureUsageCallback = Callable[
    [str, "FeatureResult[Any]", UserContext], Union[None, Awaitable[None]]
]

# Async-client event logger: the async client awaits a returned coroutine,
# so implementations may be sync or async.
AsyncEventLogger = Callable[
    [str, Dict[str, Any], UserContext], Union[None, Awaitable[None]]
]


def snapshot_attributes(attributes: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive copy of a JSON-compatible attributes dict (dicts and lists
    are copied, scalars shared). Freezes the values used for bucketing and
    contextual bandit leaf routing so later caller mutations — including
    nested ones — can't change what an in-flight evaluation or a deferred
    callback observes."""
    def copy_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: copy_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [copy_value(v) for v in value]
        return value

    return {k: copy_value(v) for k, v in attributes.items()}


def _copy_remote_group_ids(user: Any) -> Optional[List[str]]:
    # getattr: duck-typed user contexts predate the field
    ids = getattr(user, "remote_group_ids", None)
    return list(ids) if ids is not None else None


def snapshot_user_context(user: "UserContext") -> "UserContext":
    """Call-time snapshot of every mutable evaluation input on a UserContext.

    The single freeze operation used wherever a context's data outlives the
    caller's synchronous control flow: evaluations that await (remote-eval
    fetch, sticky-bucket I/O) and remote-eval cache preloads, whose POST body
    can be serialized by a background SWR refresh long after the caller has
    moved on. Without it, a later caller mutation could change the request
    body while the cache key still describes the original attribute state."""
    return replace(
        user,
        attributes=snapshot_attributes(user.attributes),
        groups=snapshot_attributes(user.groups),
        forced_variations=snapshot_attributes(user.forced_variations),
        forced_features=snapshot_attributes(user.forced_features),
        overrides=snapshot_attributes(user.overrides),
        remote_group_ids=_copy_remote_group_ids(user),
    )


# Identity of one exposure: (hashAttribute, hashValue, experiment key,
# variation id). Same fields as JS getExperimentDedupeKey / Go
# TrackingData.DedupeKey, but a tuple instead of a joined string so field
# values containing a would-be delimiter can never make two distinct
# exposures collide.
TrackingDedupeKey = Tuple[str, str, str, str]


def tracking_dedupe_key(experiment: "Experiment[Any]", result: "Result[Any]") -> TrackingDedupeKey:
    return (
        result.hashAttribute,
        str(result.hashValue),
        experiment.key,
        str(result.variationId),
    )


def tracking_user_context(user: "UserContext") -> "UserContext":
    """Exposure-time snapshot of a user context for tracking and
    feature-usage callbacks (JS SDK: getTrackingUserContext).

    Attributes are copied recursively (the JS SDK only shallow-spreads;
    Python's threaded callers make nested mutation of a deferred callback's
    payload a realistic hazard, so this diverges deliberately)."""
    return replace(user, attributes=snapshot_attributes(user.attributes))


class TrackingBuffer:
    """Collector for deferred tracking calls: experiment exposures buffered
    during evaluation so a server can forward them to a client SDK (which
    fires them through its own tracking callback — JS setDeferredTrackingCalls
    / fireDeferredTrackingCalls). Buffering is independent of the tracking
    callback: when both are wired, the buffer is written first and the
    callback still fires (Go SDK semantics).

    Entries use the JS SDK's TrackingData shape —
    ``{"experiment": {...}, "result": {...}, "user": {"attributes", "url"}}``
    — JSON round-tripped at record time, so nothing the caller mutates
    afterwards can reach the buffer and every stored entry is guaranteed
    json.dumps-ready (an exposure carrying a non-JSON value is dropped and
    logged, never the batch). Deduped by tracking_dedupe_key, first exposure
    wins, insertion-ordered. Thread-safe: the async client may share one
    buffer across concurrent evaluations of the same request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: Dict[TrackingDedupeKey, Dict[str, Any]] = {}

    def record(self, experiment: "Experiment[Any]", result: "Result[Any]", user: "UserContext") -> None:
        key = tracking_dedupe_key(experiment, result)
        if key in self._calls:
            # Unlocked read is GIL-safe; the setdefault below closes the race
            # (first exposure wins). This only skips building the entry twice.
            return
        try:
            # JSON round-trip at record time (Go SDK: detachTrackingData).
            # It snapshots — to_dict() aliases nested mutables (variations,
            # condition, attribute values), so a shallow entry would let later
            # caller mutations reach the buffer — AND it guarantees the
            # json.dumps-ready contract per entry, so one exposure carrying a
            # non-JSON value (datetime, NaN, custom object) is dropped here
            # with a log instead of poisoning the whole forwarded batch at the
            # caller's json.dumps. Telemetry must never break evaluation.
            entry = json.loads(json.dumps({
                "experiment": experiment.to_dict(),
                "result": result.to_dict(),
                "user": {"attributes": user.attributes, "url": user.url},
            }, allow_nan=False))
        except Exception:
            logger.exception("Dropped deferred tracking call that cannot be JSON-serialized")
            return
        with self._lock:
            self._calls.setdefault(key, entry)

    def get_calls(self) -> List[Dict[str, Any]]:
        """Buffered exposures as detached copies (mutating them cannot corrupt
        the buffer, which get_calls leaves intact for a later read), ready for
        json.dumps. Non-destructive; pair with clear()."""
        with self._lock:
            snapshot = list(self._calls.values())
        return deepcopy(snapshot)

    def clear(self) -> None:
        with self._lock:
            self._calls.clear()


@dataclass
class Options:
    url: Optional[str] = None
    api_host: Optional[str] = "https://cdn.growthbook.io"
    client_key: Optional[str] = None
    decryption_key: Optional[str] = None
    cache_ttl: int = 60  # max_age: hard expiry for cached payloads (seconds).
    # Soft-expiry threshold (seconds). When set < cache_ttl AND remote_eval is
    # on, the async GrowthBookClient serves stale cached payloads inside
    # [stale_ttl, cache_ttl) and fires a fire-and-forget background refetch.
    # None = no SWR window (hard expiry at cache_ttl). Sync GrowthBook remote_eval
    # uses cache_ttl-only and ignores this field.
    stale_ttl: Optional[int] = None
    enabled: bool = True
    qa_mode: bool = False
    enable_dev_mode: bool = False
    # forced_variations: Dict[str, Any] = field(default_factory=dict)
    refresh_strategy: Optional[FeatureRefreshStrategy] = FeatureRefreshStrategy.STALE_WHILE_REVALIDATE
    sticky_bucket_service: Optional[Union[AbstractStickyBucketService, AbstractAsyncStickyBucketService]] = None
    sticky_bucket_identifier_attributes: Optional[List[str]] = None
    on_experiment_viewed: Optional[AsyncTrackingCallback] = None
    on_feature_usage: Optional[AsyncFeatureUsageCallback] = None
    tracking_plugins: Optional[List["PluginLike"]] = None
    # Per-phase overrides of request_timeout (declared last, below). Either
    # may be set on its own; whichever is None falls back to request_timeout.
    http_connect_timeout: Optional[float] = None
    http_read_timeout: Optional[float] = None
    event_logger: Optional[AsyncEventLogger] = None
    remote_eval: bool = False
    cache_key_attributes: Optional[List[str]] = None
    remote_eval_cache_size: int = 1000
    # Opt-in sticky bucket prefetch cache for the async client. 0 (default)
    # disables caching: assignments are fetched per evaluation context,
    # matching the JS SDK's server-side GrowthBookClient. When > 0, fetched
    # assignments are reused for this many seconds per attributes dict
    # (bounded staleness across workers), LRU-bounded by
    # sticky_bucket_cache_size. Non-positive values disable caching.
    sticky_bucket_cache_ttl: float = 0
    sticky_bucket_cache_size: int = 1000
    # Appended last so every existing positional argument keeps its meaning
    # (Options is a plain positional dataclass).
    # Seconds allowed for a feature fetch or remote-eval call — connect and
    # read alike. Finite by default so a slow or black-hole endpoint bounds
    # startup instead of blocking it: on timeout the SDK falls back to cache or
    # an inline payload. Pass None to opt out (the async client then keeps
    # aiohttp's own limit); 0, a negative or a non-finite value is rejected at
    # construction rather than silently meaning "no timeout".
    request_timeout: Optional[float] = DEFAULT_REQUEST_TIMEOUT
    # Also appended, after request_timeout, for the same reason.
    # Background retries after a failed initial fetch (see
    # DEFAULT_MAX_FETCH_RETRIES). 0 disables retrying.
    max_fetch_retries: int = DEFAULT_MAX_FETCH_RETRIES
    fetch_retry_max_delay: float = DEFAULT_FETCH_RETRY_MAX_DELAY


@dataclass
class GlobalContext:
    options: Options
    features: Dict[str, "Feature"] = field(default_factory=dict)
    saved_groups: Dict[str, Any] = field(default_factory=dict)
    # Payload "contextualBandits" map ({bandit id -> definition}), kept as
    # dicts (not materialized into classes) like saved_groups; the TypedDict
    # value type documents the wire shape for readers and checkers.
    contextual_bandits: Dict[str, ContextualBanditDefinition] = field(default_factory=dict)

@dataclass
class EvaluationContext:
    user: UserContext
    global_ctx: GlobalContext
    stack: StackContext
    # When set, core calls this instead of sticky_bucket_service.save_assignments
    # directly, letting the async client schedule persistence off the event loop.
    # None (the default) preserves the sync client's direct-call behavior.
    save_sticky_bucket_doc: Optional[Callable[[Dict[str, Any]], None]] = None
    # Client callbacks carried on the context rather than threaded through as
    # function parameters, so nested evaluations — prerequisites especially —
    # inherit them automatically (JS SDK: ctx.global.trackingCallback). A
    # recursive call site that forgets a parameter silently drops telemetry;
    # a shared context field cannot be forgotten.
    tracking_cb: Optional[Callable[["Experiment[Any]", "Result[Any]", UserContext], None]] = None
    callback_subscription: Optional[Callable[["Experiment[Any]", "Result[Any]"], None]] = None
    feature_usage_cb: Optional[Callable[[str, "FeatureResult[Any]", UserContext], None]] = None
    # Feature keys already reported through feature_usage_cb during this
    # evaluation — one usage event per key per top-level eval call, however
    # many times a prerequisite chain re-visits it. Allocated lazily by
    # _report_feature_usage: contexts are built on every evaluation, and evals
    # with no usage callback must not pay for the set.
    reported_features: Optional[Set[str]] = None
    # When set, every exposure produced by this evaluation (prerequisites and
    # passthrough included) is recorded here, before and independent of
    # tracking_cb.
    tracking_buffer: Optional[TrackingBuffer] = None


# ---------------------------------------------------------------------------
# Shared helpers used by both the sync GrowthBook class and the async
# GrowthBookClient. Living here (instead of one of the client modules) keeps
# the dependency direction one-way: clients depend on common_types, not on
# each other.
# ---------------------------------------------------------------------------


def features_from_dict(features_data: Optional[Dict[str, Any]]) -> Dict[str, "Feature"]:
    """Materialize a {key: feature_dict_or_Feature} mapping into Feature
    objects. Pass-through if a value is already a Feature."""
    out: Dict[str, "Feature"] = {}
    for key, feature in (features_data or {}).items():
        if isinstance(feature, Feature):
            out[key] = feature
        else:
            out[key] = Feature(
                rules=feature.get("rules", []),
                defaultValue=feature.get("defaultValue", None),
            )
    return out


def features_to_dicts(features_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The payload form of a {key: feature_dict_or_Feature} mapping: Feature and
    FeatureRule objects become the dicts they stand for, and dict features keep
    every other field (such as metadata) as they are."""
    out: Dict[str, Any] = {}
    for key, feature in (features_data or {}).items():
        if isinstance(feature, Feature):
            out[key] = feature.to_dict()
        elif isinstance(feature, dict) and isinstance(feature.get("rules"), list):
            out[key] = {
                **feature,
                "rules": [r.to_dict() if isinstance(r, FeatureRule) else r for r in feature["rules"]],
            }
        else:
            out[key] = feature
    return out


def build_remote_eval_payload(
    attributes: Optional[Dict[str, Any]],
    forced_variations: Optional[Dict[str, Any]],
    url: Optional[str],
    forced_features: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct the POST body for /api/eval/{client_key}. Single source of
    truth for the wire shape — both sync and async clients route through here.

    `forced_features` is the caller's natural dict shape; on the wire it
    becomes a list of `[key, value]` pairs (matches the JS SDK's
    `Array.from(map.entries())` — JS-arrays serialize identically to either
    Python tuples or lists, but we emit lists for in-memory parity)."""
    return {
        "attributes": attributes or {},
        "forcedFeatures": [[k, v] for k, v in (forced_features or {}).items()],
        "forcedVariations": forced_variations or {},
        "url": url or "",
    }


def is_cloud_host(api_host: Optional[str]) -> bool:
    """True if api_host points at GrowthBook Cloud (which doesn't expose
    /api/eval). Handles schemeless inputs like "cdn.growthbook.io" — naive
    urlparse on those returns no hostname."""
    raw = (api_host or "").strip()
    if not raw:
        return False
    parsed = _urlparse(raw if "://" in raw else "https://" + raw)
    host = parsed.hostname or ""
    return host == "growthbook.io" or host.endswith(".growthbook.io")


def resolve_request_timeouts(
    request_timeout: Optional[float],
    connect_timeout: Optional[float] = None,
    read_timeout: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Return the (connect, read) seconds to apply, validating as it goes.

    Each specific override stands on its own; whichever is None inherits
    request_timeout. `None` throughout means "wait forever" — an explicit
    opt-out, never the result of a falsy 0.

    Raises ValueError on a non-positive, non-finite or non-numeric value. Rejecting rather
    than clamping is deliberate: `timeout=0` reads as "no timeout" in several
    HTTP stacks, so silently accepting it would turn a typo into the unbounded
    wait this default exists to prevent."""
    for name, value in (
        ("request_timeout", request_timeout),
        ("http_connect_timeout", connect_timeout),
        ("http_read_timeout", read_timeout),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number of seconds, got {value!r}")
        if value <= 0:
            raise ValueError(
                f"{name} must be greater than 0, got {value!r}; "
                "pass None to wait indefinitely"
            )
        if not math.isfinite(value):
            # NaN slips past `<= 0` (every comparison is False) and infinity
            # is not a usable socket timeout; None is the way to opt out.
            raise ValueError(
                f"{name} must be a finite number of seconds, got {value!r}; "
                "pass None to wait indefinitely"
            )

    connect = connect_timeout if connect_timeout is not None else request_timeout
    read = read_timeout if read_timeout is not None else request_timeout
    return connect, read


def validate_remote_eval_options(
    client_key: Optional[str],
    decryption_key: Optional[str],
    sticky_bucket_service: Any,
    api_host: Optional[str],
) -> None:
    """Raise ValueError on any combination of options that's incompatible with
    remote-eval mode. Caller is responsible for any class-specific extras
    (e.g., the sync class's `stale_while_revalidate` flag, the async class's
    `refresh_strategy=STALE_WHILE_REVALIDATE`)."""
    if not client_key:
        raise ValueError("Must specify client_key for remote eval")
    if not api_host:
        # Without this guard, `_get_remote_eval_url(api_host, ...)` would fall
        # back to `https://cdn.growthbook.io` and POST `/api/eval/{key}` to
        # Cloud, which doesn't expose that endpoint — surfacing as an opaque
        # 404 (or SSL/connectivity error) instead of a clear config error.
        # The sync class's `api_host` defaults to "" and the async client's
        # Options accepts "" or None — both hit this without an explicit guard.
        raise ValueError(
            "Must specify api_host (pointing at a self-hosted proxy/edge) for remote eval"
        )
    if decryption_key:
        raise ValueError("Encryption is not available for remote eval")
    if sticky_bucket_service is not None:
        raise ValueError(
            "sticky_bucket_service is not compatible with remote_eval; "
            "the proxy handles sticky bucketing server-side"
        )
    if is_cloud_host(api_host):
        raise ValueError(
            "Cloud host does not support remote eval; use a self-hosted proxy/edge"
        )
