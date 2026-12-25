"""Team-draft interleaving, shared by GrowthBook.interleave and
GrowthBookClient.interleave.

An interleaving experiment compares two rankers by merging their lists into one
for every user, instead of splitting users between them. The clients fetch the
lists; everything else about a call is decided here."""

import logging
import numbers
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Dict, Generic, Iterable, List, Optional, Sequence, Set, Tuple

from .common_types import (
    EvaluationContext,
    GlobalContext,
    InterleavedItem,
    InterleaveExposure,
    T,
    UserContext,
    tracking_user_context,
)
from .core import _eval_feature_and_report, _js_number_to_string, _js_truthy, _to_native_number, gbhash

logger = logging.getLogger("growthbook.interleave")

# The event name exposures are logged under, as in the JS SDK
EVENT_INTERLEAVE_EXPOSURE = "Interleave Exposure"

# The server ships each interleaving with a feature that carries its targeting
INTERLEAVE_FEATURE_PREFIX = "$interleave:"

# Values of InterleaveResult.reason, the same as in the Go SDK
REASON_DISABLED = "disabled"
REASON_NO_EXPERIMENT = "noExperiment"
REASON_NOT_TARGETED = "notTargeted"
REASON_NO_HASH_ATTRIBUTE = "noHashAttribute"
REASON_RANKER_FAILED = "rankerFailed"
REASON_NO_ITEM_ID = "noItemId"


@dataclass
class InterleaveRanker:
    """One ranker of an interleaving experiment."""
    # The variation reported on exposures
    key: str
    # The config authored in GrowthBook, which get_list receives
    config: Dict[str, Any]


@dataclass
class InterleaveResult(Generic[T]):
    """The outcome of an interleave call."""
    # The list to show, in order. Don't re-sort or filter it.
    result: List[T]
    # Whether the list was interleaved from both rankers
    in_experiment: bool
    ranking_id: str
    # The ranker whose list was served when it was not interleaved. None when
    # interleaved, or when the fallback config was used.
    variation: Optional[str] = None
    # Why the list was not interleaved: "disabled", "noExperiment",
    # "notTargeted", "noHashAttribute", "rankerFailed" or "noItemId". None when
    # it was.
    reason: Optional[str] = None
    # Add these to engagement events, next to the item's id as "item_id". Empty
    # when not interleaved.
    tracking_props: Dict[str, str] = field(default_factory=dict)


# One placed item: which ranker's list (0 or 1), its index there, and whether
# the analysis credits it
DraftPick = Tuple[int, int, bool]


def team_draft(
    ids: Tuple[Sequence[str], Sequence[str]],
    first_picker: Callable[[int], int],
    max_items: Optional[int] = None,
) -> List[DraftPick]:
    """Merge two ranked lists of item ids. Each round both rankers pick their
    highest item that isn't placed yet, in the order `first_picker` gives for
    the round: 0 when the first ranker picks first, else 1."""
    picks: List[DraftPick] = []
    taken: Set[str] = set()
    cursors = [0, 0]

    def has_next(ranker: int) -> bool:
        items, c = ids[ranker], cursors[ranker]
        while c < len(items) and items[c] in taken:
            c += 1
        cursors[ranker] = c
        return c < len(items)

    def place(ranker: int, competitive: bool) -> None:
        index = cursors[ranker]
        taken.add(ids[ranker][index])
        picks.append((ranker, index, competitive))

    def capped(count: int) -> bool:
        return max_items is not None and len(picks) + count > max_items

    round_number = 0
    while True:
        available = (has_next(0), has_next(1))
        if not all(available):
            # One ranker is out of items; the other's remainder isn't competitive
            leftover = 0 if available[0] else 1
            while has_next(leftover) and not capped(1):
                place(leftover, False)
            return picks

        first = first_picker(round_number)
        round_number += 1
        # A shared top is placed once and credited to neither ranker, so the two
        # items placed below are always distinct
        if ids[0][cursors[0]] == ids[1][cursors[1]]:
            if capped(1):
                return picks
            place(first, False)
            continue
        if capped(2):
            # An earlier tie can leave a single slot. Filling it beats returning
            # a short list, and non-competitive keeps the fill out of analysis.
            if not capped(1):
                place(first, False)
            return picks
        place(first, True)
        place(1 - first, True)


def _js_string(value: Any) -> str:
    """JS `String(value)` for JSON values. Integers keep all their digits, so
    64-bit ids that differ stay different."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        # Not str(value), which is the member's name for a string enum
        return str.__str__(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    # Databases return numeric ids as Decimal. From 1e21 on, JS uses exponents.
    if isinstance(value, Decimal) and value.is_finite() and abs(value) < 10**21 and value == int(value):
        return str(int(value))
    value = _to_native_number(value)
    if isinstance(value, (int, float)):
        return _js_number_to_string(value)
    if isinstance(value, list):
        return ",".join(_js_string(v) for v in value)
    if isinstance(value, dict):
        return "[object Object]"
    return str(value)


def default_item_id(item: Any) -> str:
    """A string or number is its own id; anything else has an `id` key or
    attribute. Empty when there is none."""
    if isinstance(item, str) or (
        not isinstance(item, bool) and isinstance(_to_native_number(item), (int, float))
    ):
        return _js_string(item)
    item_id = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
    return _js_string(item_id)


def _definition(global_ctx: GlobalContext, key: str) -> Dict[str, Any]:
    definitions: Any = global_ctx.interleavings
    definition = definitions.get(key) if isinstance(definitions, dict) else None
    return definition if isinstance(definition, dict) else {}


def _rankers(definition: Dict[str, Any]) -> List[InterleaveRanker]:
    """The definition's rankers, none when they are malformed. Configs are
    copies, so callers can't change what the payload serves to others."""
    variations = definition.get("variations")
    if not isinstance(variations, list) or not all(isinstance(v, dict) for v in variations):
        return []
    return [
        InterleaveRanker(key=_js_string(v.get("key")), config=deepcopy(v.get("config") or {}))
        for v in variations
    ]


def active_rankers(global_ctx: Optional[GlobalContext], key: str) -> List[InterleaveRanker]:
    """The two rankers of an experiment that can be interleaved, else none. It
    can't without its feature: that would only ever serve the first ranker."""
    if global_ctx is None or INTERLEAVE_FEATURE_PREFIX + key not in global_ctx.features:
        return []
    rankers = _rankers(_definition(global_ctx, key))
    return rankers if len(rankers) == 2 else []


def all_active_rankers(global_ctx: Optional[GlobalContext]) -> Dict[str, List[InterleaveRanker]]:
    definitions: Any = global_ctx.interleavings if global_ctx is not None else None
    if not isinstance(definitions, dict):
        return {}
    rankers = {key: active_rankers(global_ctx, key) for key in definitions}
    return {key: r for key, r in rankers.items() if r}


class InterleaveCall(Generic[T]):
    """One interleave call, from targeting to the exposure.

    The client fetches the list for `serve_config` and passes it to `serve`
    when `drafting` is False. Otherwise it fetches both `rankers`' lists and
    passes them to `draft`, or the first one to `ranker_failed` when the second
    can't be fetched."""

    def __init__(
        self,
        key: str,
        context: EvaluationContext,
        fallback_config: Dict[str, Any],
        ranking_id: Optional[str],
        enabled: bool,
        get_item_id: Optional[Callable[[T], str]],
        max_items: Optional[int],
    ) -> None:
        self.key = key
        self.ranking_id = str(ranking_id) if ranking_id else str(uuid.uuid4())
        self._get_item_id = get_item_id
        self._max_items = max(max_items, 0) if max_items is not None else None
        self.serve_config = fallback_config
        self._variation: Optional[str] = None
        self._reason: Optional[str] = None

        # The definition and its feature come from one snapshot, so a payload
        # update during the call can't mix two payloads
        self._definition = _definition(context.global_ctx, key)
        self.rankers = _rankers(self._definition)

        options = context.global_ctx.options
        if not enabled or not options.enabled or options.qa_mode or context.user.skip_all_experiments:
            self._serve_ranker(0, REASON_DISABLED)
            return
        if len(self.rankers) != 2:
            self._reason = REASON_NO_EXPERIMENT
            return

        # Read before the lists are fetched, since the caller's attributes may
        # change while they are
        self.user: UserContext = tracking_user_context(context.user)
        self._hash_attribute = _js_string(self._definition.get("hashAttribute"))
        hash_value = self.user.attributes.get(self._hash_attribute)
        has_hash_value = _js_truthy(_to_native_number(hash_value))
        self._hash_value = _js_string(hash_value)

        flag = _eval_feature_and_report(INTERLEAVE_FEATURE_PREFIX + key, context).value
        interleaving = isinstance(flag, dict) and _js_truthy(flag.get("interleave"))
        if interleaving and has_hash_value:
            return
        # A missing hash attribute also makes the feature's rule miss, and is
        # the cause worth reporting
        reason = REASON_NOT_TARGETED if has_hash_value else REASON_NO_HASH_ATTRIBUTE
        if isinstance(flag, str):
            # A feature that isn't interleaving serves the ranker it names
            index = next((i for i, r in enumerate(self.rankers) if r.key == flag), None)
            self._serve_ranker(index, reason)
        else:
            self._serve_ranker(0, reason)

    def _serve_ranker(self, index: Optional[int], reason: str) -> None:
        self._reason = reason
        if index is not None and index < len(self.rankers):
            self.serve_config = self.rankers[index].config
            self._variation = self.rankers[index].key

    @property
    def drafting(self) -> bool:
        return self._reason is None

    def serve(self, items: Iterable[T]) -> InterleaveResult[T]:
        # max_items caps every list, not just the drafted one
        return InterleaveResult(
            result=list(items)[:self._max_items],
            in_experiment=False,
            ranking_id=self.ranking_id,
            variation=self._variation,
            reason=self._reason,
        )

    def ranker_failed(self, items: Iterable[T], error: BaseException) -> InterleaveResult[T]:
        """A broken second ranker doesn't take the first one's list down. The
        first is the default, so its own error belongs to the caller."""
        logger.error(
            'interleave: ranker "%s" of "%s" failed, serving "%s"',
            self.rankers[1].key, self.key, self.rankers[0].key, exc_info=error,
        )
        self._serve_ranker(0, REASON_RANKER_FAILED)
        return self.serve(items)

    def draft(
        self, first: List[T], second: List[T],
    ) -> Tuple[InterleaveResult[T], Optional[InterleaveExposure]]:
        """The result, and the exposure to report when it was interleaved."""
        lists = (first, second)
        first_ids = self._item_ids(first)
        try:
            second_ids = self._item_ids(second)
        except Exception as e:
            # An item get_item_id can't read is the second ranker's failure too
            return self.ranker_failed(first, e), None
        ids = (first_ids, second_ids)
        if not all(ids[0]) or not all(ids[1]):
            logger.error('interleave: every item in "%s" needs an id, pass get_item_id', self.key)
            self._serve_ranker(0, REASON_NO_ITEM_ID)
            return self.serve(first), None

        seed = _js_string(self._definition.get("seed"))

        def first_picker(round_number: int) -> int:
            # One hash per round, split at the midpoint: an even coin flip
            n = gbhash(seed, f"{self.ranking_id}:{round_number}", 2) or 0
            return 0 if n < 0.5 else 1

        picks = team_draft(ids, first_picker, self._max_items)
        experiment_id = _js_string(self._definition.get("trackingKey"))
        items: List[InterleavedItem] = [
            {
                "itemId": ids[ranker][index],
                "variation": self.rankers[ranker].key,
                "position": position,
                "competitive": competitive,
            }
            for position, (ranker, index, competitive) in enumerate(picks)
        ]
        exposure: InterleaveExposure = {
            "timestamp": int(time.time() * 1000),
            "experimentId": experiment_id,
            "rankingId": self.ranking_id,
            "hashAttribute": self._hash_attribute,
            "hashValue": self._hash_value,
            "items": items,
        }
        result = InterleaveResult(
            result=[lists[ranker][index] for ranker, index, _ in picks],
            in_experiment=True,
            ranking_id=self.ranking_id,
            tracking_props={"experiment_id": experiment_id, "ranking_id": self.ranking_id},
        )
        return result, exposure

    def _item_ids(self, items: List[T]) -> List[str]:
        if self._get_item_id is None:
            return [default_item_id(item) for item in items]
        get_item_id = self._get_item_id
        return [_js_string(get_item_id(item)) for item in items]


def exposure_event(exposure: InterleaveExposure) -> Dict[str, Any]:
    """The exposure as event properties, detached from the one the exposure
    callback gets, which may keep or change it."""
    return {**exposure, "items": [dict(item) for item in exposure["items"]]}


def warn_no_consumer(key: str) -> None:
    logger.warning(
        'interleave: exposures of "%s" are not being recorded. Set on_interleave_exposure, '
        "an event logger or the tracking plugin.", key,
    )
