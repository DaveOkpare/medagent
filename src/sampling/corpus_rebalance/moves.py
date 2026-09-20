"""
The rebalancing vocabulary: thin out a condition that dominates its category, and raise the
ones that barely appear, by moving real segments between them.

A move is attempted first as a plain condition swap and then, for a segment anchored to a
recorded visit, as a swap that carries the visit with it. Either way the move is only kept
when every integrity rule still passes, so a target that cannot be met realistically is
reported as a shortfall rather than forced.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sampling.corpus_rebalance.cohort import Cohort, SegmentRef
from sampling.corpus_rebalance.grounded import GroundedRetargeter
from sampling.corpus_rebalance.retarget import Retargeter, condition_counts, refs_for_condition


@dataclass(frozen=True)
class Redistribution:
    """Move a share of one over-represented condition's segments out across several others."""

    source: str
    share: float
    recipients: Tuple[str, ...]


@dataclass(frozen=True)
class Ceiling:
    """Thin an over-represented condition down to a target count, spreading the rest elsewhere.

    `in_order` keeps the recipients in the order given -- commonest real-world condition first --
    instead of levelling them out, for cases where the spread should follow prevalence.
    """

    condition: str
    keep: int
    recipients: Tuple[str, ...]
    in_order: bool = False


@dataclass(frozen=True)
class Floor:
    """Raise a condition to a minimum number of segments, taking them from named donors."""

    condition: str
    count: int
    donors: Tuple[str, ...] = ()


@dataclass
class MoveLog:
    """What a rebalancing run achieved, and where it fell short."""

    moves: Counter = field(default_factory=Counter)
    shortfalls: List[str] = field(default_factory=list)

    def record(self, source: str, target: str) -> None:
        """Note one segment moved from a condition to another."""
        self.moves[f"{source} -> {target}"] += 1

    def total(self) -> int:
        """How many segments moved in all."""
        return sum(self.moves.values())


class Rebalancer:
    """Applies redistributions and floors to a cohort, keeping a live count of every condition."""

    def __init__(self, cohort: Cohort):
        self.cohort = cohort
        self.retargeter = Retargeter(cohort)
        self.grounded = GroundedRetargeter(self.retargeter)
        self.counts = Counter(condition_counts(cohort))
        self.log = MoveLog()

    def move(self, ref: SegmentRef, condition: str, discussion_type: Optional[str] = None) -> int:
        """Move one segment onto a condition, carrying its recorded visit and co-anchored siblings.

        Args:
            ref: The segment to move.
            condition: The condition to move it onto.
            discussion_type: A different kind of conversation to recast the segment as, keeping its own by default.

        Returns:
            How many segments the move rewrote; 0 when it was rejected.
        """
        if self.cohort.segment(ref)["specific_condition_name"] == condition:
            return 0
        replaced = (self.retargeter.retarget(ref, condition, discussion_type)
                    or (self.grounded.retarget(ref, condition) if discussion_type is None else []))
        for source in replaced:
            self.counts[source] -= 1
            self.counts[condition] += 1
            self.log.record(source, condition)
        return len(replaced)

    def recast(self, condition: str, recipients: Sequence[str], discussion_type: str) -> int:
        """Turn every segment about one topic into a different kind of conversation about a related one.

        Args:
            condition: The topic to clear out of the corpus.
            recipients: Topics the conversations can become, emptiest first.
            discussion_type: The `DiscussionType` value the recast segments take.

        Returns:
            How many segments were recast.
        """
        start = self.counts[condition]
        for ref in refs_for_condition(self.cohort, condition):
            for target in self._emptiest_first(recipients):
                if self.move(ref, target, discussion_type):
                    break
        recast = start - self.counts[condition]
        if self.counts[condition]:
            self.log.shortfalls.append(f"{condition}: {self.counts[condition]} left of {start}")
        return recast

    def reduce_to(self, ceiling: Ceiling) -> int:
        """Thin a condition down to its ceiling, spreading the surplus over the emptiest recipients.

        Args:
            ceiling: The condition and the count it should come down to.

        Returns:
            How many segments moved out.
        """
        start = self.counts[ceiling.condition]
        for ref in refs_for_condition(self.cohort, ceiling.condition):
            if self.counts[ceiling.condition] <= ceiling.keep:
                break
            if self._still_carries(ref, ceiling.condition):
                self._move_to_any(ref, self._spread_order(ceiling, start - self.counts[ceiling.condition]))
        if self.counts[ceiling.condition] > ceiling.keep:
            self.log.shortfalls.append(f"{ceiling.condition}: {self.counts[ceiling.condition]} left, wanted {ceiling.keep}")
        return start - self.counts[ceiling.condition]

    def redistribute(self, spread: Redistribution) -> int:
        """Spread a share of one condition's segments over its recipients, as evenly as each will take.

        Args:
            spread: The redistribution to apply.

        Returns:
            How many segments moved.
        """
        start = self.counts[spread.source]
        wanted = round(start * spread.share)
        for ref in refs_for_condition(self.cohort, spread.source):
            if start - self.counts[spread.source] >= wanted:
                break
            if self._still_carries(ref, spread.source):
                self._move_to_any(ref, self._emptiest_first(spread.recipients))
        moved = start - self.counts[spread.source]
        if moved < wanted:
            self.log.shortfalls.append(f"{spread.source}: moved {moved} of {wanted}")
        return moved

    def raise_to(self, floor: Floor, donor_pool: Sequence[str] = (), donor_minimum: int = 0) -> int:
        """Bring a condition up to its floor, drawing from its named donors then the wider pool.

        Args:
            floor: The condition and the count it must reach.
            donor_pool: Fallback donor conditions when the named ones run out.
            donor_minimum: How many segments a donor must keep; defaults to the shared donor floor.

        Returns:
            How many segments moved in.
        """
        keep = max(donor_minimum, DONOR_FLOOR)
        start = self.counts[floor.condition]
        for ref in self._donor_refs(floor, donor_pool, keep):
            if self.counts[floor.condition] >= floor.count:
                break
            if self._donor_is_spare(ref, keep):
                self.move(ref, floor.condition)
        moved = self.counts[floor.condition] - start
        if self.counts[floor.condition] < floor.count:
            self.log.shortfalls.append(f"{floor.condition}: {self.counts[floor.condition]} of {floor.count}")
        return moved

    def _donor_refs(self, floor: Floor, donor_pool: Sequence[str], keep: int) -> List[SegmentRef]:
        """Segments that could give way to the floor's condition, commonest donors first."""
        donors = [name for name in list(floor.donors) + list(donor_pool) if name != floor.condition]
        ordered = sorted(dict.fromkeys(donors), key=lambda name: -self.counts[name])
        return [ref for name in ordered if self.counts[name] > keep
                for ref in refs_for_condition(self.cohort, name)]

    def _move_to_any(self, ref: SegmentRef, targets: Iterable[str]) -> int:
        return next((moved for target in targets if (moved := self.move(ref, target))), 0)

    def _still_carries(self, ref: SegmentRef, condition: str) -> bool:
        """An earlier move may already have taken this segment; only move it once."""
        return self.cohort.segment(ref)["specific_condition_name"] == condition

    def _donor_is_spare(self, ref: SegmentRef, keep: int) -> bool:
        """A donor segment may only give way while its own condition stays above what it must keep."""
        return self.counts[self.cohort.segment(ref)["specific_condition_name"]] > keep

    def _spread_order(self, ceiling: Ceiling, moved: int) -> List[str]:
        """Which recipient to offer this segment first.

        By default the emptiest, which levels the recipients out. `in_order` instead follows
        the order given -- commonest real-world condition first -- handing out turns in
        proportion to that ranking, so the spread reflects prevalence rather than arithmetic.
        """
        if not ceiling.in_order:
            return self._emptiest_first(ceiling.recipients)
        cycle = _prevalence_cycle(ceiling.recipients)
        first = cycle[moved % len(cycle)]
        return [first, *(name for name in ceiling.recipients if name != first)]

    def _emptiest_first(self, conditions: Sequence[str]) -> List[str]:
        """Recipients in order of how few segments they have, so a redistribution spreads evenly."""
        return sorted(conditions, key=lambda name: (self.counts[name], name))


# Thinning a donor below this leaves a hole where the corpus used to have coverage, so a
# rebalancing move is refused rather than robbing one condition to fill another.
DONOR_FLOOR = 5


def _prevalence_cycle(recipients: Sequence[str]) -> List[str]:
    """Turns for each recipient, the commonest getting the most, in the order given.

    Turns are dealt in rounds -- every recipient, then every one but the last, and so on -- so
    each gets a share before any gets a second, while the commonest still ends up with the most.

    Args:
        recipients: Conditions ordered commonest first.

    Returns:
        A repeating sequence in which the first recipient appears most often and the last once.
    """
    return [name for depth in range(len(recipients)) for name in recipients[:len(recipients) - depth]]


def category_counts(cohort: Cohort) -> Dict[str, Counter]:
    """Condition counts grouped by the clinical category the segments are filed under.

    Args:
        cohort: The cohort to count.

    Returns:
        Category to condition counts.
    """
    grouped: Dict[str, Counter] = {}
    for _, session in cohort.sessions():
        for segment in session["segments"]:
            grouped.setdefault(segment["category"], Counter())[segment["specific_condition_name"]] += 1
    return grouped


def busiest_in_category(cohort: Cohort, category: str, keep_above: int) -> List[str]:
    """Conditions in one category with room to give segments away, commonest first.

    Args:
        cohort: The cohort to search.
        category: The clinical category.
        keep_above: Only offer conditions that would still have more than this many segments.

    Returns:
        Condition names, commonest first.
    """
    counts = category_counts(cohort).get(category, Counter())
    return [name for name, count in counts.most_common() if count > keep_above]


def shortfall_report(rebalancer: Rebalancer) -> Optional[str]:
    """A one-line summary of every target the run could not meet realistically."""
    return "; ".join(rebalancer.log.shortfalls) or None
