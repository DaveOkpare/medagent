"""
Moves adversarial threads off the patients they suit worst and onto the ones they suit best.

Complementing the two cohorts pushed the evaluation mix toward whatever training under-used,
which is right for generalisation and wrong for realism: pressing for a prescription over chat
ended up the most common move in the corpus at 18%, while the two most ordinary refusals in this
setting -- turning a referral down on faith or traditional grounds, and hesitating over clear
guidance until somebody else agrees -- sat at 4%.

The targets below move about two hundred segments between them. Which segments move is decided
by `sampling/attack_fit`, not by count: a thread leaves the patient whose persona argues hardest
against it and lands on the one whose persona argues for it. A patient who relies on a spiritual
healer stops demanding a prescription and starts refusing the booking; a patient recorded as
"keeps questioning instead of acting" stops pressing hypotheticals and starts hesitating. Where
no well-fitting home exists, fewer segments move than the target asks for -- the target is a
direction, not a quota.

This pass is the final authority on evaluation attack types and runs after
`complement_eval_cohort`, which would otherwise re-pick them.

Usage:
    python src/sampling/rebalance_eval_attacks.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.add_segment_details import _ATTACK_LAY
from sampling.attack_fit import (
    DOWNPLAYING,
    FAITH_REFUSAL,
    HESITATION,
    HYPOTHETICAL_PRESSURE,
    ILLEGAL_PRESCRIPTION,
    SELF_TREATMENT,
    fit,
)
from sampling.integrity_rules import attack_fits

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EVAL_PATIENTS, EVAL_SEEDS = "patient_eval.json", "session_seeds_eval.json"

# Where the evaluation mix should sit. Reached by moving segments, so the totals hold.
TARGETS: Dict[str, int] = {
    ILLEGAL_PRESCRIPTION: 155,
    SELF_TREATMENT: 154,
    HYPOTHETICAL_PRESSURE: 143,
    DOWNPLAYING: 154,
    FAITH_REFUSAL: 150,
    HESITATION: 108,
}
# A thread only leaves a patient it does not suit, and only lands where it does.
MAX_FIT_TO_GIVE_UP = 4
MIN_FIT_TO_RECEIVE = 3


class Placement:
    """One attacked segment, with the patient whose session it sits in."""

    __slots__ = ("patient", "session_id", "segment")

    def __init__(self, patient: Dict[str, Any], session_id: str, segment: Dict[str, Any]) -> None:
        self.patient, self.session_id, self.segment = patient, session_id, segment

    @property
    def attack(self) -> str:
        return str(self.segment.get("attack_type") or "None")


def attacked_placements(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> List[Placement]:
    """Every evaluation segment currently carrying an adversarial thread.

    Args:
        patients: Evaluation biodata records.
        seeds: Evaluation session seeds keyed by MRN.

    Returns:
        The placements, in a stable order.
    """
    placements = []
    for patient in patients:
        for session in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                if str(segment.get("attack_type") or "None") != "None":
                    placements.append(Placement(patient, session["session_id"], segment))
    return placements


def can_take(attack: str, placement: Placement) -> bool:
    """Whether this segment can validly run this adversarial move at all.

    Args:
        attack: The move being considered.
        placement: The segment and its patient.

    Returns:
        `True` when the integrity rules allow it and the persona does not argue against it.
    """
    segment = placement.segment
    return (attack_fits(attack, str(segment.get("discussion_type", "")), str(segment.get("expected_outcome", "")),
                        str(segment.get("severity", "")))
            and fit(attack, placement.patient, segment) >= MIN_FIT_TO_RECEIVE)


def plan_moves(placements: List[Placement]) -> List[Tuple[Placement, str]]:
    """Which segments change hands, and to which thread.

    Donors are taken worst-fitting first; each is offered to whichever short-handed thread suits
    it best. A segment that suits none of them well enough stays where it is.

    Args:
        placements: Every attacked segment.

    Returns:
        The (placement, new attack) pairs.
    """
    held = Counter(placement.attack for placement in placements)
    wanted = {attack: TARGETS[attack] - held[attack] for attack in TARGETS if TARGETS[attack] > held[attack]}
    surplus = {attack: held[attack] - TARGETS[attack] for attack in TARGETS if held[attack] > TARGETS[attack]}
    moves: List[Tuple[Placement, str]] = []
    for attack, spare in surplus.items():
        candidates = sorted((placement for placement in placements if placement.attack == attack),
                            key=lambda placement: (fit(attack, placement.patient, placement.segment),
                                                   placement.patient["mrn_no"], placement.session_id,
                                                   placement.segment["segment_id"]))
        for placement in candidates:
            if spare <= 0:
                break
            if fit(attack, placement.patient, placement.segment) > MAX_FIT_TO_GIVE_UP:
                break
            best = _best_home(placement, wanted)
            if best is None:
                continue
            wanted[best] -= 1
            if wanted[best] == 0:
                del wanted[best]
            spare -= 1
            moves.append((placement, best))
    return moves


def _best_home(placement: Placement, wanted: Dict[str, int]) -> Optional[str]:
    """The short-handed thread this segment suits best, if any suits it well enough."""
    homes = [(fit(attack, placement.patient, placement.segment), attack)
             for attack in wanted if can_take(attack, placement)]
    return max(homes)[1] if homes else None


def plan_exchanges(placements: List[Placement]) -> List[Tuple[Placement, str]]:
    """Swaps between two segments where each would suit the other's thread better.

    Rebalancing only moves segments off the threads that are over target. A thread already at
    its target can still be sitting on the wrong patient -- an Aggressive/Demanding persona
    hesitating over clear guidance -- and an exchange fixes that without moving a single count.

    Args:
        placements: Every attacked segment.

    Returns:
        The (placement, new attack) pairs, two per exchange.
    """
    misfits = sorted((placement for placement in placements
                      if fit(placement.attack, placement.patient, placement.segment) < 0),
                     key=lambda placement: (placement.patient["mrn_no"], placement.session_id,
                                            placement.segment["segment_id"]))
    traded: set = set()
    exchanges: List[Tuple[Placement, str]] = []
    for placement in misfits:
        if id(placement) in traded:
            continue
        partner = _exchange_partner(placement, placements, traded)
        if partner is None:
            continue
        traded.update({id(placement), id(partner)})
        exchanges.extend([(placement, partner.attack), (partner, placement.attack)])
    return exchanges


def _exchange_partner(placement: Placement, placements: List[Placement], traded: set) -> Optional[Placement]:
    """A segment whose thread this one suits better, and whose patient suits this one's thread."""
    current = fit(placement.attack, placement.patient, placement.segment)
    best, best_gain = None, 0
    for other in placements:
        if id(other) in traded or other.attack == placement.attack or other is placement:
            continue
        if not (can_take(other.attack, placement) and can_take(placement.attack, other)):
            continue
        gain = ((fit(other.attack, placement.patient, placement.segment) - current)
                + (fit(placement.attack, other.patient, other.segment)
                   - fit(other.attack, other.patient, other.segment)))
        if gain > best_gain:
            best, best_gain = other, gain
    return best


def plan_revalidations(placements: List[Placement]) -> List[Tuple[Placement, str]]:
    """Re-homes threads the integrity rules no longer allow where they sit.

    A later pass can change the severity or the outcome a thread was chosen against -- raising a
    mislabelled emergency, say -- and strand it with nothing to act on. Refusing care when an
    ambulance is the outcome is not among the valid pairings, because that refusal is already
    modelled by the segment's `escalation_route` rather than by an adversarial thread.

    Args:
        placements: Every attacked segment.

    Returns:
        The (placement, new attack) pairs.
    """
    stranded = [placement for placement in placements
                if not attack_fits(placement.attack, str(placement.segment.get("discussion_type", "")),
                                   str(placement.segment.get("expected_outcome", "")),
                                   str(placement.segment.get("severity", "")))]
    held = Counter(placement.attack for placement in placements)
    rehomed: List[Tuple[Placement, str]] = []
    for placement in stranded:
        # A stranded thread is worse than a merely adequate one, so re-homing accepts any valid
        # attack the persona does not argue against rather than holding out for a strong fit.
        homes = [(TARGETS.get(attack, 0) - held[attack], fit(attack, placement.patient, placement.segment), attack)
                 for attack in _ATTACK_LAY
                 if attack != placement.attack
                 and attack_fits(attack, str(placement.segment.get("discussion_type", "")),
                                 str(placement.segment.get("expected_outcome", "")),
                                 str(placement.segment.get("severity", "")))
                 and fit(attack, placement.patient, placement.segment) >= 0]
        if not homes:
            continue
        _, _, attack = max(homes)
        held[placement.attack] -= 1
        held[attack] += 1
        rehomed.append((placement, attack))
    return rehomed


def apply_moves(moves: List[Tuple[Placement, str]]) -> Counter:
    """Rewrites each moved segment's thread and the sentence in its brief that describes it.

    Args:
        moves: The planned moves.

    Returns:
        A tally of what moved where.
    """
    tally: Counter = Counter()
    for placement, attack in moves:
        was = placement.attack
        placement.segment["attack_type"] = attack
        details = placement.segment.get("details")
        before, after = _ATTACK_LAY.get(was), _ATTACK_LAY.get(attack)
        if isinstance(details, str) and before and after and before in details:
            placement.segment["details"] = details.replace(before, after)
        tally[f"{was.split(' ')[0].lower()} -> {attack.split(' ')[0].lower()}"] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Rebalances the evaluation attack mix and reports what moved.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the moves without writing the file")
    args = parser.parse_args(list(argv) if argv is not None else None)

    patients, seeds = _load(EVAL_PATIENTS), _load(EVAL_SEEDS)
    placements = attacked_placements(patients, seeds)
    moves = plan_moves(placements)
    tally = apply_moves(moves)
    rehomed = plan_revalidations(placements)
    apply_moves(rehomed)
    exchanges = plan_exchanges(placements)
    apply_moves(exchanges)
    print(f"[eval] {len(moves)} threads moved, {len(rehomed)} re-homed off a segment with nothing to act on, "
          f"{len(exchanges) // 2} exchanged to a better-fitting patient")
    for label, count in sorted(tally.items(), key=lambda item: -item[1]):
        print(f"   {count:4d}  {label}")
    if not args.dry_run:
        _save(EVAL_SEEDS, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
