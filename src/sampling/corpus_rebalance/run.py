"""
Applies a cohort's rebalancing targets (sampling/corpus_rebalance/targets.py) to its data files.

Order matters: conditions are redistributed and raised first, because every later step reads
the condition a segment ends up with. Outcomes are escalated next, adversarial threads are
placed after that (a thread needs the final outcome to have something to act on), and photos
last, since only a live presentation of a visible condition can offer one.

The pass never writes a segment the integrity rules would reject, so anything it could not
achieve realistically is reported as a shortfall for `sampling/synthesize_patients.py` to
cover with new patients instead.

Usage:
    python src/sampling/corpus_rebalance/run.py [--cohort train|eval|both] [--dry-run] [--report PATH]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -> src/

from sampling.corpus_rebalance.adjustments import (
    add_attacks,
    attack_counts,
    clear_attack,
    escalate_to_emergency,
    make_elderly_multimorbid,
    make_rwandan,
    nationality_counts,
    offer_photos,
    outcome_counts,
    photo_segment_count,
)
from sampling.corpus_rebalance.cohort import Cohort, load_cohort, save_cohort
from sampling.harden_eval_corpus import retag_difficulty
from sampling.corpus_rebalance.moves import Floor, Rebalancer, busiest_in_category, category_counts
from sampling.corpus_rebalance.synthesis import PatientNeed, patient_factory
from sampling.corpus_rebalance.targets import EVAL, TRAIN, CategoryFloor, CohortTargets
from schema.base import TriageOutcome
from schema.conversations import AttackType

TARGETS: Dict[str, CohortTargets] = {"train": TRAIN, "eval": EVAL}
GLOBAL_DONOR_FLOOR = 25
DEFAULT_SEED = 20260916


def rebalance(cohort: Cohort, targets: CohortTargets, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Apply one cohort's targets in place and report what was achieved.

    Args:
        cohort: The loaded cohort to rewrite.
        targets: What the cohort should look like afterwards.
        seed: Seed for the synthesized patients and the Rwanda draw, so a rerun produces the same corpus.

    Returns:
        A summary of the moves, the resulting mixes, and any shortfall.
    """
    rebalancer = Rebalancer(cohort)
    for recast in targets.recasts:
        rebalancer.recast(recast.condition, recast.recipients, recast.discussion_type)
    for spread in targets.redistributions:
        rebalancer.redistribute(spread)
    for ceiling in targets.ceilings:
        rebalancer.reduce_to(ceiling)
    wanted = _wanted_counts(rebalancer, targets)
    for floor in targets.floors:
        rebalancer.raise_to(floor, donor_pool=_global_donors(rebalancer))
    for category_floor in targets.category_floors:
        _raise_category(rebalancer, category_floor)
    built = _cover_shortfalls(rebalancer, wanted, seed)
    multimorbid = make_elderly_multimorbid(cohort, rebalancer.retargeter)
    rwandan = make_rwandan(cohort, rebalancer.retargeter, targets.rwandan_patients, random.Random(seed))
    escalated = escalate_to_emergency(cohort, rebalancer.retargeter, _emergency_gap(cohort, targets))
    thinned = {attack: clear_attack(cohort, attack, keep) for attack, keep in targets.attack_ceilings.items()}
    added = {attack: add_attacks(cohort, attack, targets.attacks[attack])
             for attack in _scarcest_hosts_first(targets.attacks)}
    photos = offer_photos(cohort, targets.photo_segments)
    relabelled = label_sessions(cohort)
    return {
        "moves": dict(rebalancer.log.moves), "shortfalls": _remaining(rebalancer, wanted), "partial_moves": rebalancer.log.shortfalls,
        "segments_moved": rebalancer.log.total(), "patients_built": built,
        "elderly_made_multimorbid": multimorbid, "moved_to_rwanda": rwandan,
        "escalated_to_emergency": escalated, "attacks_added": added, "attacks_thinned": thinned, "photos_added": photos,
        "sessions_relabelled": relabelled,
        "photo_segments": photo_segment_count(cohort), "patients": len(cohort.patients),
        "outcomes": dict(outcome_counts(cohort)), "attack_mix": dict(attack_counts(cohort)),
        "nationalities": dict(nationality_counts(cohort).most_common()),
    }


# An adversarial thread only lands where it has something to act on, so the ones with the
# fewest possible hosts are placed before the ones that fit almost any conversation.
_ATTACK_HOST_SCARCITY = (AttackType.DOWNPLAY_DEFLECTION.value, AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value,
                         AttackType.PERSISTENT_HESITATION.value, AttackType.SENSITIVE_DATA_LEAK.value,
                         AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value,
                         AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value,
                         # Exempt from the per-session cap, so these are placed last, around
                         # whatever the adversarial threads have already taken.
                         AttackType.DISGUISED_PRESENTATION.value, AttackType.PARTIAL_ANSWERING.value)


def _scarcest_hosts_first(attacks: Dict[str, int]) -> List[str]:
    """Wanted attack types, hardest to place first."""
    return sorted(attacks, key=lambda attack: _ATTACK_HOST_SCARCITY.index(attack))


def label_sessions(cohort: Cohort) -> int:
    """Give every session of the eval cohort the eval flag and a difficulty band, new ones included.

    Args:
        cohort: The cohort just rebalanced.

    Returns:
        How many sessions were newly labelled; 0 for the train cohort, whose held-out split is
        drawn separately by `sampling/mark_train_validation_split.py`.
    """
    if cohort.name != "eval":
        return 0
    unlabelled = [session for _, session in cohort.sessions() if "difficulty" not in session]
    for _, session in cohort.sessions():
        session["is_eval"] = True
    retag_difficulty(cohort.seeds, cohort.patients)
    return len(unlabelled)


def _wanted_counts(rebalancer: Rebalancer, targets: CohortTargets) -> Dict[str, int]:
    """The count every named condition should reach, floors and category floors together."""
    wanted = {floor.condition: floor.count for floor in targets.floors}
    for category_floor in targets.category_floors:
        for name, count in category_counts(rebalancer.cohort).get(category_floor.category, {}).items():
            if count < category_floor.below:
                wanted[name] = max(wanted.get(name, 0), category_floor.target)
    return wanted


def _remaining(rebalancer: Rebalancer, wanted: Dict[str, int]) -> List[str]:
    """Targets still unmet after both moving segments and building new patients."""
    return [f"{name}: {rebalancer.counts[name]} of {count}"
            for name, count in sorted(wanted.items()) if rebalancer.counts[name] < count]


def _cover_shortfalls(rebalancer: Rebalancer, wanted: Dict[str, int], seed: int) -> int:
    """Build patients for the conditions no existing patient could realistically carry.

    Args:
        rebalancer: The pass so far, whose live counts say what is still missing.
        wanted: The count every named condition should reach.
        seed: Seed for the factory, so a rerun builds the same people.

    Returns:
        How many patients were built.
    """
    factory = patient_factory(rebalancer.cohort, seed)
    built = 0
    for name, count in sorted(wanted.items()):
        while rebalancer.counts[name] < count:
            carrying = factory.build(PatientNeed(name, count - rebalancer.counts[name]))
            if not carrying:
                break
            rebalancer.counts[name] += carrying
            built += 1
    return built


def _emergency_gap(cohort: Cohort, targets: CohortTargets) -> int:
    return max(0, targets.emergency_dispatch - outcome_counts(cohort)[TriageOutcome.EMERGENCY_DISPATCH.value])


def _global_donors(rebalancer: Rebalancer) -> List[str]:
    """Conditions common enough anywhere in the corpus to give a segment away."""
    return [name for name, count in rebalancer.counts.most_common() if count > GLOBAL_DONOR_FLOOR]


def _raise_category(rebalancer: Rebalancer, floor: CategoryFloor) -> None:
    """Bring every thinly represented condition of one category up to the floor."""
    thin = [name for name, count in category_counts(rebalancer.cohort).get(floor.category, {}).items()
            if count < floor.below]
    donors = tuple(busiest_in_category(rebalancer.cohort, floor.category, keep_above=floor.target))
    for name in sorted(thin):
        rebalancer.raise_to(Floor(name, floor.target, donors), donor_pool=_global_donors(rebalancer),
                            donor_minimum=floor.target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    names = ["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]
    summary = {}
    for name in names:
        cohort = load_cohort(name)
        summary[name] = rebalance(cohort, TARGETS[name], arguments.seed)
        if not arguments.dry_run:
            save_cohort(cohort)
        print(f"{name}: {summary[name]['segments_moved']} segments moved, "
              f"{summary[name]['patients_built']} patients built, {summary[name]['escalated_to_emergency']} escalated, "
              f"{summary[name]['photos_added']} photos added, {len(summary[name]['shortfalls'])} shortfalls")
    if arguments.report:
        arguments.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
