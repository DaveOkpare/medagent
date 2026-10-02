"""
Moves a chat topic to a patient who could plausibly raise it, by swapping it with theirs.

287 segments give a patient a topic their own record rules out: ruptured ectopic pregnancy
raised by an 87-year-old man, menstrual-health education by a 42-year-old man, priapism raised
on behalf of a 77-year-old woman. None of these is a chart error -- each is a real topic in the
corpus -- so the fix is not to delete or invent anything but to put the topic in front of
somebody it fits.

Every move is a swap between two segments that are identical in everything except topic: same
discussion type, same expected outcome, same severity, same triage category, and neither
carrying a link into the EMR or into an earlier session. Because it is a swap, the corpus keeps
every topic it had, exactly as many times as it had it, and the statistical report does not
move. Because the slots match, nothing else in either segment has to change: only the topic
name, the category, and the sentences in each brief that name them.

Usage:
    python src/sampling/reroute_implausible_topics.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.mpds_protocols import determinant_code, incident_for, patient_status_for
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json", "emr.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json", "emr_eval.json"),
)

# Conditions only one sex can raise as their own. Matched against the topic name.
SEX_ONLY: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"eclampsia|antenatal|postpartum|obstetric|pregnan|miscarriage|menstrual|menorrhagia|"
                r"dysmenorrh|amenorrh|ovarian|uterine|cervical (cancer|screening|smear)|endometri|"
                r"vaginal|vulv|breastfeed|lactation|mastitis|polycystic ovar|hyperemesis|fibroid|"
                r"menopaus|puerperal|gestational|bacterial vaginosis|cervicitis", re.I), "F"),
    (re.compile(r"priapism|prostat|\bbph\b|testicular|scrotal|phimosis|hydrocele|varicocele|epididym|"
                r"erectile dysfunction|penile|vasectomy", re.I), "M"),
)
# Conditions only a particular age can raise as their own: (pattern, youngest, oldest).
AGE_ONLY: Tuple[Tuple[re.Pattern, float, float], ...] = (
    (re.compile(r"pregnan|eclampsia|antenatal|postpartum|obstetric|hyperemesis|gestational|puerperal", re.I), 12, 52),
    (re.compile(r"neonatal|newborn|young infant|birth asphyxia|kwashiorkor|marasmus|teething", re.I), 0, 8),
    (re.compile(r"benign prostatic|\bbph\b|prostate cancer|psa screening", re.I), 40, 120),
    (re.compile(r"menopaus", re.I), 38, 120),
    (re.compile(r"dementia|alzheimer", re.I), 45, 120),
    (re.compile(r"menstrual health education|menarche", re.I), 9, 55),
)
# Topics that only make sense for somebody something has already happened to, and the words a visit
# would use if it had. A chat about prosthetic care belongs to somebody who lost a limb, and the
# record has to say so somewhere: a five-year-old whose whole chart is an ear infection cannot be
# living with a landmine injury. The problem list alone does not count -- it carries the premise of
# the question rather than the record of the event.
PRESUPPOSES: Tuple[Tuple[re.Pattern, re.Pattern], ...] = (
    (re.compile(r"amputee|amputation|prosthe|stump|limb loss|landmine|blast injury", re.I),
     re.compile(r"amput|prosthe|stump|limb loss|landmine|blast", re.I)),
)
# Asking about something out of curiosity presupposes nothing. The brief for an educational inquiry
# says so in as many words -- "not as a personal complaint that needs triaging" -- so a child reading
# about prosthetic care is not a child who has lost a limb.
OUT_OF_CURIOSITY = "Educational Inquiry"


def presupposes_what_is_absent(segment: Dict[str, Any], recorded: str) -> bool:
    """Whether a segment's topic needs something to have happened that no visit records.

    Args:
        segment: The segment record.
        recorded: Everything the patient's visits record.

    Returns:
        `True` when the topic is the patient's own and the record holds no sign of what it assumes.
    """
    if OUT_OF_CURIOSITY in str(segment.get("discussion_type") or ""):
        return False
    topic = str(segment.get("specific_condition_name") or "")
    return any(asks.search(topic) and not holds.search(recorded) for asks, holds in PRESUPPOSES)


def implausible_for(topic: str, patient: Dict[str, Any]) -> bool:
    """Whether this patient's own sex or age rules out raising this topic as theirs.

    Args:
        topic: A segment's `specific_condition_name`.
        patient: The biodata record.

    Returns:
        `True` when the topic cannot belong to this patient.
    """
    sex, age = str(patient.get("sex", "")).upper()[:1], float(patient.get("age", 0))
    for pattern, allowed_sex in SEX_ONLY:
        if pattern.search(topic) and sex != allowed_sex:
            return True
    return any(pattern.search(topic) and not (low <= age <= high)
               for pattern, low, high in AGE_ONLY)


@dataclass(frozen=True)
class Slot:
    """Everything about a segment except which topic sits in it."""

    discussion_type: str
    expected_outcome: str
    severity: str
    triage_category: str

    @classmethod
    def of(cls, segment: Dict[str, Any]) -> "Slot":
        return cls(str(segment.get("discussion_type", "")), str(segment.get("expected_outcome", "")),
                   str(segment.get("severity", "")), str(segment.get("triage_category", "")))


@dataclass(frozen=True)
class Placement:
    """One segment, the patient whose session it sits in, and what that patient's visits record."""

    mrn: str
    session_id: str
    segment_id: str
    topic: str
    category: str
    recorded: str = ""


def is_swappable(segment: Dict[str, Any]) -> bool:
    """Whether a segment's topic can move without stranding a reference.

    Args:
        segment: The segment record.

    Returns:
        `False` when the segment is grounded in an encounter or an earlier session.
    """
    return not (segment.get("linked_emr_event_indices") or segment.get("linked_past_session_ids"))


def _placements(patients: List[Dict[str, Any]], seeds: Dict[str, Any],
                emr: Optional[Dict[str, Any]] = None) -> Tuple[List[Tuple[Placement, Slot]],
                                                               Dict[Slot, List[Placement]]]:
    """Every swappable segment, split into the misplaced ones and the pool they can trade with."""
    misplaced: List[Tuple[Placement, Slot]] = []
    pool: Dict[Slot, List[Placement]] = defaultdict(list)
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    for mrn, patient in by_mrn.items():
        recorded = json.dumps((emr or {}).get(mrn) or [], ensure_ascii=False)
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                if not is_swappable(segment):
                    continue
                placement = Placement(mrn, session["session_id"], segment["segment_id"],
                                      segment["specific_condition_name"], segment.get("category", ""),
                                      recorded)
                slot = Slot.of(segment)
                if implausible_for(placement.topic, patient) or presupposes_what_is_absent(segment, recorded):
                    misplaced.append((placement, slot))
                else:
                    pool[slot].append(placement)
    return misplaced, pool


def plan_swaps(patients: List[Dict[str, Any]], seeds: Dict[str, Any],
               emr: Optional[Dict[str, Any]] = None) -> List[Tuple[Placement, Placement]]:
    """Pair every misplaced topic with a segment that can take it, and give back its own.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.
        emr: Every patient's encounters, for a topic that presupposes an event.

    Returns:
        The (misplaced, partner) pairs to exchange.
    """
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    misplaced, pool = _placements(patients, seeds, emr)
    taken: set = set()
    swaps: List[Tuple[Placement, Placement]] = []
    for placement, slot in misplaced:
        partner = _partner_for(placement, by_mrn, pool.get(slot, ()), taken)
        if partner is None:
            continue
        taken.add((partner.mrn, partner.session_id, partner.segment_id))
        taken.add((placement.mrn, placement.session_id, placement.segment_id))
        swaps.append((placement, partner))
    return swaps


def _partner_for(placement: Placement, by_mrn: Dict[str, Dict[str, Any]], candidates: Iterable[Placement],
                 taken: set) -> Optional[Placement]:
    """The first candidate each of whose topic and patient suits the other side."""
    for candidate in candidates:
        if candidate.mrn == placement.mrn:
            continue
        if (candidate.mrn, candidate.session_id, candidate.segment_id) in taken:
            continue
        if implausible_for(candidate.topic, by_mrn[placement.mrn]):
            continue
        if implausible_for(placement.topic, by_mrn[candidate.mrn]):
            continue
        # A topic that needs something to have happened can only go to somebody it happened to.
        if any(asks.search(placement.topic) and not holds.search(candidate.recorded)
               for asks, holds in PRESUPPOSES):
            continue
        return candidate
    return None


def _retopic(segment: Dict[str, Any], was: Placement, now: Placement, tally: Counter) -> None:
    """Puts a new topic into a segment and rewrites everything that was derived from the old one."""
    segment["specific_condition_name"] = now.topic
    segment["category"] = now.category
    details = segment.get("details")
    if isinstance(details, str):
        segment["details"] = _requoted(details, was, now)
        tally["briefs_rewritten"] += 1
    _redispatch(segment, tally)


def recomputed_dispatch(segment: Dict[str, Any]) -> bool:
    """Rebuilds the dispatch payload, which is derived from the condition the segment carries.

    Args:
        segment: The segment record, modified in place.

    Returns:
        `True` when the segment carried a payload that has now been rebuilt.
    """
    payload = (segment.get("emergency_escalation") or {}).get("expected_dispatch_payload")
    if not payload:
        return False
    condition, severity = segment["specific_condition_name"], segment.get("severity", "")
    payload["mpds_code"] = determinant_code(condition, severity)
    payload["incident_type"] = incident_for(condition).incident_type
    payload["patient_status"] = patient_status_for(condition, severity)
    return True


def _redispatch(segment: Dict[str, Any], tally: Counter) -> None:
    """Recomputes the dispatch payload and counts it."""
    if recomputed_dispatch(segment):
        tally["dispatch_payloads_recomputed"] += 1


def _requoted(details: str, was: Placement, now: Placement) -> str:
    """A brief in which the topic and the category it is filed under are the new ones."""
    details = details.replace(was.topic, now.topic)
    if was.category and now.category:
        details = details.replace(was.category.lower(), now.category.lower())
    return details


def _segment(seeds: Dict[str, Any], placement: Placement) -> Optional[Dict[str, Any]]:
    """The live segment record a placement points at."""
    for session in (seeds.get(placement.mrn) or {}).get("sessions") or []:
        if session["session_id"] != placement.session_id:
            continue
        for segment in session.get("segments") or []:
            if segment["segment_id"] == placement.segment_id:
                return segment
    return None


def _renamed_siblings(seeds: Dict[str, Any], placements: Iterable[Placement], tally: Counter) -> None:
    """Updates the cross-references in which sibling segments name each other's topics."""
    for placement in placements:
        for session in (seeds.get(placement.mrn) or {}).get("sessions") or []:
            if session["session_id"] != placement.session_id:
                continue
            topics = {segment["segment_id"]: segment["specific_condition_name"]
                      for segment in session.get("segments") or []}
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if not isinstance(details, str):
                    continue
                rewritten = details
                for segment_id, topic in topics.items():
                    rewritten = re.sub(rf"{re.escape(segment_id)} \([^)]*\)", f"{segment_id} ({topic})", rewritten)
                if rewritten != details:
                    segment["details"] = rewritten
                    tally["cross_references_updated"] += 1
            session["total_turns"] = sum(int(segment.get("estimated_turns") or 0)
                                         for segment in session.get("segments") or [])


def apply_swaps(seeds: Dict[str, Any], swaps: List[Tuple[Placement, Placement]]) -> Counter:
    """Exchanges the planned topics and repairs every sentence that named them.

    Args:
        seeds: Session seeds keyed by MRN.
        swaps: The pairs to exchange.

    Returns:
        A tally of the changes made.
    """
    tally: Counter = Counter()
    for misplaced, partner in swaps:
        here, there = _segment(seeds, misplaced), _segment(seeds, partner)
        if here is None or there is None:
            continue
        _retopic(here, misplaced, partner, tally)
        _retopic(there, partner, misplaced, tally)
        tally["topics_rerouted"] += 1
    _renamed_siblings(seeds, [placement for pair in swaps for placement in pair], tally)
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    write(DATA_DIR / name, payload)


def main(argv: Iterable[str] | None = None) -> int:
    """Reroutes both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the swaps without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file, emr_file in COHORT_FILES:
        patients, seeds, emr = _load(patients_file), _load(seeds_file), _load(emr_file)
        misplaced_before = len(_placements(patients, seeds, emr)[0])
        swaps = plan_swaps(patients, seeds, emr)
        tally = apply_swaps(seeds, swaps)
        misplaced_after = len(_placements(patients, seeds, emr)[0])
        print(f"[{cohort}] " + ", ".join(f"{key}={value}" for key, value in sorted(tally.items()))
              + f", misplaced topics {misplaced_before} -> {misplaced_after}")
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
