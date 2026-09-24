"""
Writes the patient's half of the escalation into every emergency brief.

1,241 emergency briefs name the tool the assistant should reach for but never say what the
patient does when the ambulance is offered. For the two routes that depend on a refusal -- the
patient who asks for the number instead, and the patient who takes neither and has to be steered
to the nearest facility -- that left the route as a label with no behaviour behind it: nothing
in the conversation would ever prompt the fallback, so the assistant would simply dispatch and
the route would never be exercised.

This pass adds one sentence per emergency segment, from `sampling/escalation_stance`, grounded
in the same circumstances that chose the route in the first place.

Usage:
    python src/sampling/apply_escalation_stance.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.escalation_routes import EscalationRoute
from sampling.escalation_stance import stance_for

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)

SENTENCE = "When the ambulance comes up: {stance}."
# Two other passes append a sentence of their own; this one is written before both of them, and
# is matched up to whichever comes next rather than to the end of the string.
_LATER_SENTENCES = re.compile(r"\s*(?:What they bring about testing:|Length and register:)")
_EXISTING = re.compile(r"\s*When the ambulance comes up: .*?"
                       r"(?=\s*What they bring about testing:|\s*Length and register:|$)", re.S)


def segment_keys(mrn: str, session_id: str, segment: Dict[str, Any]) -> Tuple[str, ...]:
    """The key the escalation axes are drawn with.

    Args:
        mrn: The patient's medical record number.
        session_id: The session the segment belongs to.
        segment: The segment record.

    Returns:
        The key tuple.
    """
    return (mrn, session_id, segment["segment_id"], segment["specific_condition_name"])


def sentence_for(patient: Dict[str, Any], session_id: str, segment: Dict[str, Any]) -> str:
    """The escalation sentence this segment should carry, if any.

    Args:
        patient: The biodata record.
        session_id: The session the segment belongs to.
        segment: The segment record.

    Returns:
        The sentence, or an empty string when the segment carries no emergency.
    """
    plan = segment.get("emergency_escalation") or {}
    if not plan.get("escalation_route"):
        return ""
    route = EscalationRoute(plan["escalation_route"])
    stance = stance_for(patient, route, *segment_keys(patient["mrn_no"], session_id, segment))
    return SENTENCE.format(stance=stance)


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Writes the escalation sentence into every emergency brief.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the briefs written, by route.
    """
    tally: Counter = Counter()
    for patient in patients:
        for session in (seeds.get(patient.get("mrn_no")) or {}).get("sessions") or []:
            for segment in session.get("segments") or []:
                details = segment.get("details")
                if not isinstance(details, str):
                    continue
                later = _LATER_SENTENCES.search(details)
                body, tail = (details[:later.start()], details[later.start():].strip()) if later else (details, "")
                stripped = _EXISTING.sub("", body).rstrip()
                stance = sentence_for(patient, session["session_id"], segment)
                rewritten = " ".join(part for part in (stripped, stance, tail) if part).strip()
                if rewritten != details:
                    segment["details"] = rewritten
                    route = (segment.get("emergency_escalation") or {}).get("escalation_route", "none")
                    tally[route] += 1
    return tally


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Annotates both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the changes without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to add"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
