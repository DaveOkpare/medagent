"""
Gives each belief-topic segment the remedy name its own patient would use.

Two catalog topics name a Yoruba or Nguni remedy in the topic string itself, so Ugandan,
Ethiopian and Congolese patients were written asking about `agbo`. The topic idea is shared
across the corpus -- a bitter herbal preparation reached for ahead of the clinic -- so only the
name moves: to the patient's own remedy where `data/cultural_health_context` records one, and
out of the string entirely where it records only descriptions of home preparations.

The topic name is quoted inside its own brief and inside sibling segments' cross-references, so
every occurrence in the session is rewritten with it.

Usage:
    python src/sampling/repair_belief_topic_localisation.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.belief_topics import LOCALISABLE_BELIEF_TOPICS, canonical_belief_topic, localised_belief_topic

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)


def _localisable(segment: Dict[str, Any]) -> bool:
    """Whether this segment's topic is one that names a remedy."""
    return canonical_belief_topic(segment.get("specific_condition_name", "")) in LOCALISABLE_BELIEF_TOPICS


def repair_cohort(patients: List[Dict[str, Any]], seeds: Dict[str, Any]) -> Counter:
    """Localises every belief topic in one cohort.

    Args:
        patients: Biodata records.
        seeds: Session seeds keyed by MRN.

    Returns:
        A tally of the renames made.
    """
    tally: Counter = Counter()
    for patient in patients:
        mrn, nationality = patient.get("mrn_no"), patient.get("nationality", "")
        for session in (seeds.get(mrn) or {}).get("sessions") or []:
            renames = _renames_for(session, nationality)
            if not renames:
                continue
            _apply(session, renames, tally)
    return tally


def _renames_for(session: Dict[str, Any], nationality: str) -> List[Tuple[str, str]]:
    """The (current name, localised name) pairs this session needs."""
    pairs = []
    for segment in session.get("segments") or []:
        if not _localisable(segment):
            continue
        current = segment["specific_condition_name"]
        localised = localised_belief_topic(current, nationality)
        if localised != current:
            pairs.append((current, localised))
    return pairs


def _apply(session: Dict[str, Any], renames: List[Tuple[str, str]], tally: Counter) -> None:
    """Renames the topic and every sentence in the session that quotes it."""
    for segment in session.get("segments") or []:
        for current, localised in renames:
            if segment.get("specific_condition_name") == current:
                segment["specific_condition_name"] = localised
                tally["topic_localised"] += 1
            details = segment.get("details")
            if isinstance(details, str) and current in details:
                segment["details"] = details.replace(current, localised)
                tally["brief_rewritten"] += 1
        for field in ("themes", "session_summary"):
            value = session.get(field)
            if isinstance(value, str):
                for current, localised in renames:
                    session[field] = value.replace(current, localised)


def _load(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _save(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    """Localises both cohorts and reports what changed.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report the renames without writing the files")
    args = parser.parse_args(list(argv) if argv is not None else None)

    for cohort, patients_file, seeds_file in COHORT_FILES:
        patients, seeds = _load(patients_file), _load(seeds_file)
        tally = repair_cohort(patients, seeds)
        print(f"[{cohort}] " + (", ".join(f"{key}={value}" for key, value in sorted(tally.items())) or "nothing to localise"))
        if not args.dry_run:
            _save(seeds_file, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
