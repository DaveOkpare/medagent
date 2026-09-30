"""
Gives each conversation about one visit a different question to ask of it.

Seven conversations cite a single diabetes review, six a single cirrhosis admission. A patient really
does return to one event again and again, so the count is not the fault -- but 503 of those groups hold
two conversations with the same kind, the same severity and the same outcome, which means two exchanges
that would play out the same way.

Each conversation about a visit now carries the facet of the condition it is about: the first asks what
the tablets started that day are for, the next why the sugars are no better anyway, the next about a
side effect, the next about the feet. The facets are handed out in date order, so consecutive
conversations move through the condition rather than circling it.

The facet is a sentence appended to the brief that tells the user-simulator how to play the exchange.
Nothing else about the segment changes: the kind of exchange, its severity and its outcome are what the
corpus was sampled for.

Usage:
    python src/sampling/vary_repeated_topics.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

from data.corpus_files import write
from data.presentation_axes import facet_of
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}

# From this many conversations about one visit, two of them start to read alike.
REPEATED_FROM = 2
# How the facet is written into the brief, and how a facet written by an earlier run is found again.
FACET_NOTE = " This conversation's angle on that visit is {facet}."
EXISTING_NOTE = re.compile(r"\s*This conversation's angle on that visit is [^.]*\.")


def with_facet(details: str, facet: str) -> str:
    """A brief that says which facet of the condition this conversation is about.

    Args:
        details: The brief as written, with or without a facet from an earlier run.
        facet: What this conversation wants to know.

    Returns:
        The brief carrying exactly one facet.
    """
    return EXISTING_NOTE.sub("", details).rstrip() + FACET_NOTE.format(facet=facet)


def repeated_topics(seed: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """The conversations of one patient that cite the same visit, oldest first.

    Args:
        seed: The patient's session seed.

    Returns:
        Event index to the segments citing it, for the visits cited more than once.
    """
    citing: Dict[int, List[Tuple[float, Dict[str, Any]]]] = defaultdict(list)
    for session in seed.get("sessions") or []:
        when = days_ago(str(session.get("date_offset") or ""))
        for segment in session.get("segments") or []:
            for index in segment.get("linked_emr_event_indices") or []:
                citing[index].append((-abs(when) if when is not None else 0.0, segment))
    return {index: [segment for _, segment in sorted(found, key=lambda row: row[0])]
            for index, found in citing.items() if len(found) >= REPEATED_FROM}


def vary_topics(mrn: str, seed: Dict[str, Any], tally: Counter) -> int:
    """Give each of one patient's repeated conversations its own question.

    Args:
        mrn: The patient's record number, which seeds where each run of facets starts.
        seed: The patient's session seed, corrected in place.
        tally: Counter of what was varied, updated in place.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for index, segments in repeated_topics(seed).items():
        for position, segment in enumerate(segments):
            written = str(segment.get("details") or "")
            settled = with_facet(written, facet_of(position, mrn, str(index)))
            if settled != written:
                segment["details"] = settled
                changed += 1
        tally[f"a visit {len(segments)} conversations ask about"] += 1
    return changed


def vary_cohort(cohort: str, dry_run: bool) -> Tuple[Counter, int]:
    """Give every repeated conversation in one cohort its own question.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        (counter of what was varied, how many briefs changed).
    """
    _, _, seed_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(vary_topics(mrn, seed, tally) for mrn, seed in seeds.items())
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally, changed


def main() -> None:
    """Gives each conversation about one visit a different question to ask of it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally, changed = vary_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {changed} briefs given their own angle, across {sum(tally.values())} visits")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
