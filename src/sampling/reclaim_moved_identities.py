"""
Makes a moved illness belong to the person it was moved to.

Nine catastrophes were taken off two patients who could not plausibly have had all of them and given
to nine new people. The encounter and the conversation moved verbatim, though, so the note for a
forty-one-year-old tea seller still opened "Ifrah Aden, a 30-year-old Somali primary-school teacher",
and a thirty-one-year-old man's cholera admission was written up as "Rose Namusoke, 53-year-old
seamstress". Three of the nine were given the other sex from the person whose note they carry.

The plan behind each visit is corrected here -- the name, the age, the occupation, and the pronouns
where the sex differs -- and the visit is then listed for the encounter stage, which writes the note
again from the corrected plan. The brief is rebuilt from that plan afterwards, so the conversation
quotes the visit as it now reads. Rewriting the note's own prose in place was the alternative, and
flipping a clinical narrative's pronouns by pattern gets "brought her to theatre" wrong.

Each patient's weight and height also move off the figure they inherited, since nine people who
happen to weigh exactly what the patient they came from weighed is its own tell.

Usage:
    python src/sampling/reclaim_moved_identities.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"
SEED_FILE = DATA_DIR / "session_seeds.json"
TO_WRITE = DATA_DIR / "encounters_to_write.json"

# Who each moved illness came from, so the text it carries can be found and replaced.
CAME_FROM = {"PT000503": "PT000087", "PT000504": "PT000087", "PT000505": "PT000087",
             "PT000506": "PT000087", "PT000507": "PT000087", "PT000508": "PT000106",
             "PT000509": "PT000106", "PT000510": "PT000106", "PT000511": "PT000106"}
# How much each new patient's build differs from the one they inherited, in order, so no two share it.
BUILD_OFFSETS = ((-7.0, -5.0), (12.0, 9.0), (-11.0, -3.0), (4.0, -6.0), (-4.0, 2.0),
                 (8.0, 4.0), (6.0, 11.0), (-6.0, -8.0), (-9.0, -10.0))
MIN_ADULT_WEIGHT_KG = 45.0
MIN_ADULT_HEIGHT_CM = 148.0
# An age as a note writes it, with whatever hyphens the typography uses.
HYPHEN = r"[\s‐-―-]"
STATED_AGE = re.compile(rf"\b\d{{1,3}}{HYPHEN}year{HYPHEN}old\b")
# Pronouns, for the three whose sex differs from the person whose words they inherited. "Her" is both
# the possessive and the object, and only the object becomes "him", so the object cases are matched
# first: after a verb that takes one, and before the punctuation or conjunction that ends a clause.
# A relative's sex does not follow the patient's -- a man's mother is still his mother -- so only the
# spouse is flipped, which is the one relative the patient's own sex decides.
TAKES_AN_OBJECT = (r"brought|took|found|admitted|referred|transferred|discharged|told|advised|"
                   r"reassured|examined|treated|reviewed|seen|sent|kept|nursed|accompanied|joined")
CLAUSE_ENDS = r"(?=\s*[.,;:)]|\s+(?:and|but|while|so|then|who|because|until|before|after)\b|$)"
SHE_TO_HE = ((re.compile(rf"\b({TAKES_AN_OBJECT})\s+her\b", re.I), r"\1 him"),
             (re.compile(rf"\bher\b{CLAUSE_ENDS}"), "him"),
             (re.compile(r"\bshe\b"), "he"), (re.compile(r"\bShe\b"), "He"),
             (re.compile(r"\bher\b"), "his"), (re.compile(r"\bHer\b"), "His"),
             (re.compile(r"\bhers\b"), "his"), (re.compile(r"\bherself\b"), "himself"),
             (re.compile(r"\bwoman\b"), "man"), (re.compile(r"\blady\b"), "gentleman"),
             (re.compile(r"\bhusband\b"), "wife"))
HE_TO_SHE = ((re.compile(r"\bhis\b"), "her"), (re.compile(r"\bHis\b"), "Her"),
             (re.compile(r"\bhe\b"), "she"), (re.compile(r"\bHe\b"), "She"),
             (re.compile(r"\bhim\b"), "her"), (re.compile(r"\bhimself\b"), "herself"),
             (re.compile(r"\bman\b"), "woman"), (re.compile(r"\bwife\b"), "husband"))


def rewritten_for(text: str, source: Dict[str, Any], recipient: Dict[str, Any]) -> str:
    """One piece of prose, written about the person it now belongs to.

    Args:
        text: The prose as it came across with the illness.
        source: The patient the illness was taken from.
        recipient: The patient it was given to.

    Returns:
        The rewritten prose.
    """
    settled = text
    for before, after in _substitutions(source, recipient):
        settled = re.sub(rf"\b{re.escape(before)}\b", after, settled)
    settled = STATED_AGE.sub(f"{recipient['age']}-year-old", settled)
    if source.get("sex") != recipient.get("sex"):
        for pattern, replacement in (SHE_TO_HE if recipient.get("sex") == "M" else HE_TO_SHE):
            settled = pattern.sub(replacement, settled)
    return settled


def _substitutions(source: Dict[str, Any], recipient: Dict[str, Any]) -> List[Tuple[str, str]]:
    """What to put in place of what: the full name, then the first name, then the occupation."""
    source_name, recipient_name = str(source.get("name") or ""), str(recipient.get("name") or "")
    pairs = [(source_name, recipient_name)]
    if source_name.split() and recipient_name.split():
        pairs.append((source_name.split()[0], recipient_name.split()[0]))
    occupation = str(source.get("occupation") or "")
    if occupation:
        pairs.append((occupation, str(recipient.get("occupation") or "")))
        pairs.append((occupation.lower(), str(recipient.get("occupation") or "").lower()))
    return pairs


def settle_build(recipient: Dict[str, Any], offsets: Tuple[float, float]) -> None:
    """Move a patient's weight and height off the figures they inherited.

    Args:
        recipient: The patient, corrected in place.
        offsets: How far their weight and height sit from the inherited ones.
    """
    weight, height = recipient.get("weight_kg"), recipient.get("height_cm")
    if weight is not None:
        recipient["weight_kg"] = round(max(weight + offsets[0], MIN_ADULT_WEIGHT_KG), 1)
    if height is not None:
        recipient["height_cm"] = round(max(height + offsets[1], MIN_ADULT_HEIGHT_CM), 1)


def reclaim(patients: Dict[str, Dict[str, Any]], emr: Dict[str, Any], seeds: Dict[str, Any],
            tally: Counter) -> List[Dict[str, Any]]:
    """Correct every moved illness's plan, build and brief, and list its visit to be written again.

    Args:
        patients: Every patient, keyed by record number, corrected in place.
        emr: Every patient's encounters, read for which visit moved.
        seeds: Every patient's conversations, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        One row per visit to be written again.
    """
    to_write = []
    for place, (mrn, origin) in enumerate(sorted(CAME_FROM.items())):
        recipient, source = patients.get(mrn), patients.get(origin)
        if recipient is None or source is None:
            continue
        settle_build(recipient, BUILD_OFFSETS[place % len(BUILD_OFFSETS)])
        for item in recipient.get("expected_event_timeline") or []:
            _correct_plan_item(item, source, recipient)
            to_write.append({"mrn_no": mrn, "event_index": item["event_index"],
                             "linked_condition": item.get("linked_condition") or "",
                             "segment_nodes": []})
            tally[f"{mrn}: a visit written for {source['name']} now planned for {recipient['name']}"] += 1
        _correct_briefs(seeds.get(mrn) or {}, source, recipient, tally)
    return to_write


def _correct_plan_item(item: Dict[str, Any], source: Dict[str, Any], recipient: Dict[str, Any]) -> None:
    """Rewrite one plan item's summary and highlights for the patient it now belongs to."""
    summary = item.get("encounter_summary")
    if isinstance(summary, str):
        item["encounter_summary"] = rewritten_for(summary, source, recipient)
    highlights = item.get("key_highlights") or {}
    for field, listed in highlights.items():
        if isinstance(listed, list):
            highlights[field] = [rewritten_for(line, source, recipient) if isinstance(line, str) else line
                                 for line in listed]


def _correct_briefs(seed: Dict[str, Any], source: Dict[str, Any], recipient: Dict[str, Any],
                    tally: Counter) -> None:
    """Rewrite every brief of one patient for the person it now belongs to."""
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            settled = rewritten_for(written, source, recipient)
            if settled != written:
                segment["details"] = settled
                tally[f"{recipient['mrn_no']}: a brief written about {source['name']}"] += 1


def reclaim_cohort(dry_run: bool) -> Counter:
    """Correct every moved illness, and list its visit for the encounter stage.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of what was corrected.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    seeds = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    by_mrn = {row["mrn_no"]: row for row in patients}
    tally: Counter = Counter()
    to_write = reclaim(by_mrn, emr, seeds, tally)
    if not dry_run and tally:
        write(PATIENT_FILE, patients)
        write(SEED_FILE, seeds)
        _list_for_writing(to_write)
    return tally


def _list_for_writing(rows: List[Dict[str, Any]]) -> None:
    """Add these visits to the list the encounter stage reads."""
    listed = json.loads(TO_WRITE.read_text(encoding="utf-8")) if TO_WRITE.exists() else {}
    keyed = {(row["mrn_no"], row["event_index"]): row for row in (listed.get("train") or []) + rows}
    listed["train"] = sorted(keyed.values(), key=lambda row: (row["mrn_no"], row["event_index"]))
    write(TO_WRITE, listed)


def main() -> None:
    """Makes each moved illness belong to the person it was moved to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = reclaim_cohort(arguments.dry_run)
    print(f"{sum(tally.values())} corrections")
    for reason, count in tally.most_common():
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
