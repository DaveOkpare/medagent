"""Let one bowel disease keep one subtype.

Crohn's disease and ulcerative colitis are two illnesses, and three records code both of them
across their visits with no pattern: one alternates Crohn, colitis, Crohn, colitis through sixteen
encounters, and another codes a single visit "Crohn's disease/ ulcerative colitis, unspecified".
Ten diagnoses and twenty-two sentences say the wrong one of the two, and two of those sentences decline to choose at all: "inflammatory bowel disease (Crohn disease/ulcerative colitis)".

Which one each record has is decided by what that record actually found, not by which name it uses
more often.

PT000432 is Crohn's disease. Its first visit's computed tomography reports "mild wall thickening of
the terminal ileum", and the nursing team measured a perianal skin erythema margin daily through
its last admission, from four centimetres down to one. Small-bowel involvement and perianal disease
are what distinguish Crohn's; a colitis confined to the mucosa of the large bowel produces neither.
Six of its ten bowel visits already code it.

PT000416 is Crohn's disease. Its first visit's colonoscopy "demonstrated segmental ulcerations
typical of Crohn disease". Segmental disease -- skip lesions with normal bowel between them -- is
the endoscopic finding ulcerative colitis does not produce, which runs continuously up from the
rectum. Here the count says the other thing, four visits to three, and the colonoscopy outranks it:
a description of what the endoscope saw is an observation, and a name in a problem field is a label.

PT000173 is ulcerative colitis, on the count alone: nine of its eleven bowel visits code it, and the
record finds nothing either way. It has no endoscopic description, no imaging of the small bowel,
and a perianal examination at four visits that is normal at all four.

The mesalamine all three take decides nothing. It is the first-line maintenance drug for ulcerative
colitis, which would be evidence if any of them were prescribed something else -- but all three are
on it, in nineteen orders between them, beside azathioprine in eleven. It is this corpus's one IBD
regimen rather than a choice any of these clinicians made.

What a normal perianal examination is not: "No perianal skin tags or fissures" appears at eleven
visits across the three records, and every one of them is a negative finding. A routine
examination naming the thing it did not find is not the record finding it.

Usage:
    python src/sampling/let_one_bowel_disease_keep_one_subtype.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILE = "emr.json"
RECORD_FILE = "patients.json"
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
WHERE_THE_DIAGNOSES_ARE_LISTED = "diagnosis_highlights"
CROHN_CODE = "K50.9"
COLITIS_CODE = "K51.9"


class ASubtypeRecoded(NamedTuple):
    """One visit's diagnosis of a disease with two subtypes, and the one its record shows."""

    mrn: str
    at: int
    was: str
    instead: str
    code: str


class ASubtypeRenamed(NamedTuple):
    """One passage naming the subtype, and the name the record's own findings give it."""

    mrn: str
    at: int
    field: Optional[str]
    was: str
    instead: str


A_SUBTYPE_RECODED: Tuple[ASubtypeRecoded, ...] = (
    # PT000432: terminal ileum on computed tomography, perianal erythema measured daily.
    ASubtypeRecoded("PT000432", 2, "Inflammatory Bowel Disease, ulcerative colitis",
                    "Inflammatory Bowel Disease (Crohn disease, unspecified)", CROHN_CODE),
    ASubtypeRecoded("PT000432", 4, "Ulcerative colitis, unspecified",
                    "Crohn disease, unspecified", CROHN_CODE),
    ASubtypeRecoded("PT000432", 9, "Acute severe ulcerative colitis",
                    "Acute severe Crohn colitis", CROHN_CODE),
    ASubtypeRecoded("PT000432", 15, "Acute severe ulcerative colitis",
                    "Acute severe Crohn colitis", CROHN_CODE),
    # PT000416: segmental ulcerations on colonoscopy.
    ASubtypeRecoded("PT000416", 2, "Inflammatory Bowel Disease, ulcerative colitis (in remission)",
                    "Inflammatory Bowel Disease (Crohn disease, unspecified), in remission",
                    CROHN_CODE),
    ASubtypeRecoded("PT000416", 3, "Inflammatory Bowel Disease, ulcerative colitis, in remission",
                    "Inflammatory Bowel Disease, Crohn disease, in remission", CROHN_CODE),
    ASubtypeRecoded("PT000416", 9,
                    "Ulcerative colitis, unspecified, without complications (in remission)",
                    "Crohn disease, unspecified, without complications (in remission)", CROHN_CODE),
    ASubtypeRecoded("PT000416", 10,
                    "Inflammatory Bowel Disease, ulcerative colitis, unspecified (stable)",
                    "Inflammatory Bowel Disease, Crohn disease, unspecified (stable)", CROHN_CODE),
    # PT000173: nine visits to two, and nothing found either way.
    ASubtypeRecoded("PT000173", 6, "Inflammatory Bowel Disease (Crohn disease, unspecified)",
                    "Inflammatory Bowel Disease (ulcerative colitis, unspecified)", COLITIS_CODE),
    ASubtypeRecoded("PT000173", 19,
                    "Crohn's disease/ ulcerative colitis, unspecified, without complications "
                    "(in remission)",
                    "Ulcerative colitis, unspecified, without complications (in remission)",
                    COLITIS_CODE),
)

# Where `field` is None the passage is the planned summary.
A_SUBTYPE_RENAMED: Tuple[ASubtypeRenamed, ...] = (
    ASubtypeRenamed("PT000432", 2, "assessment",
                    "Ulcerative colitis is presently in clinical remission",
                    "Crohn disease is presently in clinical remission"),
    ASubtypeRenamed("PT000432", 4, "assessment", "a moderate ulcerative colitis flare",
                    "a moderate Crohn disease flare"),
    ASubtypeRenamed("PT000432", 9, "admission_diagnosis",
                    "Acute severe ulcerative colitis (severe)",
                    "Acute severe Crohn colitis (severe)"),
    ASubtypeRenamed("PT000432", 9, "discharge_diagnosis", "Acute severe ulcerative colitis",
                    "Acute severe Crohn colitis"),
    ASubtypeRenamed("PT000432", 15, "admission_diagnosis",
                    "Acute severe ulcerative colitis (severe) – ICD‑10 K51.9",
                    "Acute severe Crohn colitis (severe) – ICD‑10 K50.9"),
    ASubtypeRenamed("PT000432", 15, "discharge_diagnosis",
                    "Acute severe ulcerative colitis – ICD‑10 K51.9",
                    "Acute severe Crohn colitis – ICD‑10 K50.9"),
    ASubtypeRenamed("PT000432", 15, "hospital_course_narrative",
                    "admitted to the ward with Acute severe ulcerative colitis",
                    "admitted to the ward with Acute severe Crohn colitis"),
    ASubtypeRenamed("PT000432", 9, None, "Diagnosed with Acute severe ulcerative colitis",
                    "Diagnosed with Acute severe Crohn colitis"),
    ASubtypeRenamed("PT000432", 15, None, "Diagnosed with Acute severe ulcerative colitis",
                    "Diagnosed with Acute severe Crohn colitis"),
    ASubtypeRenamed("PT000416", 2, "subjective", "her ulcerative colitis over the past few months",
                    "her Crohn disease over the past few months"),
    ASubtypeRenamed("PT000416", 2, "assessment",
                    "Inflammatory Bowel Disease – ulcerative colitis, currently in clinical",
                    "Inflammatory Bowel Disease – Crohn disease, currently in clinical"),
    ASubtypeRenamed("PT000416", 3, "subjective", "her ulcerative colitis remains well controlled",
                    "her Crohn disease remains well controlled"),
    ASubtypeRenamed("PT000416", 3, "assessment", "ulcerative colitis is in sustained remission",
                    "Crohn disease is in sustained remission"),
    ASubtypeRenamed("PT000416", 9, "assessment",
                    "Inflammatory Bowel Disease (ulcerative colitis) remains in clinical remission",
                    "Inflammatory Bowel Disease (Crohn disease) remains in clinical remission"),
    ASubtypeRenamed("PT000416", 9, "plan", "fibre intake appropriate to ulcerative colitis",
                    "fibre intake appropriate to Crohn disease"),
    ASubtypeRenamed("PT000416", 9, "plan", "material on ulcerative colitis remission maintenance",
                    "material on Crohn disease remission maintenance"),
    ASubtypeRenamed("PT000416", 10, "subjective", "any flare of her ulcerative colitis",
                    "any flare of her Crohn disease"),
    ASubtypeRenamed("PT000416", 10, "plan", "Continue current ulcerative colitis regimen",
                    "Continue current Crohn disease regimen"),
    # Four more sentences name the subtype at visits whose diagnosis never did, including two that
    # hedge it as "Crohn disease/ulcerative colitis" -- which is the generator declining to choose
    # rather than a clinician recording an unclassified colitis.
    ASubtypeRenamed("PT000416", 4, "assessment",
                    "Inflammatory Bowel Disease – chronic ulcerative colitis in remission",
                    "Inflammatory Bowel Disease – chronic Crohn disease in remission"),
    ASubtypeRenamed("PT000416", 7, "assessment",
                    "inflammatory bowel disease (Crohn disease/ulcerative colitis)",
                    "inflammatory bowel disease (Crohn disease)"),
    ASubtypeRenamed("PT000416", 12, "plan", "reassess ulcerative colitis status",
                    "reassess Crohn disease status"),
    ASubtypeRenamed("PT000173", 20, "assessment",
                    "inflammatory bowel disease (Crohn's/ulcerative colitis in remission)",
                    "inflammatory bowel disease (ulcerative colitis in remission)"),
)


def the_visit_at(chart: List[Dict], index: int) -> Optional[Dict]:
    """The encounter carrying one event index."""
    for visit in chart:
        if (visit.get("metadata") or {}).get("event_index") == index:
            return visit
    return None


def the_entry_at(record: Dict, index: int) -> Optional[Dict]:
    """The timeline entry carrying one event index."""
    for entry in record.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    return None


def the_subtype_recoded(visit: Dict, row: ASubtypeRecoded) -> bool:
    """Name and code one diagnosis for the subtype its record shows.

    Args:
        visit: The encounter holding the diagnosis.
        row: The diagnosis, the name it takes and the code that goes with it.

    Returns:
        `True` where it moved.

    Raises:
        ValueError: Where the visit holds neither name.
    """
    held = (visit.get("metadata") or {}).get("diagnoses") or []
    for diagnosis in held:
        if diagnosis.get("name") == row.was:
            diagnosis["name"], diagnosis["icd10_code"] = row.instead, row.code
            return True
    if any(one.get("name") == row.instead for one in held):
        return False
    msg = f"{row.mrn} visit {row.at} holds neither name of {row.was!r}"
    raise ValueError(msg)


def the_subtype_renamed(visit: Dict, entry: Optional[Dict], row: ASubtypeRenamed) -> bool:
    """Write one passage with the subtype its record shows.

    Args:
        visit: The encounter holding the passage.
        entry: The timeline entry, where the passage is the planned summary.
        row: The passage and the two readings of it.

    Returns:
        `True` where it moved.
    """
    if row.field is None:
        if entry is None:
            return False
        holder, field = entry, WHERE_THE_PLAN_SUMS_IT_UP
    else:
        note = (visit.get("note") or {}).get("note")
        if not isinstance(note, dict) or row.field not in note:
            return False
        holder, field = note, row.field
    passage = holder.get(field) or ""
    if row.instead in passage:
        return False
    if row.was not in passage:
        msg = f"{row.mrn} E{row.at} [{field}] does not read {row.was!r}"
        raise ValueError(msg)
    holder[field] = passage.replace(row.was, row.instead)
    return True


def the_highlights_recoded(entry: Dict, row: ASubtypeRecoded) -> int:
    """Name the subtype in one timeline's diagnosis highlights.

    Args:
        entry: The timeline entry.
        row: The diagnosis and the name it takes.

    Returns:
        How many highlights moved.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_THE_DIAGNOSES_ARE_LISTED)
    if not isinstance(highlights, list):
        return 0
    moved = 0
    for place, line in enumerate(highlights):
        if line == row.was:
            highlights[place] = row.instead
            moved += 1
    return moved


def _settle(dry_run: bool) -> Dict[str, int]:
    """Give each of the three records one subtype.

    Args:
        dry_run: Where true, nothing is written.

    Returns:
        How many diagnoses, passages and highlights moved.
    """
    charts = json.loads((DATA_DIR / CHART_FILE).read_text())
    records = {one["mrn_no"]: one
               for one in json.loads((DATA_DIR / RECORD_FILE).read_text())}
    diagnoses, passages, highlights = 0, 0, 0
    for row in A_SUBTYPE_RECODED:
        visit = the_visit_at(charts.get(row.mrn) or [], row.at)
        if visit is None:
            continue
        if the_subtype_recoded(visit, row):
            diagnoses += 1
        entry = the_entry_at(records.get(row.mrn, {}), row.at)
        if entry:
            highlights += the_highlights_recoded(entry, row)
    for row in A_SUBTYPE_RENAMED:
        visit = the_visit_at(charts.get(row.mrn) or [], row.at)
        if visit is None:
            continue
        if the_subtype_renamed(visit, the_entry_at(records.get(row.mrn, {}), row.at), row):
            passages += 1
    counted = {"a diagnosis coded for the subtype the record shows": diagnoses,
               "a passage naming it": passages,
               "a highlight naming it": highlights}
    moved = {name: count for name, count in counted.items() if count}
    if moved and not dry_run:
        write(DATA_DIR / CHART_FILE, charts)
        write(DATA_DIR / RECORD_FILE, list(records.values()))
    return moved


def main() -> None:
    """Give each record one subtype."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(_settle(args.dry_run), indent=1))


if __name__ == "__main__":
    main()
