"""Let the frailty template report the weight its own chart holds.

One sentence -- "Clinical Frailty Scale 5, weight loss of 4 kg, slow gait with a stick, mild
orthostatic BP drop, MMSE 25/30" -- is written into twenty records, and each carries it four times
over: in the visit's note, in the plan's `encounter_summary`, in that plan item's `note_highlights`,
and again inside the brief of every segment whose conversation looks that visit up, which quotes the
summary verbatim. Sixty-two copies in all.

The template is left where the chart permits it. Six records' charts do not. PT000088's first
frailty visit is the sixth of six weighings at 55.0 kg, and her second is the fourth of four at
45.0 kg: her ten kilograms were lost between them, not in either of the windows the notes name.
PT000146's twenty-third visit claims a loss of four kilograms in a series climbing 92, 93, 96, 99,
102, 105. PT000093's, PT000261's and PT000297's are flat across the window each names. PT000257's
weight has risen from 42.4 kg to 68.0 kg and sat there for six visits.

So each of those six takes the reading its own chart gives, and takes it in all four places at
once. A repair that stops at the note leaves the plan it was generated from still asserting the
loss, and leaves a conversation retrieving a visit that no longer says what the brief quotes.

What is not changed: the thirteen other records whose plans carry the phrase while no note of theirs
states it. A highlight that quotes a sentence the note never held is the stale-highlight class and
belongs to the pass that owns it, not to this one.

Usage:
    python src/sampling/let_the_frailty_template_report_its_own_chart.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILE = "emr.json"
RECORD_FILE = "patients.json"
SEED_FILE = "session_seeds.json"
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "
# The template's own words, which every one of the four homes repeats.
AS_THE_TEMPLATE_REPORTS_THE_WEIGHT = "Clinical Frailty Scale 5, weight loss of 4 kg"
# And the summary's opening, which lists the loss among the complaints.
AS_THE_SUMMARY_OPENS = "with increasing tiredness, weight loss, slow walking"
INSTEAD_THE_SUMMARY_OPENS = "with increasing tiredness, slow walking"


class AsTheWeightIsReported(NamedTuple):
    """One frailty visit, and what its own chart says its weight did."""

    mrn: str
    at: int
    instead: str


# What each chart gives in the window its note names, in the template's own phrasing.
AS_THE_WEIGHT_IS_REPORTED: Tuple[AsTheWeightIsReported, ...] = (
    AsTheWeightIsReported("PT000088", 6, "Clinical Frailty Scale 5, weight steady over the "
                                         "past year"),
    AsTheWeightIsReported("PT000088", 10, "Clinical Frailty Scale 5, weight unchanged since "
                                          "her last visit"),
    AsTheWeightIsReported("PT000093", 8, "Clinical Frailty Scale 5, weight unchanged since the "
                                         "previous visit"),
    AsTheWeightIsReported("PT000146", 23, "Clinical Frailty Scale 5, weight one kilogram above "
                                          "the previous visit"),
    AsTheWeightIsReported("PT000261", 18, "Clinical Frailty Scale 5, weight unchanged since the "
                                          "previous visit"),
    AsTheWeightIsReported("PT000297", 11, "Clinical Frailty Scale 5, weight unchanged since the "
                                          "previous visit"),
)


class AsANoteReportsTheWeight(NamedTuple):
    """One frailty note's own wording of the loss, which differs from the template's."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# The notes write the loss in their own words, so each is named rather than patterned.
AS_A_NOTE_REPORTS_THE_WEIGHT: Tuple[AsANoteReportsTheWeight, ...] = (
    AsANoteReportsTheWeight(
        "PT000088", 6, "subjective",
        f"has become increasingly fatigued, has lost approximately 4"
        f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg weight, walks more slowly",
        "has become increasingly fatigued, walks more slowly"),
    AsANoteReportsTheWeight(
        "PT000088", 10, "objective",
        f"weight 45.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg (down 4"
        f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since last visit)",
        f"weight 45.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg (unchanged since last visit, ten "
        f"kilograms below her weight a year ago)"),
    AsANoteReportsTheWeight(
        "PT000088", 10, "subjective",
        f"has become progressively more tired, has lost about 4"
        f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, walks more slowly",
        "has become progressively more tired, walks more slowly"),
    AsANoteReportsTheWeight(
        "PT000093", 8, "subjective",
        "has become increasingly fatigued, has unintentionally lost about four kilograms, "
        "walks more slowly",
        "has become increasingly fatigued, walks more slowly"),
    AsANoteReportsTheWeight(
        "PT000261", 18, "subjective",
        "has become increasingly tired, has unintentionally lost about four kilograms, "
        "walks more slowly",
        "has become increasingly tired, walks more slowly"),
    AsANoteReportsTheWeight(
        "PT000297", 11, "subjective",
        f"has become increasingly tired, has lost approximately 4"
        f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg of weight, walks more slowly",
        "has become increasingly tired, walks more slowly"),
    # Her weight has risen from 42.4 kg to 68.0 kg and held there for six visits, so the two
    # months she names hold no loss at all.
    AsANoteReportsTheWeight(
        "PT000257", 11, "subjective",
        "over the past two months she has unintentionally lost approximately four kilograms",
        "over the past two months her weight has been steady"),
)


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of a chart carrying one event index."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """The plan item of a record describing one event index."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def written(holder: Dict[str, Any], key: str, was: str, instead: str) -> bool:
    """Replace one string of a mapping, in place, reporting whether it moved.

    Args:
        holder: The mapping whose value is rewritten in place.
        key: Which value to rewrite.
        was: The words to replace, which must appear exactly once.
        instead: What to write in their place.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the value does not hold the old words exactly once.
    """
    said = holder.get(key) or ""
    if instead in said and was not in said:
        return False
    if said.count(was) != 1:
        msg = f"{key} says {was!r} {said.count(was)} times, not once"
        raise ValueError(msg)
    holder[key] = said.replace(was, instead)
    return True


def reported_in_the_note(event: Dict[str, Any], row: AsANoteReportsTheWeight) -> bool:
    """Write one frailty note's own account of the weight to what its chart holds."""
    note = (event.get("note") or {}).get("note") or {}
    return written(note, row.field, row.was, row.instead)


def reported_in_the_plan(item: Dict[str, Any],
                         row: AsTheWeightIsReported) -> Tuple[int, str, str]:
    """Write the plan's summary and highlight to what the visit's chart holds.

    Returns:
        How many places moved, and the summary before and after, so that the briefs quoting
        this visit can be found by the words they quote rather than by the patient alone.
    """
    before = item.get("encounter_summary") or ""
    moved = 0
    for was, instead in ((AS_THE_TEMPLATE_REPORTS_THE_WEIGHT, row.instead),
                         (AS_THE_SUMMARY_OPENS, INSTEAD_THE_SUMMARY_OPENS)):
        moved += written(item, "encounter_summary", was, instead)
    highlights = (item.get("key_highlights") or {}).get("note_highlights") or []
    for position, one in enumerate(highlights):
        if AS_THE_TEMPLATE_REPORTS_THE_WEIGHT in one:
            highlights[position] = one.replace(AS_THE_TEMPLATE_REPORTS_THE_WEIGHT, row.instead)
            moved += 1
    return moved, before, item.get("encounter_summary") or ""


def the_briefs_quoting(seed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every segment of a record's sessions, which is where a brief quotes a summary."""
    return [segment for session in seed.get("sessions") or []
            for segment in session.get("segments") or []]


def reported_in_the_briefs(seed: Dict[str, Any], before: str, after: str) -> int:
    """Requote one visit's summary inside every brief that quotes it.

    A record with two frailty visits has a brief for each, and they differ only in the window
    the summary names, so the quoted summary itself is what identifies which brief is whose.

    Args:
        seed: The record's session seeds, whose segment briefs are rewritten in place.
        before: The summary as the briefs still quote it.
        after: The summary as the plan now reads.

    Returns:
        How many briefs were requoted.
    """
    if before == after:
        # The plan was already rewritten on an earlier run, so its old wording is gone and
        # there is nothing left to tell the briefs apart by. Replacing the new text with
        # itself would count a move on every run.
        return 0
    moved = 0
    for segment in the_briefs_quoting(seed):
        for key, said in list(segment.items()):
            if isinstance(said, str) and before and before in said:
                segment[key] = said.replace(before, after)
                moved += 1
    return moved


def _run(dry_run: bool) -> Dict[str, int]:
    """Let every frailty template report the weight its own chart holds.

    Raises:
        ValueError: If a measured record, visit or plan item is no longer there.
    """
    chart_path, record_path, seed_path = (DATA_DIR / CHART_FILE, DATA_DIR / RECORD_FILE,
                                         DATA_DIR / SEED_FILE)
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))
    by_record = {one["mrn_no"]: one for one in records}

    counted = {"a note claiming a loss its chart denies": 0,
               "a plan still asserting the loss": 0,
               "a brief still quoting the loss": 0}
    for row in AS_A_NOTE_REPORTS_THE_WEIGHT:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        counted["a note claiming a loss its chart denies"] += reported_in_the_note(event, row)
    for row in AS_THE_WEIGHT_IS_REPORTED:
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is None:
            msg = f"No plan item {row.at} of {row.mrn}"
            raise ValueError(msg)
        moved, before, after = reported_in_the_plan(item, row)
        counted["a plan still asserting the loss"] += moved
        counted["a brief still quoting the loss"] += reported_in_the_briefs(
            seeds.get(row.mrn) or {}, before, after)

    written_out = {because: count for because, count in counted.items() if count}
    if written_out and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
        write(seed_path, seeds)
    return written_out


def main() -> None:
    """Let the frailty template report the weight its own chart holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
