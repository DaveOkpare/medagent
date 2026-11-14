"""
Makes a conversation that looks back at a visit quote the illness that visit now records.

A brief looking back at a visit quotes that visit's planned summary verbatim: `What actually
happened then: "..."`. `let_the_recap_quote_the_visit_it_cites` brings such a quote up to date
where it has drifted from the summary -- a figure moved, a citation was re-pointed -- and it holds
the quote to a similarity threshold, deliberately, because two hundred quotes in the corpus were
never summaries in the first place and a looser reading would rewrite all of them.

Twelve quotes fall past that threshold for the opposite reason. They are summaries, in the
generator's own shape, of a diagnosis the record holds nowhere: a diversification pass retyped the
cited visit and the brief kept describing the illness that visit used to carry. Peace's impetigo
segment is walked through as "Diagnosed with Cutaneous leishmaniasis; topical paromomycin for 20
days"; Christopher's urinary tract infection as "Urogenital schistosomiasis with obstructive
uropathy"; Chukwuma's typhoid fever as "Human African trypanosomiasis (T. b. gambiense)". The
quote scores 0.29 to 0.52 against the summary it is supposed to be, which is why a drift threshold
cannot see it, and the retired names survive nowhere else in those records -- the retyping reached
the chart, the timeline and the segment's own topic, and stopped at the quoted prose.

The discriminator is sharper than similarity: the summary shape states the diagnosis as
`Diagnosed with X;`, and X is checkable against every diagnosis, linked condition and summary the
patient's record holds. Three thousand seven hundred and thirty-six quotes name a diagnosis that
way, and twelve name one their own record cannot account for. Eleven name an illness the record has
nowhere at all. The twelfth is the same fault read from the other end: Layla's brief is topiced on
the stage 5 kidney review it cites and quotes a template summary of the pre-eclampsia admission
eleven months before it, which the record does hold -- at another visit, and since rewritten by
hand, so that the kept copy resembles neither the visit it quotes nor the one it cites.

What they quote instead is derived, not written: each segment cites one visit, and the repair is
that visit's planned summary as it now reads. Where a retired exposure survives in the chart as
history it stays -- Peace's note keeps the sandfly bite that "has since resolved", Emmanuel's keeps
the lake he swam in, and both are now the history of the illness the record does record.

Usage:
    python src/sampling/let_a_recap_quote_the_illness_its_visit_recorded.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
QUOTES_NAMING_A_DIAGNOSIS = 3736
QUOTES_NAMING_ONE_THE_RECORD_CANNOT_ACCOUNT_FOR = 12
RECORDS_THEY_SIT_IN = 11
OF_THOSE_AN_ILLNESS_THE_RECORD_HAS_NOWHERE = 11
OF_THOSE_ANOTHER_VISIT_IN_THE_SAME_RECORD = 1
# After the repair, eight of the twelve quote a summary that states its diagnosis in another form --
# "Intestinal amoebiasis (amoebic dysentery), moderate presentation", a ward stay's discharge
# clause -- so the population the census is read against is smaller than the one it was measured on.
# One more since, and not a drift: raising three patients' schooling raised their health literacy,
# and the pass that owns that coupling rebuilt the three briefs quoting it. One of the rebuilt
# briefs quotes a summary that states its diagnosis, so the population it is read against grew.
# Four fewer since `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's and
# PT000428's problem lists, which dropped the briefs quoting the visits that went with them.
# Fourteen fewer since `let_a_session_walk_a_visit_through_once` dropped the copies of
# twenty-two conversations their own session held twice. One fewer again since
# `let_a_walkthrough_have_the_visit_it_walks_through` moved PT001205's brief off the summary of an
# admission that says "Diagnosed with Acute pyelonephritis;" and onto a routine review of a
# diabetes found two years earlier at an outreach, which is not a visit anything was diagnosed at.
# Twenty-three fewer again: `let_the_chat_stand_clear_of_the_visit` retyped twenty-five
# presentations as the recovery from the visit they cite, and a recovery opens on the visit rather
# than quoting its summary, so twenty-three quotes naming a diagnosis went with the old opening.
# Four fewer again: `let_a_brief_quote_the_visit_it_cites` swept the ninety-three briefs whose
# quote had drifted from the recap it copied, and four of them now quote a summary naming a
# different diagnosis -- the one belonging to the visit the segment actually cites.
# Three fewer again: ten day visits dated inside a stay were dropped by
# `let_a_visit_the_record_cannot_place_be_dropped`, and three of their summaries named a
# diagnosis.
# Two fewer again: `let_a_summary_describe_the_visit_it_summarises` rewrote the encounter
# summaries of PT000242's visit 23 and EV000293's visit 11, each of which described a
# different visit of its own record, and neither replacement names a diagnosis inside the
# span its brief quotes.
QUOTES_NAMING_A_DIAGNOSIS_ONCE_SETTLED = 3677

# How a brief quotes the visit it looks back at, as `let_the_recap_quote_the_visit_it_cites` reads
# it. The quote runs to the closing mark.
A_RECAP_QUOTES_IT = re.compile(r"(?P<opens>(?:Back then:|What actually happened then:|Context:)\s*[\"“])"
                               r"(?P<quote>[^\"”]{40,})(?P<closes>[\"”])")


class AsTheRecapShouldRead(NamedTuple):
    """One brief quoting a visit, and the illness its quote names that the record has nowhere."""

    mrn: str
    session: str
    segment: str
    retired: str


# A roster, not a predicate: once the quote reads the way the record does, a predicate over the
# repaired corpus reports nothing and the follow-through has no list to work from.
AS_THE_RECAP_SHOULD_READ: Dict[str, Tuple[AsTheRecapShouldRead, ...]] = {
    "train": (
        AsTheRecapShouldRead("PT000045", "S-015", "SEG-03", "Intestinal schistosomiasis (S. mansoni)"),
        AsTheRecapShouldRead("PT000244", "S-007", "SEG-03", "Human African trypanosomiasis (T. b. gambiense)"),
        AsTheRecapShouldRead("PT000272", "S-010", "SEG-01", "Urogenital schistosomiasis (S. haematobium)"),
        AsTheRecapShouldRead("PT000329", "S-005", "SEG-01", "Cutaneous leishmaniasis"),
        AsTheRecapShouldRead("PT000329", "S-009", "SEG-02", "Cutaneous leishmaniasis"),
        AsTheRecapShouldRead("PT000339", "S-006", "SEG-01", "Cutaneous leishmaniasis"),
        AsTheRecapShouldRead("PT000409", "S-008", "SEG-02", "Urogenital schistosomiasis with obstructive uropathy"),
        AsTheRecapShouldRead("PT000458", "S-011", "SEG-01", "Urogenital schistosomiasis with obstructive uropathy"),
        AsTheRecapShouldRead("PT000843", "S-001", "SEG-02", "Hepatosplenic schistosomiasis"),
        AsTheRecapShouldRead("PT001354", "S-001", "SEG-01", "Urogenital schistosomiasis with obstructive uropathy"),
        AsTheRecapShouldRead("PT001380", "S-001", "SEG-01", "Onchocerciasis with sclerosing keratitis"),
    ),
    "eval": (
        AsTheRecapShouldRead("EV000314", "S-005", "SEG-01", "Pre-eclampsia without severe features"),
    ),
}


def the_summary_of(patient: Dict[str, Any], index: int) -> str:
    """One planned visit's summary, as the timeline now records it.

    Args:
        patient: The patient, read for the planned timeline.
        index: The event number.

    Returns:
        The summary, or the empty string where that event has none.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return str(entry.get("encounter_summary") or "")
    return ""


def the_segment_of(seeds: Dict[str, Any], row: AsTheRecapShouldRead) -> Dict[str, Any]:
    """The one segment a row names.

    Args:
        seeds: The patient's conversations.
        row: The row, naming the session and the segment.

    Returns:
        The segment.

    Raises:
        KeyError: If the patient's conversations hold no such segment.
    """
    for session in seeds.get("sessions") or []:
        if session.get("session_id") != row.session:
            continue
        for segment in session.get("segments") or []:
            if segment.get("segment_id") == row.segment:
                return segment
    msg = f"{row.mrn} has no segment {row.session} {row.segment}"
    raise KeyError(msg)


def the_cited_visit_of(segment: Dict[str, Any], row: AsTheRecapShouldRead) -> int:
    """The one event a segment cites, which is the visit its quote must describe.

    Args:
        segment: The conversation.
        row: The row, for the message a bad citation raises.

    Returns:
        The event number.

    Raises:
        ValueError: If the segment cites anything other than exactly one event.
    """
    cited = [int(index) for index in segment.get("linked_emr_event_indices") or []]
    if len(cited) != 1:
        msg = f"{row.mrn} {row.session} {row.segment} cites {cited}, not one visit"
        raise ValueError(msg)
    return cited[0]


def the_recap_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                      row: AsTheRecapShouldRead) -> bool:
    """Put one brief's quote on the illness its cited visit records, in place.

    Args:
        patient: The patient, read for the planned summary.
        seeds: The patient's conversations.
        row: The brief, and the illness its quote names that the record has nowhere.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If the brief holds no quote, or the cited visit has no summary.
    """
    segment = the_segment_of(seeds, row)
    details = str(segment.get("details") or "")
    found = A_RECAP_QUOTES_IT.search(details)
    if found is None:
        msg = f"{row.mrn} {row.session} {row.segment} quotes no visit"
        raise ValueError(msg)
    summary = the_summary_of(patient, the_cited_visit_of(segment, row))
    if not summary:
        msg = f"{row.mrn} {row.session} {row.segment} cites a visit with no summary"
        raise ValueError(msg)
    if found.group("quote") == summary:
        return False
    if row.retired not in found.group("quote"):
        msg = f"{row.mrn} {row.session} {row.segment} no longer quotes {row.retired!r}"
        raise ValueError(msg)
    segment["details"] = (details[:found.start("quote")] + summary + details[found.end("quote"):])
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's recaps quote the illnesses their visits recorded."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patient_file)
    seeds = read(DATA_DIR / seed_file)
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    settled = 0
    for row in AS_THE_RECAP_SHOULD_READ[cohort]:
        settled += the_recap_settled(by_mrn[row.mrn], seeds[row.mrn], row)
    if not dry_run and settled:
        write(DATA_DIR / seed_file, seeds)
    return {"recaps quoting an illness the record has nowhere": settled}


def main() -> None:
    """Let a recap quote the illness its visit recorded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
