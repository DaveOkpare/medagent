"""Let a note's claim about a standing fact answer to the record that holds it.

Six claims about what a patient is taking, or has had all along, each refuted by the record in a
different way.

PT000435's gastroenteritis visit says "Known type 2 diabetes mellitus and a previous lower-limb
amputation. No medications currently." Its first visit, thirty-four months earlier, ordered
metformin 1000 mg and atorvastatin 40 mg, both long-term. A diabetic on nothing is possible; a
diabetic on nothing in a record that put him on two drugs for good is not what that record says.
The sentence goes rather than being replaced, because asserting he is still taking them is a
claim the record does not make either. `let_a_detail_agree_with_the_record_that_holds_it` writes
the sentence this clause sits in, and its replacement now ends at the amputation, so the two
passes settle on the same line whichever runs first.

PT001190's cholera says "the home antihypertensives are continued and the blood pressure charted
through this episode of care" at a blood pressure of 87/53. The orders cannot refute this one --
the chart holds a single visit, so the home drugs are outside it -- but the pressure can: nobody
continues an antihypertensive at that reading. They are held, which is what the charting is for.

EV000054's second visit has him say he "takes amlodipine 10 mg most days", and its plan adds a
thiazide "to current amlodipine 10 mg daily". The amlodipine is first ordered at that very visit;
what the visit before it prescribed, long-term, is lisinopril. So the drug he has been taking is
the lisinopril, and the amlodipine is what this visit adds alongside the thiazide.

EV000065's urinary infection is assessed as the "trigger of acute-on-chronic confusion in a
patient with chronic liver disease and baseline cognitive decline", and goes on to say the
"urinary symptoms are masked by neurocognitive decline". That decline appears in no other field
of twenty visits, on a problem list of seven conditions, and the same note's own history says he
"has become increasingly confused" over two days, which its summary calls new-onset. The
confusion is new; and the second sentence is refuted twice over, because this patient's urinary
symptoms are not masked -- he reports burning and frequency in the line above -- so it goes.

Usage:
    python src/sampling/let_a_standing_drug_claim_answer_to_the_orders.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
A_NON_BREAKING_HYPHEN = "\u2011"


class AsAClaimIsSettled(NamedTuple):
    """One claim about a standing drug, and what the record says instead.

    An empty `read_as` removes the claim, which is the repair where the record refutes it
    without saying what to put in its place.
    """

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_CLAIM_IS_SETTLED: Dict[str, Tuple[AsAClaimIsSettled, ...]] = {
    "train": (
        AsAClaimIsSettled("PT000435", 15, "subjective", " No medications currently.", ""),
        AsAClaimIsSettled("PT001190", 1, "hospital_course_narrative",
                          "the home antihypertensives are continued and the blood pressure"
                          " charted",
                          "the home antihypertensives are held while the blood pressure is low"
                          " and charted"),
    ),
    "eval": (
        AsAClaimIsSettled("EV000065", 23, "assessment",
                          f"trigger of acute{A_NON_BREAKING_HYPHEN}on"
                          f"{A_NON_BREAKING_HYPHEN}chronic confusion in a patient with chronic"
                          " liver disease and baseline cognitive decline",
                          "trigger of new confusion in a patient with chronic liver disease"),
        AsAClaimIsSettled("EV000065", 23, "assessment",
                          "\nThe presentation fits the typical pattern where urinary symptoms"
                          " are masked by neurocognitive decline; prompt antimicrobial therapy"
                          " is therefore essential.",
                          "\nPrompt antimicrobial therapy is therefore essential."),
        AsAClaimIsSettled("EV000054", 2, "subjective",
                          "takes amlodipine 10 mg most days",
                          "takes lisinopril 10 mg most days"),
        AsAClaimIsSettled("EV000054", 2, "plan",
                          "Add hydrochlorothiazide 25 mg oral once daily to current amlodipine"
                          " 10 mg daily",
                          "Add amlodipine 10 mg and hydrochlorothiazide 25 mg oral once daily to"
                          " current lisinopril 10 mg daily"),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def settled(event: Dict[str, Any], row: AsAClaimIsSettled) -> int:
    """Settle one claim against the orders the record holds, in place.

    Returns:
        How many claims moved, which is nought once the note has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Settle every claim one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved = 0
    for row in AS_A_CLAIM_IS_SETTLED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        moved += settled(event, row)
    if moved:
        corpus_files.write(path, charts)
    return moved


def main() -> Dict[str, int]:
    """Settle every claim the roster names.

    Returns:
        How many moved in each cohort, empty where none did.
    """
    return {cohort: moved for cohort in CHART_FILES if (moved := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
