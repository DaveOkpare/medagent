"""Let a result be the answer the record around it goes on to act on.

A screening test is ordered to settle a question, and what the rest of the record does is the
evidence for which way it was settled. Five of them in this corpus are answered one way and acted
on the other.

PT000043 is screened for HIV four times, at two hepatitis B reviews, a pancreatitis admission and
a typhoid admission, and the two indications that say why say it plainly -- "to exclude HIV
co-infection which would influence management of hepatitis B". All four come back reactive, and
across thirteen visits, two five-day admissions and a coronary intensive care stay the record never
names HIV again: no antiretroviral therapy, no CD4 count, nothing on the problem list. It treats
his hepatitis B with tenofovir alone, which is a drug that would be the whole of an HIV regimen and
is given here as monotherapy -- safe for the patient the record describes and not for the one the
result claims. The corpus answers this screen "Non-reactive" nine hundred and twenty-eight times,
and that is what the record acts on.

PT000696 is screened once, in a dementia assessment, and the indication asks to "confirm ongoing
HIV suppression". There is nothing to confirm: the record is two outpatient visits for mixed
dementia, on amlodipine and donepezil, and names no HIV anywhere. An HIV test belongs in a
cognitive workup -- it is one of the reversible causes -- so the test stays and both the answer and
the question it asks come to what the record holds.

PT000218's hepatitis C genotype is reported 1a at the first visit, and that visit's own assessment
reads "confirmed by detectable HCV RNA (1.2 x10^6 IU/mL) and genotype 1b". Two later visits report
1b as well. A genotype does not change, so three readings outvote the stored one.

The same record then contradicts itself about his treatment. At six months his viral load is
undetectable and the assessment calls it "effective viral suppression on the current direct-acting
antiviral regimen", with the course due to end in about four weeks. At one month it is detectable
again, and the visit says two things its own earlier visit denies: that the load is "unchanged from
prior assessments", which it is not, and that the course "was started at the previous visit", which
is where it was nearly finished. Both figures stay -- a load that rises after suppression is a
breakthrough on treatment and a real course -- and the two sentences come to what happened.

PT000465 is given phenobarbital for epilepsy at four visits. Two of them order it as 30 micrograms
subcutaneously once a week, which is not a route or a unit phenobarbital is given in; it is
darbepoetin's schedule, and the one other order in the corpus written that way is darbepoetin alfa.
The record's own last visit says to "continue phenobarbital 60 mg orally once daily" and the second
of the two says the regimen is "continued at the same dose", so the dose the record continues is
what both come to.

PT000043's angina review asks for a fasting glucose of "4.0-3.0 mmol/L". A target that runs
downwards is not a target, and three is where hypoglycaemia begins; the corpus writes this one
4.0-7.0.

PT000256's neuropathy is charted as ongoing sixteen months before the visit under repair and as a
"year-long history" ten months before it. The planned summary for that visit, and the brief that
quotes it back, both give the duration as four months.

Usage:
    python src/sampling/let_a_result_be_the_answer_its_record_acts_on.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "main": ("emr.json", "patients.json", "session_seeds.json"),
    "eval": ("emr_eval.json", "patient_eval.json", "session_seeds_eval.json"),
}

SCREENS_ANSWERED_AGAINST_THEIR_RECORD = 5
# What the corpus answers an HIV rapid test for a patient it goes on to treat as HIV-negative.
AS_THE_CORPUS_ANSWERS_THE_SCREEN = "Non-reactive"
SCREENS_THE_CORPUS_ANSWERS_THAT_WAY = 928


class AsAResultIsRead(NamedTuple):
    """One metric of one panel, and the reading the record around it acts on."""

    cohort: str
    mrn: str
    at: int
    panel: str
    metric: str
    was: str
    instead: str
    abnormal: bool


AS_A_RESULT_IS_READ: Tuple[AsAResultIsRead, ...] = (
    AsAResultIsRead("main", "PT000043", 8, "HIV Rapid Test", "HIV-1/2 antibody",
                    "Reactive", AS_THE_CORPUS_ANSWERS_THE_SCREEN, False),
    AsAResultIsRead("main", "PT000043", 10, "HIV Rapid Test", "HIV-1/2 antibody",
                    "Reactive", AS_THE_CORPUS_ANSWERS_THE_SCREEN, False),
    AsAResultIsRead("main", "PT000043", 11, "HIV Rapid Test", "HIV-1/2 antibody",
                    "Reactive", AS_THE_CORPUS_ANSWERS_THE_SCREEN, False),
    AsAResultIsRead("main", "PT000043", 13, "HIV Rapid Test", "HIV-1/2 antibody",
                    "Reactive", AS_THE_CORPUS_ANSWERS_THE_SCREEN, False),
    AsAResultIsRead("main", "PT000696", 2, "HIV Rapid Test", "HIV-1/2 antibody",
                    "Reactive", AS_THE_CORPUS_ANSWERS_THE_SCREEN, False),
    AsAResultIsRead("main", "PT000218", 1, "Hepatitis C Genotype Determination", "HCV Genotype",
                    "Genotype 1a", "Genotype 1b", False),
)


class AsAnIndicationReads(NamedTuple):
    """One panel's indication, and the question the record can actually be asking."""

    cohort: str
    mrn: str
    at: int
    panel: str
    was: str
    instead: str


AS_AN_INDICATION_READS: Tuple[AsAnIndicationReads, ...] = (
    AsAnIndicationReads(
        "main", "PT000696", 2, "HIV Rapid Test",
        "to confirm ongoing HIV suppression in the context of dementia assessment",
        "to exclude HIV as a reversible contributor to cognitive decline"),
)


class AsTheOrderReads(NamedTuple):
    """One order, and the drug and dose the record continues it at."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: Dict[str, Any]


# The dose PT000465's last visit says to continue, and the one the middle visit calls "the same".
AS_THE_RECORD_CONTINUES_IT: Dict[str, Any] = {
    "drug_name": "Phenobarbital",
    "dosage": 60.0,
    "dosage_unit": "mg",
    "route": "oral",
    "frequency": "once daily",
    "duration": "indefinite",
    "adherence_status_verified": True,
}

AS_THE_ORDER_READS: Tuple[AsTheOrderReads, ...] = (
    AsTheOrderReads("main", "PT000465", 3, "Phenobarbital", AS_THE_RECORD_CONTINUES_IT),
    AsTheOrderReads("main", "PT000465", 12, "Phenobarbital", AS_THE_RECORD_CONTINUES_IT),
)


class AsThePassageReads(NamedTuple):
    """One passage of a note, and the reading its own record supports."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000043", 16, "plan",
        "fasting glucose 4.0‑3.0 mmol/L",
        "fasting glucose 4.0‑7.0 mmol/L"),
    AsThePassageReads(
        "main", "PT000218", 14, "assessment",
        "Viral load is detectable but unchanged from prior assessments, indicating ongoing "
        "replication despite therapy.",
        "The HCV RNA is detectable at 5.2 log IU/mL, having been undetectable six months ago, so "
        "the virus has broken through on treatment."),
    AsThePassageReads(
        "main", "PT000218", 14, "plan",
        "1. Continue sofosbuvir/velpatasvir 400 mg/100 mg orally once daily; a 12‑week course "
        "was started at the previous visit and is to be completed as scheduled.",
        "1. Continue sofosbuvir/velpatasvir 400 mg/100 mg orally once daily to the end of the "
        "12‑week course begun before the last visit, check adherence at every visit, and refer "
        "to the hepatology service for resistance testing before any retreatment."),
)


class AsAHighlightReads(NamedTuple):
    """One line of a planned visit's highlights, and the result the panel now holds."""

    cohort: str
    mrn: str
    at: int
    kind: str
    was: str
    instead: str


# A highlight quotes the panel beneath it, so a result that moves takes its highlight with it.
AS_A_HIGHLIGHT_READS: Tuple[AsAHighlightReads, ...] = (
    AsAHighlightReads("main", "PT000043", 8, "lab_highlights",
                      "HIV Rapid Test: Reactive",
                      f"HIV Rapid Test: {AS_THE_CORPUS_ANSWERS_THE_SCREEN}"),
    AsAHighlightReads("main", "PT000043", 10, "lab_highlights",
                      "HIV Rapid Test: Reactive",
                      f"HIV Rapid Test: {AS_THE_CORPUS_ANSWERS_THE_SCREEN}"),
    AsAHighlightReads("main", "PT000696", 2, "lab_highlights",
                      "HIV Rapid Test: Reactive",
                      f"HIV Rapid Test: {AS_THE_CORPUS_ANSWERS_THE_SCREEN}"),
)


class AsASummaryReads(NamedTuple):
    """One planned summary, and every brief that quotes it back."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_A_SUMMARY_READS: Tuple[AsASummaryReads, ...] = (
    AsASummaryReads(
        "main", "PT000256", 4,
        "creeping up towards the ankles for 4 months",
        "creeping up towards the ankles for about two years"),
)


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The visit of one chart at an event index.

    Args:
        encounters: The record's whole chart.
        at: The visit's `event_index`.

    Returns:
        The visit, or `None` where the chart has no such index.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] == at:
            return encounter
    return None


def the_result_settled(encounters: Sequence[Dict[str, Any]], row: AsAResultIsRead) -> int:
    """Let one metric read the answer its record acts on.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel, the metric and the two readings.

    Returns:
        1 if the result moved, 0 if it was already settled.

    Raises:
        ValueError: If the panel or the metric is not there to correct.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        msg = f"{row.mrn} has no visit {row.at} to settle {row.metric!r} at"
        raise ValueError(msg)
    for panel in visit.get("lab_results") or []:
        if panel.get("panel_name") != row.panel:
            continue
        for metric in panel.get("metrics") or []:
            if metric.get("name") != row.metric:
                continue
            if metric.get("observed_value") == row.instead:
                return 0
            if metric.get("observed_value") != row.was:
                msg = (f"{row.mrn} visit {row.at} reads {row.metric!r} as "
                       f"{metric.get('observed_value')!r}, not {row.was!r}")
                raise ValueError(msg)
            metric["observed_value"] = row.instead
            metric["is_abnormal"] = row.abnormal
            return 1
    msg = f"{row.mrn} visit {row.at} has no {row.metric!r} in {row.panel!r}"
    raise ValueError(msg)


def the_indication_settled(encounters: Sequence[Dict[str, Any]], row: AsAnIndicationReads) -> int:
    """Let one panel ask the question its record can be asking.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel and the two readings.

    Returns:
        1 if the indication moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        return 0
    for panel in visit.get("lab_results") or []:
        if panel.get("panel_name") != row.panel:
            continue
        if panel.get("indication") == row.instead:
            return 0
        if panel.get("indication") == row.was:
            panel["indication"] = row.instead
            return 1
    return 0


def the_order_settled(encounters: Sequence[Dict[str, Any]], row: AsTheOrderReads) -> int:
    """Let one order carry the dose, route and schedule the record continues it at.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the drug as ordered and the order the record supports.

    Returns:
        1 if the order moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        return 0
    for position, order in enumerate(visit.get("medications") or []):
        if order.get("drug_name") != row.was:
            continue
        if order == row.instead:
            return 0
        visit["medications"][position] = dict(row.instead)
        return 1
    return 0


def the_passage_of_the_note_settled(encounters: Sequence[Dict[str, Any]],
                                    row: AsThePassageReads) -> int:
    """Let one field of one note read what its own record supports.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the two readings.

    Returns:
        1 if the passage moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        return 0
    body = (visit.get("note") or {}).get("note")
    if not isinstance(body, dict) or not isinstance(body.get(row.field), str):
        return 0
    settled = the_passage_settled(body[row.field], row.was, row.instead)
    if settled == body[row.field]:
        return 0
    body[row.field] = settled
    return 1


def the_highlight_settled(patient: Dict[str, Any], row: AsAHighlightReads) -> int:
    """Let one planned highlight quote the result its panel now holds.

    Args:
        patient: The patient's header, edited in place.
        row: The visit, the kind of highlight and the two readings.

    Returns:
        1 if the highlight moved, 0 if it was already settled.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != row.at:
            continue
        lines = (entry.get("key_highlights") or {}).get(row.kind)
        if not isinstance(lines, list) or row.was not in lines:
            continue
        lines[lines.index(row.was)] = row.instead
        return 1
    return 0


def the_summary_settled(patient: Dict[str, Any], row: AsASummaryReads) -> int:
    """Let one planned summary read what the visits around it chart.

    Args:
        patient: The patient's header, edited in place.
        row: The visit and the two readings.

    Returns:
        1 if the summary moved, 0 if it was already settled.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != row.at:
            continue
        written = entry.get("encounter_summary")
        if not isinstance(written, str):
            continue
        settled = the_passage_settled(written, row.was, row.instead)
        if settled != written:
            entry["encounter_summary"] = settled
            return 1
    return 0


def the_quotations_settled(seed: Dict[str, Any], row: AsASummaryReads) -> int:
    """Let every brief quoting one summary quote the reading it now holds.

    Args:
        seed: The patient's session seeds, edited in place.
        row: The visit and the two readings.

    Returns:
        The number of briefs rewritten.
    """
    rewritten = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = segment.get("details")
            if not isinstance(written, str):
                continue
            settled = the_passage_settled(written, row.was, row.instead)
            if settled != written:
                segment["details"] = settled
                rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every result in one cohort be the answer its record acts on.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_name, patients_name, seeds_name = COHORT_FILES[cohort]
    emr_path, patients_path, seeds_path = (DATA_DIR / emr_name, DATA_DIR / patients_name,
                                           DATA_DIR / seeds_name)
    emr = json.loads(emr_path.read_text())
    patients = json.loads(patients_path.read_text())
    seeds = json.loads(seeds_path.read_text())
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for result in AS_A_RESULT_IS_READ:
        if result.cohort == cohort and result.mrn in emr:
            tally("a result answered against the record that acts on it",
                  the_result_settled(emr[result.mrn], result))
    for indication in AS_AN_INDICATION_READS:
        if indication.cohort == cohort and indication.mrn in emr:
            tally("a panel asking a question its record cannot ask",
                  the_indication_settled(emr[indication.mrn], indication))
    for order in AS_THE_ORDER_READS:
        if order.cohort == cohort and order.mrn in emr:
            tally("an order on another drug's route and unit",
                  the_order_settled(emr[order.mrn], order))
    for passage in AS_THE_PASSAGE_READS:
        if passage.cohort == cohort and passage.mrn in emr:
            tally("a passage its own record denies",
                  the_passage_of_the_note_settled(emr[passage.mrn], passage))
    for highlight in AS_A_HIGHLIGHT_READS:
        if highlight.cohort == cohort and highlight.mrn in by_mrn:
            tally("a planned highlight quoting the result that moved",
                  the_highlight_settled(by_mrn[highlight.mrn], highlight))
    for summary in AS_A_SUMMARY_READS:
        if summary.cohort != cohort:
            continue
        if summary.mrn in by_mrn:
            tally("a planned summary the chart dates differently",
                  the_summary_settled(by_mrn[summary.mrn], summary))
        if summary.mrn in seeds:
            tally("a brief quoting that summary",
                  the_quotations_settled(seeds[summary.mrn], summary))

    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
        write(patients_path, patients)
        write(seeds_path, seeds)
    return counted


def main() -> None:
    """Let a result be the answer the record around it acts on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
