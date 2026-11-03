"""Let PT000465's neuropathy be the one her record registers.

Grace's problem list holds "Peripheral neuropathy, non-diabetic". Her chart diagnoses it that way
at the first visit three years back, and again at the two most recent neuropathy visits, where it
is coded G62.9 and the assessment reads "glycaemia, HIV status and thyroid function are within
normal limits" with a vitamin B12 of 157 to account for the symptoms. Three visits in the middle of
the record diagnose diabetic peripheral neuropathy instead, coded E11.4, order metformin and argue
from a random glucose of 19.6 mmol/L and an HbA1c of 9.8 per cent.

Nothing in the record makes her diabetic apart from those three visits. Five glucose measurements
taken outside them are normal -- 5.4 at the first visit, a fasting 88 mg/dL and a random 5.4 at the
two visits that follow the diabetic run, 5.1 a month later and 92 mg/dL on the last day of the
record -- and two of those sit in the same visits as a duplicate glucose panel reporting 13.8
mmol/L and an HbA1c of 8.6, so those two visits contradict themselves. A patient on metformin with
an HbA1c of 8.6 does not have a fasting glucose of 88 mg/dL in the same consultation.

So the diabetes is what moves, and the corpus has settled this exact conflict once before:
PT000297's visit twelve diagnosed diabetic peripheral neuropathy in a record registering the
non-diabetic kind, and `let_a_visit_agree_with_the_record_around_it` renamed the diagnosis,
brought its random glucose and HbA1c back inside the band and took the metformin off the visit.
The alternative -- registering the diabetes instead -- would mean contradicting five normal
glucoses and a stated assessment, and adding a condition reaches the symptom burden, the complexity
tier, the difficulty score and the diversity draw, all of which are derived from the problem list.

The name is quoted in both of its cases. Sentence case is what a diagnosis, a planned summary and a
diagnosis highlight use; title case is what `linked_condition`, a segment's
`specific_condition_name` and a brief's list of sibling topics use. Two segments are titled with the
diabetic name and a third quotes the diabetic summary under the right title. One segment is left
exactly as it is: "Blood glucose screening for diabetes risk" is a question anybody may ask, and
asking it asserts nothing about the asker.

The replacement figures are the record's own wherever it has them. The two self-contradicting visits
take the normal glucose their own other panel reports, and the three diabetic visits take values
inside the range the rest of the chart measures, varied rather than repeated so the series does not
read as one draw copied three times.

Usage:
    python src/sampling/let_a_neuropathy_be_the_one_the_record_registers.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
WHOSE_RECORD_IT_IS = "PT000465"
VISITS_DIAGNOSING_THE_DIABETIC_KIND = 3
VISITS_CONTRADICTING_THEMSELVES = 2
GLUCOSE_MEASUREMENTS_OUTSIDE_THE_RUN_THAT_ARE_NORMAL = 5

AS_THE_RECORD_REGISTERS_IT = "Peripheral neuropathy, non-diabetic"
AS_A_DIAGNOSIS_NAMES_IT = "Peripheral sensory neuropathy, non-diabetic"
THE_CODE_THE_RECORD_USES = "G62.9"
THE_CODE_THE_DIABETIC_RUN_USES = "E11.4"
THE_DRUG_NO_LONGER_INDICATED = "metformin"

# Both cases the name is written in, longest first so neither replacement eats the other.
AS_THE_NAME_IS_WRITTEN: Tuple[Tuple[str, str], ...] = (
    ("Diabetic peripheral neuropathy", AS_A_DIAGNOSIS_NAMES_IT),
    ("Diabetic Peripheral Neuropathy", AS_THE_RECORD_REGISTERS_IT),
)

# The clause the planned summaries carry instead of a glycaemic one. The record's own non-diabetic
# summaries say "B12 replacement, alcohol reduction counselling", which these three cannot use: at
# all three the B12 is normal, so what they did was exclude the causes rather than treat one.
AS_THE_SUMMARY_PLANS_IT: Tuple[Tuple[str, str], ...] = (
    ("tighter glycaemic control", "hyperglycaemia and B12 deficiency excluded"),
)


class AsAResultIsRead(NamedTuple):
    """One glucose or HbA1c, and the reading the rest of the chart supports."""

    at: int
    metric: str
    was: str
    instead: str


# E12 and E13 take the normal figure their own other panel reports -- a fasting 88 mg/dL is
# 4.9 mmol/L, and E13's indicated random glucose is 5.4. The three diabetic visits take values
# inside the 5.1-5.4 the rest of the chart measures, and an HbA1c normal for them.
AS_A_RESULT_IS_READ: Tuple[AsAResultIsRead, ...] = (
    AsAResultIsRead(7, "Random glucose", "19.4 mmol/L", "5.4 mmol/L"),
    AsAResultIsRead(7, "HbA1c", "9.5 %", "5.4 %"),
    AsAResultIsRead(8, "Random glucose", "19.6 mmol/L", "5.2 mmol/L"),
    AsAResultIsRead(8, "HbA1c", "8.5 %", "5.5 %"),
    AsAResultIsRead(9, "Random glucose", "19.6 mmol/L", "5.3 mmol/L"),
    AsAResultIsRead(9, "HbA1c", "9.8 %", "5.6 %"),
    AsAResultIsRead(12, "Random glucose", "13.8 mmol/L", "4.9 mmol/L"),
    AsAResultIsRead(12, "HbA1c", "8.6 %", "5.3 %"),
    AsAResultIsRead(13, "Random glucose", "13.8 mmol/L", "5.4 mmol/L"),
    AsAResultIsRead(13, "HbA1c", "8.6 %", "5.5 %"),
)

THE_PANEL_THE_RESULTS_SIT_IN = "Blood Glucose and HbA1c"


class AsAnIndicationReads(NamedTuple):
    """One panel's indication, and the question the visit is actually asking."""

    at: int
    panel: str
    was: str
    instead: str


AS_AN_INDICATION_READS: Tuple[AsAnIndicationReads, ...] = (
    AsAnIndicationReads(
        7, THE_PANEL_THE_RESULTS_SIT_IN,
        "Assess current glycaemic control and guide management of diabetic peripheral neuropathy.",
        "Exclude hyperglycaemia as a cause of the neuropathy."),
    AsAnIndicationReads(
        7, "Vitamin B12",
        "Exclude vitamin B12 deficiency as a contributory cause of neuropathy, especially in the "
        "context of long‑term metformin use.",
        "Exclude vitamin B12 deficiency as a contributory cause of neuropathy."),
    AsAnIndicationReads(
        7, "Electrolytes and Renal Function",
        "Baseline renal function assessment prior to continuation of metformin therapy.",
        "Exclude renal impairment as a contributory cause of neuropathy."),
    AsAnIndicationReads(
        8, THE_PANEL_THE_RESULTS_SIT_IN,
        "Assess glycaemic control in view of neuropathic symptoms.",
        "Exclude hyperglycaemia as a cause of the neuropathic symptoms."),
    AsAnIndicationReads(
        9, THE_PANEL_THE_RESULTS_SIT_IN,
        "Evaluation of glycaemic control in known diabetic peripheral neuropathy",
        "Exclude hyperglycaemia as a cause of the neuropathy"),
    AsAnIndicationReads(
        9, "Electrolytes and Renal Function",
        "Baseline renal function and electrolytes prior to continuation of metformin therapy",
        "Exclude renal impairment as a contributory cause of neuropathy"),
)


class AsThePassageReads(NamedTuple):
    """One passage of a note, and the reading the rest of the chart supports."""

    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        7, "subjective",
        "she has been taking her prescribed metformin and amitriptyline as instructed",
        "she has been taking her prescribed amitriptyline as instructed"),
    AsThePassageReads(
        7, "assessment",
        "2. Glycaemic control suboptimal (random glucose 19.4\u202fmmol/L, HbA1c 9.5\u202f%).",
        "2. No hyperglycaemia to account for it (random glucose 5.4\u202fmmol/L, HbA1c 5.4\u202f%)."),
    AsThePassageReads(
        7, "plan",
        "1. Continue current pharmacotherapy: amitriptyline 10\u202fmg PO nightly, titrate to 25\u202fmg "
        "over 4\u202fweeks for neuropathic pain; metformin 1000\u202fmg PO twice daily, long‑term. "
        "2. Reinforce tight glycaemic control – dietary review, consider dose optimisation of "
        "metformin if tolerated.",
        "1. Continue current pharmacotherapy: amitriptyline 10\u202fmg PO nightly, titrate to 25\u202fmg "
        "over 4\u202fweeks for neuropathic pain. 2. Keep looking for a cause – repeat the vitamin "
        "B12 in 3 months and ask again about alcohol intake."),
    AsThePassageReads(
        8, "objective",
        "a random glucose of 19.6\u202fmmol/L (high), HbA1c 8.5\u202f% (high)",
        "a random glucose of 5.2\u202fmmol/L (normal), HbA1c 5.5\u202f% (normal)"),
    AsThePassageReads(
        8, "assessment",
        "Grace has moderate diabetic peripheral neuropathy (ICD‑10 E11.4) consistent with "
        "symmetric, length‑dependent involvement secondary to chronic hyperglycaemia, as "
        "evidenced by elevated random glucose and HbA1c. There is no laboratory evidence of "
        "vitamin B12 deficiency or renal impairment that would explain the neuropathy.",
        "Grace has moderate peripheral sensory neuropathy, non‑diabetic (ICD‑10 G62.9), "
        "symmetric and length‑dependent. Her random glucose and HbA1c are both normal, and "
        "there is no laboratory evidence of vitamin B12 deficiency or renal impairment either, so "
        "no cause has yet been found."),
    AsThePassageReads(
        8, "plan",
        "and maintain metformin 1000\u202fmg orally twice daily for long‑term glycaemic control. "
        "Intensify diabetes management through reinforced dietary modification, regular aerobic "
        "activity and strict adherence to metformin; a referral to diabetes education services "
        "will be arranged if needed.",
        "and encourage regular aerobic activity and a balanced diet while the search for a cause "
        "continues."),
    AsThePassageReads(
        8, "plan",
        "with repeat HbA1c to be performed in three months",
        "with the vitamin B12 to be repeated in three months"),
    AsThePassageReads(
        9, "subjective",
        "She confirms taking metformin twice daily and amitriptyline each morning as prescribed",
        "She confirms taking amitriptyline each morning as prescribed"),
    AsThePassageReads(
        9, "objective",
        "Random glucose 19.6 mmol/L (3.9‑7.8) – high; HbA1c 9.8 % (<6.5) – high;",
        "Random glucose 5.3 mmol/L (3.9‑7.8) – normal; HbA1c 5.6 % (<6.5) – normal;"),
    AsThePassageReads(
        9, "assessment",
        "Diabetic peripheral neuropathy, moderate severity, with inadequate glycaemic control as "
        "evidenced by elevated random glucose and HbA1c. No evidence of vitamin B12 deficiency or "
        "renal impairment.",
        "Peripheral sensory neuropathy, non‑diabetic, moderate severity. Random glucose and "
        "HbA1c are both normal, and there is no evidence of vitamin B12 deficiency or renal "
        "impairment, so the cause remains unidentified."),
    AsThePassageReads(
        9, "plan",
        "2. Metformin 1000 mg oral twice daily, long‑term.\n"
        "3. Reinforce strict glycaemic control: advise regular home glucose monitoring, dietary "
        "counselling and consider adding a second‑line glucose‑lowering agent if HbA1c "
        "remains >7\u202f% at next review.",
        "2. Repeat the vitamin B12 at the next review and ask again about alcohol intake.\n"
        "3. No glucose‑lowering treatment is indicated: her random glucose and HbA1c are "
        "both normal."),
    AsThePassageReads(
        9, "plan",
        "or sooner if pain worsens, new ulcer develops, or glycaemic targets are not met.",
        "or sooner if pain worsens or a new ulcer develops."),
)


class AsAHighlightReads(NamedTuple):
    """One line of one planned visit's highlights, and what the visit now holds."""

    at: int
    kind: str
    was: str
    instead: Optional[str]


# What the corpus writes for a panel with nothing abnormal in it, as this record's own sibling
# highlights already do for the vitamin B12 and the renal panel.
AS_A_NORMAL_PANEL_IS_HIGHLIGHTED = f"{THE_PANEL_THE_RESULTS_SIT_IN}: within normal limits"
AS_A_HIGHLIGHT_READS: Tuple[AsAHighlightReads, ...] = (
    AsAHighlightReads(7, "lab_highlights",
                      f"{THE_PANEL_THE_RESULTS_SIT_IN}: Random glucose 19.4 mmol/L, HbA1c 9.5 %",
                      AS_A_NORMAL_PANEL_IS_HIGHLIGHTED),
    AsAHighlightReads(8, "lab_highlights",
                      f"{THE_PANEL_THE_RESULTS_SIT_IN}: Random glucose 19.6 mmol/L, HbA1c 8.5 %",
                      AS_A_NORMAL_PANEL_IS_HIGHLIGHTED),
    AsAHighlightReads(9, "lab_highlights",
                      f"{THE_PANEL_THE_RESULTS_SIT_IN}: Random glucose 19.6 mmol/L, HbA1c 9.8 %",
                      AS_A_NORMAL_PANEL_IS_HIGHLIGHTED),
    AsAHighlightReads(7, "medication_highlights", "metformin 1000 mg twice daily", None),
    AsAHighlightReads(8, "medication_highlights", "metformin 1000 mg twice daily", None),
    AsAHighlightReads(9, "medication_highlights", "metformin 1000 mg twice daily", None),
)

VISITS_WHOSE_ORDER_IS_WITHDRAWN: Tuple[int, ...] = (7, 8, 9)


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


def the_code_settled(encounters: Sequence[Dict[str, Any]]) -> int:
    """Let every diagnosis of the diabetic kind carry the code the record uses.

    The name itself is moved by the substitution over the whole record, so only the code is
    settled here, against the name the substitution has already written.

    Args:
        encounters: The record's whole chart, edited in place.

    Returns:
        The number of codes moved.
    """
    moved = 0
    named = {AS_A_DIAGNOSIS_NAMES_IT, AS_THE_NAME_IS_WRITTEN[0][0]}
    for encounter in encounters:
        for diagnosis in encounter["metadata"].get("diagnoses") or []:
            if diagnosis.get("name") not in named:
                continue
            if diagnosis.get("icd10_code") == THE_CODE_THE_DIABETIC_RUN_USES:
                diagnosis["icd10_code"] = THE_CODE_THE_RECORD_USES
                moved += 1
    return moved


def the_order_withdrawn(encounters: Sequence[Dict[str, Any]], at: int) -> int:
    """Take the glucose-lowering order off one visit that no longer treats diabetes.

    Args:
        encounters: The record's whole chart, edited in place.
        at: The visit's `event_index`.

    Returns:
        The number of orders withdrawn.
    """
    visit = _the_visit(encounters, at)
    if visit is None:
        return 0
    kept = [order for order in visit.get("medications") or []
            if THE_DRUG_NO_LONGER_INDICATED not in (order.get("drug_name") or "").lower()]
    withdrawn = len(visit.get("medications") or []) - len(kept)
    if withdrawn:
        visit["medications"] = kept
    return withdrawn


def the_result_settled(encounters: Sequence[Dict[str, Any]], row: AsAResultIsRead) -> int:
    """Let one glucose or HbA1c read what the rest of the chart measures.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the metric and the two readings.

    Returns:
        1 if the result moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        return 0
    for panel in visit.get("lab_results") or []:
        if panel.get("panel_name") != THE_PANEL_THE_RESULTS_SIT_IN:
            continue
        for metric in panel.get("metrics") or []:
            if metric.get("name") != row.metric:
                continue
            if metric.get("observed_value") == row.instead:
                return 0
            if metric.get("observed_value") != row.was:
                return 0
            metric["observed_value"] = row.instead
            metric["is_abnormal"] = False
            return 1
    return 0


def the_indication_settled(encounters: Sequence[Dict[str, Any]], row: AsAnIndicationReads) -> int:
    """Let one panel ask the question its visit is actually asking.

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


def the_passage_of_the_note_settled(encounters: Sequence[Dict[str, Any]],
                                    row: AsThePassageReads) -> int:
    """Let one field of one note read what the rest of the chart supports.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the two readings.

    Returns:
        1 if the passage moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    if visit is None:
        msg = f"{WHOSE_RECORD_IT_IS} has no visit {row.at}"
        raise ValueError(msg)
    body = (visit.get("note") or {}).get("note")
    if not isinstance(body, dict) or not isinstance(body.get(row.field), str):
        msg = f"{WHOSE_RECORD_IT_IS} visit {row.at} has no {row.field!r} to settle"
        raise ValueError(msg)
    written = body[row.field]
    if row.instead in written:
        return 0
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        msg = (f"{WHOSE_RECORD_IT_IS} visit {row.at} {row.field!r} holds neither reading of "
               f"{row.was[:60]!r}")
        raise ValueError(msg)
    body[row.field] = settled
    return 1


def the_highlight_settled(patient: Dict[str, Any], row: AsAHighlightReads) -> int:
    """Let one planned visit's highlights name what that visit now holds.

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
        if row.instead is None:
            lines.remove(row.was)
        else:
            lines[lines.index(row.was)] = row.instead
        return 1
    return 0


def every_string_of(payload: Any, substitutions: Sequence[Tuple[str, str]]) -> int:
    """Rewrite every string under one record, in place, through a list of substitutions.

    A name the record quotes in six kinds of field is moved by substitution rather than by a row
    per field, because the fields are not the cost -- what is derived from the name is.

    Args:
        payload: Any part of one patient's subtree, edited in place.
        substitutions: Pairs of the passage as written and what it should read.

    Returns:
        The number of strings rewritten.
    """
    rewritten = 0
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, str):
                settled = value
                for was, instead in substitutions:
                    settled = settled.replace(was, instead)
                if settled != value:
                    payload[key] = settled
                    rewritten += 1
            else:
                rewritten += every_string_of(value, substitutions)
    elif isinstance(payload, list):
        for position, value in enumerate(payload):
            if isinstance(value, str):
                settled = value
                for was, instead in substitutions:
                    settled = settled.replace(was, instead)
                if settled != value:
                    payload[position] = settled
                    rewritten += 1
            else:
                rewritten += every_string_of(value, substitutions)
    return rewritten


def _run(dry_run: bool) -> Dict[str, int]:
    """Let the one record's neuropathy be the one its problem list registers.

    Args:
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path, patients_path, seeds_path = (DATA_DIR / "emr.json", DATA_DIR / "patients.json",
                                           DATA_DIR / "session_seeds.json")
    emr = json.loads(emr_path.read_text())
    patients = json.loads(patients_path.read_text())
    seeds = json.loads(seeds_path.read_text())
    encounters = emr[WHOSE_RECORD_IT_IS]
    patient = next(one for one in patients if one["mrn_no"] == WHOSE_RECORD_IT_IS)
    seed = seeds.get(WHOSE_RECORD_IT_IS) or {}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    # The passages, results and highlights are settled first, because several of them quote the
    # name the substitution below rewrites and would no longer find their own anchor after it.
    for passage in AS_THE_PASSAGE_READS:
        tally("a passage arguing from the figures that moved",
              the_passage_of_the_note_settled(encounters, passage))
    for result in AS_A_RESULT_IS_READ:
        tally("a glucose or HbA1c the rest of the chart denies",
              the_result_settled(encounters, result))
    for indication in AS_AN_INDICATION_READS:
        tally("a panel asking after a disease the record does not hold",
              the_indication_settled(encounters, indication))
    for at in VISITS_WHOSE_ORDER_IS_WITHDRAWN:
        tally("a glucose-lowering order no longer indicated", the_order_withdrawn(encounters, at))
    for highlight in AS_A_HIGHLIGHT_READS:
        tally("a highlight naming what the visit no longer holds",
              the_highlight_settled(patient, highlight))
    tally("a diagnosis still coded as the diabetic kind", the_code_settled(encounters))
    substitutions = AS_THE_NAME_IS_WRITTEN + AS_THE_SUMMARY_PLANS_IT
    for where, payload in (("the chart", encounters), ("the planned timeline", patient),
                           ("the conversations", seed)):
        tally(f"a name or a plan quoted in {where}", every_string_of(payload, substitutions))

    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
        write(patients_path, patients)
        write(seeds_path, seeds)
    return counted


def main() -> None:
    """Let a neuropathy be the one the record registers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
