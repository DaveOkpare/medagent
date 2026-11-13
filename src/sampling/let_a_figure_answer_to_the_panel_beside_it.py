"""Let a figure, a denial and an order answer to the record beside them.

Round thirty-four's second and third tiers, each confirmed against the rest of its own record.

**A high-density lipoprotein called low.** EV000223's seventeenth visit writes "HDL 2.0 mmol/L" with
a down arrow, and two earlier visits call her HDL low in as many words. Two millimoles is not low,
and the panel's own arithmetic settles it: the non-HDL cholesterol it reports, 6.4 mmol/L, is the
total of 7.2 less 0.8, not less 2.0. So the figure is 0.8, flagged as the abnormal value it is, and
the prose follows -- along with an LDL the same sentence writes as 5.2 where its panel says 5.5, and
the plan's own lab highlight, which lists the panel it expected and would otherwise be left quoting
a figure the record no longer holds.

**A creatinine that rose and fell without moving.** PT000858's nephrotic admission reports five
days of renal function, and all five panels hold a creatinine of 150 µmol/L and a filtration of 58.
The narrative has it "otherwise normal" on day one, "rose to 150" on day two, "fell to 150" on day
three and "within normal range" on day five. A hundred and fifty is none of those things, and the
sodium it calls 130 is 133 in the panel beside it.

**An injury blamed on a drug started after it.** PT000031's hypertensive emergency records an acute
kidney injury in the assessment that admitted her, with a creatinine of 1.6 mg/dL, and her daily
notes start hydrochlorothiazide on the second morning and blame the injury on diuretic therapy on
the third. The hypertension is the cause the admission already names.

**An improvement between one figure and itself.** PT000298's hepatitis C admission reports the
international normalised ratio "improved from 1.4 to 1.4". Her panels run 1.4, 1.4, 1.3, 1.5 and
1.2, so the course ends at the only one of them inside its own range.

**Two denials the record answers.** PT000268's sixth visit treats a pyelonephritis and denies any
known kidney stone; her first visit is a ureteric calculus with renal colic. PT000242's fifteenth
visit is his third pancreatitis and denies prior similar episodes. PT000143's seventeenth is a
routine kidney review two days after an anuric injury and ten days after a pyelonephritis, and
denies recent infections and any new over-the-counter medication -- the diclofenac that caused the
injury being exactly that.

**A fluid bolus written three ways.** PT000788's cholera resuscitation orders 30 mL/kg over the
first half hour and then 70 over two and a half, which is the protocol. Its reason line says 60 for
the first, and its daily notes call it 660 mL, which is 9.8 mL/kg of a body weighing 67.6.

**A baseline the record never held.** EV000065's twenty-third visit reports a known baseline
cognitive impairment, acutely worse. Nothing in his record mentions his cognition at any other
visit, and the brief built from this one reads the deterioration as new, which is what the record
supports.

**Three details each contradicted once.** PT001003's trypanosomiasis admission says the oral agents
are held while oral intake is uncertain, and orders metformin indefinitely beside the melarsoprol;
the drug is withdrawn and the sentence names the agent it means, leaving the lisinopril and the
atorvastatin that are not glucose-lowering. PT001449's first visit calls a man of thirty-three a
secondary school student against a header that has him trading in the market. PT000389's
twenty-third has a woman of thirty-five assisted by adult children, twenty-two months after the
delivery her own chart records.

**A market day six days after a leg was lost.** PT000418's fourth visit is a malaria the day before
the fifth, which presents an amputation stump from a landmine blast a week earlier. The fever and
the body aches stand; the long day at the livestock market does not.

**Six haemoglobins of twelve grams in two sickling records.** PT000418's and EV000126's
narratives report haemoglobins of 12.0, 12.5, 12.4 and 12.2 g/dL. Neither record's panels hold
anything of the kind: the Full Blood Counts beside those very sentences report 9.1, 9.9, 9.4, 9.2,
9.4 and 8.4, and EV000126's sixteenth visit describes her sickling disease at 6.9. The panel is the
measurement and the narrative is the restatement, so each figure comes to the panel its own sentence
is reporting -- and one "rising haemoglobin" that was falling loses the word with it.

**Seven more stated weight changes**, measured against the chart's own change across the window each
sentence names rather than against the previous visit alone. PT000171's assessment is the plainest:
"unexplained weight gain of approximately 7 kg in six weeks" in a record whose ten weighings span
one kilogram, and whose own subjective three lines earlier reports 79 kg, up from 78.5. PT000146's
twentieth visit reads "down from 105 kg previously" where the visit before it weighed 84.

Usage:
    python src/sampling/let_a_figure_answer_to_the_panel_beside_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "
A_NON_BREAKING_HYPHEN = "‑"


class AsAPassageIsSettled(NamedTuple):
    """One passage stating a figure, a denial or a detail the record beside it contradicts."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_PASSAGE_IS_SETTLED: Dict[str, Tuple[AsAPassageIsSettled, ...]] = {
    "train": (
        AsAPassageIsSettled(
            "PT000858", 1, "hospital_course_narrative",
            "mild hyponatraemia (Na 130 mmol/L) with otherwise normal renal function "
            "(Cr 150 µmol/L, K+ 4.5 mmol/L)",
            "mild hyponatraemia (Na 133 mmol/L) with a raised creatinine "
            "(Cr 150 µmol/L, eGFR 58 mL/min/1.73 m², K+ 4.5 mmol/L)"),
        AsAPassageIsSettled("PT000858", 1, "hospital_course_narrative",
                            "Creatinine rose to 150 µmol/L",
                            "Creatinine held at 150 µmol/L"),
        AsAPassageIsSettled("PT000858", 1, "hospital_course_narrative",
                            "Sodium improved to 133 mmol/L", "Sodium unchanged at 133 mmol/L"),
        AsAPassageIsSettled("PT000858", 1, "hospital_course_narrative",
                            "creatinine fell to 150 µmol/L",
                            "creatinine unchanged at 150 µmol/L"),
        AsAPassageIsSettled("PT000858", 1, "hospital_course_narrative",
                            "electrolytes within normal range (Cr 150 µmol/L",
                            "electrolytes stable with the creatinine still raised "
                            "(Cr 150 µmol/L"),
        AsAPassageIsSettled("PT000031", 19, "daily_notes",
                            "Acute kidney injury secondary to hypertension and diuretic therapy",
                            "Acute kidney injury secondary to severe hypertension"),
        AsAPassageIsSettled(
            "PT000031", 19, "assessment",
            "Acute kidney injury likely prerenal from severe hypertension and diuretic use",
            "Acute kidney injury likely prerenal from severe hypertension"),
        AsAPassageIsSettled("PT000298", 9, "hospital_course_narrative",
                            "INR improved from 1.4 to 1.4", "INR improved from 1.4 to 1.2"),
        AsAPassageIsSettled(
            "PT000268", 6, "subjective",
            "She denies any known kidney stones, recent travel, or pregnancy and reports no "
            "prior similar episodes in the recent past.",
            "She denies recent travel or pregnancy and reports no prior episode of "
            "pyelonephritis, though her first visit here was for a ureteric stone."),
        AsAPassageIsSettled("PT000242", 15, "subjective",
                            "He denies fever, recent medication changes, or prior similar "
                            "episodes.",
                            "He denies fever or recent medication changes."),
        AsAPassageIsSettled(
            "PT000143", 17, "subjective",
            "denies chest pain, dyspnea, cough, fever, dysuria or recent infections.",
            "denies chest pain, dyspnea, cough, fever or dysuria since the pyelonephritis "
            "treated ten days ago."),
        AsAPassageIsSettled(
            "PT000143", 17, "subjective",
            f"No new over{A_NON_BREAKING_HYPHEN}the{A_NON_BREAKING_HYPHEN}counter or herbal "
            f"medications have been started.",
            f"No further over{A_NON_BREAKING_HYPHEN}the{A_NON_BREAKING_HYPHEN}counter "
            f"medication has been taken since the diclofenac was stopped."),
        AsAPassageIsSettled("PT000788", 1, "reason",
                            f"Ringer's lactate 60{BETWEEN_A_FIGURE_AND_ITS_UNIT}mL/kg bolus",
                            f"Ringer's lactate 30{BETWEEN_A_FIGURE_AND_ITS_UNIT}mL/kg bolus"),
        AsAPassageIsSettled(
            "PT000788", 1, "daily_notes",
            f"Ringer's lactate bolus 660{BETWEEN_A_FIGURE_AND_ITS_UNIT}mL given",
            f"Ringer's lactate bolus 2{BETWEEN_A_FIGURE_AND_ITS_UNIT}030"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}mL given"),
        AsAPassageIsSettled("PT001003", 1, "subjective",
                            "The oral agents are held while oral intake is uncertain",
                            "The oral hypoglycaemic agent is held while oral intake is uncertain"),
        AsAPassageIsSettled("PT001449", 1, "subjective",
                            "a 33-year-old secondary school student",
                            "a 33-year-old market trader"),
        AsAPassageIsSettled("PT000389", 23, "subjective",
                            "her husband and adult children have been assisting",
                            "her husband and her mother have been assisting"),
        AsAPassageIsSettled(
            "PT000418", 4, "subjective",
            "generalized body aches after a long day at the livestock market",
            "generalized body aches, with poor rest at home since his amputation"),
        AsAPassageIsSettled("PT000146", 20, "objective",
                            f"(down from 105{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg previously)",
                            f"(up from 84{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg previously)"),
        # Seven weight changes read against the window each sentence names. Where the chart
        # holds a weighing inside that window and it moved by under a kilogram, the claim says
        # so rather than naming a smaller figure the record cannot support either.
        AsAPassageIsSettled("PT000085", 20, "subjective",
                            "she has lost approximately five kilograms",
                            "she has lost approximately two kilograms"),
        AsAPassageIsSettled(
            "PT000231", 12, "subjective",
            f"reporting an unintentional loss of approximately 4"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg over the past two months",
            "reporting that his weight has been steady over the past two months"),
        AsAPassageIsSettled(
            "PT000265", 10, "subjective",
            f"an unintentional weight loss of approximately 5"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last clinic visit",
            "no weight loss since his last clinic visit"),
        AsAPassageIsSettled(
            "PT000266", 5, "subjective",
            f"reports an unintentional loss of approximately 4"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg over the preceding two months",
            "reports no weight loss over the preceding two months"),
        AsAPassageIsSettled("PT000288", 11, "subjective",
                            f"She reports a weight gain of approximately 2"
                            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg.",
                            "She reports that her weight is unchanged."),
        AsAPassageIsSettled("PT000171", 11, "assessment",
                            "Unexplained weight gain of approximately 7 kg in six weeks.",
                            "Weight stable at 79 kg, half a kilogram above the previous "
                            "reading."),
        # His haemoglobin is written into two narratives as twelve grams, which no panel of his
        # record reports: his sickling disease runs him at nine, and the Full Blood Counts beside
        # these very sentences say 9.1, 9.9, 9.4 and 9.2. The panels are the measurement.
        AsAPassageIsSettled(
            "PT000418", 6, "hospital_course_narrative",
            f"stable haemoglobin (12.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL)",
            f"stable haemoglobin (9.1{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL)"),
        AsAPassageIsSettled(
            "PT000418", 6, "hospital_course_narrative",
            f"a modest rise in haemoglobin (12.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL)",
            f"a modest rise in haemoglobin (9.9{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL)"),
        AsAPassageIsSettled("PT000418", 9, "hospital_course_narrative",
                            f"Hb 12.5{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
                            f"Hb 9.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
        AsAPassageIsSettled(
            "PT000418", 9, "hospital_course_narrative",
            f"demonstrated rising haemoglobin to 12.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
            f"demonstrated a haemoglobin of 9.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
    ),
    "eval": (
        AsAPassageIsSettled("EV000223", 17, "objective",
                            "HDL 2.0 mmol/L ↓", "HDL 0.8 mmol/L ↓"),
        AsAPassageIsSettled("EV000223", 17, "objective",
                            "LDL 5.2 mmol/L ↑", "LDL 5.5 mmol/L ↑"),
        AsAPassageIsSettled(
            "EV000065", 23, "subjective",
            "He has a known baseline cognitive impairment but the family notes a clear acute "
            "deterioration.",
            "The family notes a clear acute deterioration in his thinking."),
        AsAPassageIsSettled(
            "EV000065", 23, "objective",
            "disoriented to time, consistent with his known cognitive impairment but acutely "
            "worse",
            "disoriented to time, which the family reports is new"),
        AsAPassageIsSettled(
            "EV000191", 6, "subjective",
            f"Patient reports unintentional weight loss of approximately 4"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg over the past 6"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}weeks.",
            f"Patient reports that his weight has been steady over the past 6"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}weeks."),
        # The same figure in the same place, against admission panels of 9.4 and 8.4, in a woman
        # whose sickling disease her sixteenth visit describes at 6.9.
        AsAPassageIsSettled("EV000126", 14, "hospital_course_narrative",
                            f"a haemoglobin of 12.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
                            f"a haemoglobin of 9.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
        AsAPassageIsSettled("EV000126", 15, "hospital_course_narrative",
                            f"haemoglobin 12.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL",
                            f"haemoglobin 8.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}g/dL"),
    ),
}


class AsAMetricIsSettled(NamedTuple):
    """One laboratory figure the panel around it contradicts."""

    mrn: str
    at: int
    panel: str
    metric: str
    was: str
    instead: str
    abnormal: bool


AS_A_METRIC_IS_SETTLED: Dict[str, Tuple[AsAMetricIsSettled, ...]] = {
    "train": (),
    # The non-HDL cholesterol this panel reports is 7.2 less 0.8, so 0.8 is the figure the
    # panel was built from, and it sits below the reference range it is given.
    "eval": (AsAMetricIsSettled("EV000223", 17, "Fasting Lipid Profile", "HDL cholesterol",
                                "2.0 mmol/L", "0.8 mmol/L", True),),
}


class AsAHighlightIsSettled(NamedTuple):
    """One plan highlight restating a laboratory figure that has moved."""

    mrn: str
    at: int
    was: str
    instead: str


# The plan lists the panel it expected the visit to report, so a figure that moves in the panel
# moves here too, or the plan is left asserting what the record no longer holds.
AS_A_HIGHLIGHT_IS_SETTLED: Dict[str, Tuple[AsAHighlightIsSettled, ...]] = {
    "train": (),
    "eval": (AsAHighlightIsSettled("EV000223", 17, "HDL cholesterol 2.0 mmol/L",
                                   "HDL cholesterol 0.8 mmol/L"),),
}


class AsAnOrderIsWithdrawn(NamedTuple):
    """One drug the visit's own note says is being held."""

    mrn: str
    at: int
    drug: str


AS_AN_ORDER_IS_WITHDRAWN: Dict[str, Tuple[AsAnOrderIsWithdrawn, ...]] = {
    "train": (AsAnOrderIsWithdrawn("PT001003", 1, "metformin"),),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of a chart carrying one event index."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AsAPassageIsSettled) -> bool:
    """Write one passage to what the record beside it says, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def measured(event: Dict[str, Any], row: AsAMetricIsSettled) -> bool:
    """Write one laboratory figure to the one its own panel was built from, in place.

    Args:
        event: The visit whose panels are rewritten in place.
        row: The panel, the metric and the two readings of the figure.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If no panel of the visit reports that metric at the old figure.
    """
    for panel in event.get("lab_results") or ():
        if panel.get("panel_name") != row.panel:
            continue
        for metric in panel.get("metrics") or ():
            if metric.get("name") != row.metric:
                continue
            if metric.get("observed_value") == row.instead:
                return False
            if metric.get("observed_value") != row.was:
                continue
            metric["observed_value"] = row.instead
            metric["is_abnormal"] = row.abnormal
            return True
    msg = f"{row.mrn} visit {row.at} reports no {row.metric} of {row.was} in {row.panel}"
    raise ValueError(msg)


def withdrawn(event: Dict[str, Any], row: AsAnOrderIsWithdrawn) -> bool:
    """Take one drug out of a visit's orders, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The drug to withdraw.

    Returns:
        Whether it was withdrawn, which is `False` once the visit no longer orders it.
    """
    orders = event.get("medications") or []
    kept = [one for one in orders
            if row.drug not in str(one.get("drug_name") or "").lower()]
    if len(kept) == len(orders):
        return False
    event["medications"] = kept
    return True


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """The plan item of a record describing one event index."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def highlighted(item: Dict[str, Any], row: AsAHighlightIsSettled) -> bool:
    """Write one plan highlight to the figure its panel now reports, in place.

    Args:
        item: The plan item whose highlights are rewritten in place.
        row: The two readings of the figure.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.
    """
    moved = False
    for key, written in (item.get("key_highlights") or {}).items():
        for position, one in enumerate(written or []):
            if row.was in str(one):
                written[position] = str(one).replace(row.was, row.instead)
                moved = True
    return moved


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's figures, denials and orders answer to the records beside them.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {one["mrn_no"]: one for one in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    counted = {
        "a passage the record beside it denies":
            sum(settled(visit_of(row.mrn, row.at), row)
                for row in AS_A_PASSAGE_IS_SETTLED[cohort]),
        "a figure its own panel contradicts":
            sum(measured(visit_of(row.mrn, row.at), row)
                for row in AS_A_METRIC_IS_SETTLED[cohort]),
        "a drug the note says is held":
            sum(withdrawn(visit_of(row.mrn, row.at), row)
                for row in AS_AN_ORDER_IS_WITHDRAWN[cohort]),
        "a plan still highlighting the old figure":
            sum(highlighted(the_plan_item_at(by_record.get(row.mrn) or {}, row.at) or {}, row)
                for row in AS_A_HIGHLIGHT_IS_SETTLED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return written


def main() -> None:
    """Let every figure, denial and order answer to the record beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
