"""Let a child's growth record say what the chart beside it measured.

Two detectors, run over every patient the profiles give an age under eighteen, name the two shapes
this fault takes.

**A claim the chart refutes.** Among the infants whose profile states an age as a fraction of a
year -- the only ones whose age at a visit can be derived from the offsets with confidence -- four
notes say a weight is "below the 3rd centile for age" and the weight beside each one is not.
PT000454's is the exception the other direction and
`let_the_preterm_weight_follow_its_stated_birth_weight` moves her weight to meet the claim, because
her note states a birth weight that demands it. The rest are the claim's fault:

    PT000064 visit 3    6.0 kg at two months, where the third centile is 4.3 kg and the median
                        5.5. She is 4.2 kg at birth and 3.9 kg two days later, so she has gained
                        35 g a day, which is the top of the normal range rather than below it. The
                        note also reports "poor weight gain" and diagnoses "failure to thrive".
    PT000225 visit 2    3.6 kg at eight days, which is exactly the median. He reaches 5.5 kg by
                        twelve weeks, 25 g a day. The same template sentences: "noticeably poor
                        weight gain" and "failure to thrive".

Neither diagnosis block claims the faltering -- both read "Large ventricular septal defect" alone
-- and a large left-to-right shunt at two months is a complete picture without it: both notes carry
the tachypnoea, the sweating during feeds, the pansystolic murmur and the hepatomegaly. So the
heart failure stays, the faltering goes, and the high-calorie feeds stay for the reason the shunt
gives them.

Two more notes call a length appropriate that is not. PT000213's calls 54.1 cm "appropriate for a
3-month-old male" against a third centile of 55.3, and PT000340's calls 64.3 cm at twelve months
"appropriate for age" against 68.6. In both the length series is a uniformly low track that is
internally consistent -- PT000213 runs 53.2 to 56.9 over five visits, PT000340 52.5 to 66.9 over
eight -- and a uniform convention is left whole, so the sentence that calls it normal is what
moves. Their weights are at or above the median, which is what the sentence can still say.

**A figure taken from the profile.** A growing child's charted height never falls, and across the
corpus it falls by more than 2 cm exactly three times. Each of the three is the same thing: a visit
holding the profile's own current height, which a later visit then undercuts. The profile's figure
is right, since it describes today, so the visit is re-measured onto its neighbours' curve:

    PT000100 visit 7    82.5 cm and a 48 cm head, between 77.0 cm two months before and 80.4 cm a
                        month after. Its weight is monotone and feeds two doses, so only the
                        height and the head move.
    PT000137 visit 10   131.9 cm and 25.3 kg between visit 9's 128.7 cm and 21.9 kg and visit 11's
                        129.2 cm and 22.1 kg, three weeks apart. Visit 12 cited that weight as
                        a baseline it had fallen from, and its own note reports the weight "has
                        not increased as expected", so the comparison reads as the note does.
    PT000320 visit 7    79.4 cm between 72.1 and 76.1 cm. Its panel reports a filtration rate
                        computed from that height, so the rate is scaled with it and stays inside
                        the band its report prints.

A fourth is the same leak in a record's last visit, where no later visit can undercut it and the
rate it climbs at is what shows: PT000064's visit 6 reads 59.0 cm, the profile's figure, 42 days
early, having risen 3.3 cm in the fortnight since 55.7 cm. Its rate moves with it. Only the height
moves there, and the note says why: it writes "Weight 7.8 kg (baseline)", labelling that figure as
the child's baseline rather than as a measurement taken on a febrile infant who is being
resuscitated -- which is a convention, not a fault, and three of that visit's doses are computed
from it. The height carries no such label and its panel's filtration rate was computed from it.

Measured and refuted: 48 infant lengths in 14 records sit outside a generous length-for-age
envelope, and all but these are the profile's whole-year `age` field being read as an exact one --
a two-year-old's visit eighteen months ago is not a six-month-old's. The eleven sub-centimetre
falls in a child's height are ordinary measurement variation, not faults, against 685 rises. And a
weight-gain ceiling flags 43 intervals in 35 records, almost all adolescents whose coarse visit
offsets and whole-kilogram weights manufacture the rate; only the infant above has a short
interval, precise figures and the profile's own number at the end of it.

Usage:
    python src/sampling/let_a_childs_growth_record_agree_with_its_chart.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# Below this a fall in a child's charted height is measurement variation rather than a fault.
A_FALL_WORTH_READING_CM = 2.0
IT_IS_A_FILTRATION_RATE = re.compile(r"glomerular filtration", re.I)


class AClaimSettled(NamedTuple):
    """One growth claim, as written and as the chart beside it reads."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


class AFigureSettled(NamedTuple):
    """One measurement a visit took from the profile, and what its neighbours give instead."""

    mrn: str
    at: int
    metric: str
    was: float
    instead: float


A_CLAIM_SETTLED: Tuple[AClaimSettled, ...] = (
    AClaimSettled("PT000064", 3, "subjective",
                  "a 2‑week history of fast breathing and sweating during feeds with poor "
                  "weight gain.",
                  "a 2‑week history of fast breathing and sweating during feeds."),
    AClaimSettled("PT000064", 3, "objective", "Weight 6 kg (below 3rd centile for age).",
                  "Weight 6 kg (above the 50th centile for age)."),
    AClaimSettled("PT000064", 3, "assessment",
                  "pulmonary over‑circulation, early heart failure and failure to thrive.",
                  "pulmonary over‑circulation and early heart failure."),
    AClaimSettled("PT000064", 3, "plan",
                  "Nutrition: high‑calorie feeds (fortified breast milk or formula) to "
                  "address failure to thrive.",
                  "Nutrition: high‑calorie feeds (fortified breast milk or formula) to meet "
                  "the raised energy demand of pulmonary over‑circulation."),
    # Visit 4 is the well-child check beside visit 3, and both of these sentences are
    # `let_a_heart_exam_hear_the_defect_the_record_found`'s own repairs, written to visit 3's
    # centile claim. That pass now holds the settled wording, so it reports nothing after this.
    AClaimSettled("PT000064", 4, "objective",
                  "Her weight was recorded at 6\u202fkg, below the 3rd centile for her age,",
                  "Her weight was recorded at 6\u202fkg, above the 50th centile for her age,"),
    AClaimSettled("PT000064", 4, "assessment",
                  "beyond the septal defect and the poor weight gain reviewed today.",
                  "beyond the septal defect reviewed today."),
    AClaimSettled("PT000225", 2, "subjective",
                  "breathing rapidly and sweating during feeds, with noticeably poor weight gain.",
                  "breathing rapidly and sweating during feeds."),
    AClaimSettled("PT000225", 2, "objective", "Weight 3.6 kg (below the 3rd centile for age).",
                  "Weight 3.6 kg (on the 50th centile for age)."),
    AClaimSettled("PT000225", 2, "assessment",
                  "pulmonary over‑circulation, early heart failure and failure to thrive.",
                  "pulmonary over‑circulation and early heart failure."),
    AClaimSettled("PT000225", 2, "plan",
                  "nutrition: initiate high‑calorie, fortified feeds to promote weight gain.",
                  "nutrition: initiate high‑calorie, fortified feeds to meet the raised "
                  "energy demand of pulmonary over‑circulation."),
    AClaimSettled("PT000213", 5, "objective",
                  "Growth parameters are appropriate for a 3‑month‑old male.",
                  "His weight is appropriate for a 3‑month‑old male; his length stays "
                  "below the 3rd centile for age and is plotted at every visit."),
    AClaimSettled("PT000340", 7, "objective",
                  "Weight 10.4 kg, height 64.3 cm – both appropriate for age.",
                  "Weight 10.4 kg, appropriate for age; height 64.3 cm, below the 3rd centile and "
                  "tracking his own curve."),
    AClaimSettled("PT000340", 7, "assessment",
                  "Child is clinically stable with age‑appropriate growth parameters and no "
                  "acute pathology identified.",
                  "Child is clinically stable, growing along his own length curve, with no acute "
                  "pathology identified."),
)

A_FIGURE_SETTLED: Tuple[AFigureSettled, ...] = (
    AFigureSettled("PT000100", 7, "height_cm", 82.5, 79.3),
    AFigureSettled("PT000100", 7, "head_cm", 48.0, 45.8),
    AFigureSettled("PT000137", 10, "height_cm", 131.9, 129.1),
    AFigureSettled("PT000137", 10, "weight_kg", 25.3, 22.0),
    AFigureSettled("PT000320", 7, "height_cm", 79.4, 73.5),
    AFigureSettled("PT000064", 6, "height_cm", 59.0, 56.5),
    AFigureSettled("PT000064", 6, "weight_kg", 7.8, 6.6),
)


class ADoseSettled(NamedTuple):
    """One order recomputed from the weight its own visit now charts."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float


# 75 mg/kg, 15 mg/kg and 20 mL/kg of 6.6 kg, which is what each sentence states the rule as. The
# antipyretic order already read 120 mg against a sentence saying 72, so the two were apart before
# the weight moved.
A_DOSE_SETTLED: Tuple[ADoseSettled, ...] = (
    ADoseSettled("PT000064", 6, "ceftriaxone", 600.0, 500.0),
    ADoseSettled("PT000064", 6, "paracetamol", 120.0, 100.0),
    ADoseSettled("PT000064", 6, "Ringer's lactate", 150.0, 130.0),
)

# The sentences that quote a moved figure, settled with it.
A_QUOTED_FIGURE_SETTLED: Tuple[AClaimSettled, ...] = (
    # Its weight is monotone and feeds two doses, so the span stops short of naming it.
    AClaimSettled("PT000100", 7, "objective",
                  "height 82.5 cm, MUAC 13.0 cm, head circumference 48 cm.",
                  "height 79.3 cm, MUAC 13.0 cm, head circumference 45.8 cm."),
    AClaimSettled("PT000137", 10, "objective", "Weight 25.3 kg, height 131.9 cm.",
                  "Weight 22.0 kg, height 129.1 cm."),
    # Visit 12 cited visit 10's leaked weight as a baseline it had fallen from, by way of
    # `let_a_stated_baseline_be_a_weight_the_record_holds`, which holds the settled wording.
    AClaimSettled("PT000137", 12, "objective",
                  "down from 25.3 kg recorded three weeks earlier",
                  "unchanged from 22.1 kg recorded at the previous visit"),
    AClaimSettled("PT000064", 6, "objective",
                  "height 59 cm, MUAC 13.5 cm", "height 56.5 cm, MUAC 13.5 cm"),
    # Her note calls this figure a baseline, and her baseline is the 6.6 kg her last visit
    # recorded; 7.8 kg is the profile's weight 42 days early, which no visit had yet measured.
    AClaimSettled("PT000064", 6, "objective",
                  "Weight 7.8 kg (baseline)", "Weight 6.6 kg (baseline)"),
    AClaimSettled("PT000064", 6, "plan", "IV ceftriaxone 600 mg (75 mg/kg)",
                  "IV ceftriaxone 500 mg (75 mg/kg)"),
    AClaimSettled("PT000064", 6, "plan", "IV paracetamol 72 mg (15 mg/kg)",
                  "IV paracetamol 100 mg (15 mg/kg)"),
    AClaimSettled("PT000064", 6, "plan",
                  "Ringer's lactate 150 mL (≈20 mL/kg)",
                  "Ringer's lactate 130 mL (≈20 mL/kg)"),
)

# A filtration rate is Schwartz on the height beside it, so a moved height scales its rate.
A_RATE_SCALED_WITH_ITS_HEIGHT: Tuple[Tuple[str, int, int, int], ...] = (
    ("PT000320", 7, 111, 103),
    ("PT000064", 6, 72, 69),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_claim_settled(event: Dict[str, Any], row: AClaimSettled) -> bool:
    """Write one growth claim to the chart beside it, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The claim as written and as the chart reads.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def the_figure_settled(event: Dict[str, Any], row: AFigureSettled) -> bool:
    """Re-measure one vital onto the curve its neighbours give, in place.

    Args:
        event: The visit whose vitals are rewritten in place.
        row: The measurement as charted and as the neighbouring visits give it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the visit charts neither figure.
    """
    vitals = event.get("vitals") or {}
    if vitals.get(row.metric) == row.instead:
        return False
    if vitals.get(row.metric) != row.was:
        msg = (f"{row.mrn} visit {row.at} charts {row.metric} as "
               f"{vitals.get(row.metric)}, not {row.was}")
        raise ValueError(msg)
    vitals[row.metric] = row.instead
    return True


def the_rate_settled(event: Dict[str, Any], was: int, instead: int) -> bool:
    """Scale one filtration rate with the height it was computed from, in place.

    Args:
        event: The visit whose panels are rewritten in place.
        was: The rate as reported, on the height the visit took from the profile.
        instead: Schwartz's rate on the height its neighbours give.

    Returns:
        Whether any rate was written, which is `False` once they all read the new way.
    """
    scaled = 0
    for panel in event.get("lab_results") or ():
        for metric in panel.get("metrics") or ():
            if not IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                continue
            reported = str(metric.get("observed_value") or "")
            if reported.startswith(f"{was} "):
                metric["observed_value"] = reported.replace(f"{was} ", f"{instead} ", 1)
                scaled += 1
    return bool(scaled)


def the_dose_settled(event: Dict[str, Any], row: ADoseSettled) -> bool:
    """Recompute one order from the weight its own visit charts, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The order as written and at the rule its own sentence states.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the visit no longer holds that order.
    """
    for order in event.get("medications") or ():
        if str(order.get("drug_name", "")).lower() != row.drug.lower():
            continue
        if order.get("dosage") == row.instead:
            return False
        order["dosage"] = row.instead
        return True
    msg = f"No {row.drug} order in {row.mrn} visit {row.at}"
    raise ValueError(msg)


def _visit_for(chart: Dict[str, Any], mrn: str, at: int) -> Dict[str, Any]:
    """The visit a row names, which the chart must still hold.

    Raises:
        ValueError: If the chart no longer holds that visit.
    """
    event = the_visit_at(chart.get(mrn) or [], at)
    if event is None:
        msg = f"No visit {at} of {mrn}"
        raise ValueError(msg)
    return event


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's growth records agree with the charts beside them."""
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    claims = sum(the_claim_settled(_visit_for(chart, row.mrn, row.at), row)
                 for row in (*A_CLAIM_SETTLED, *A_QUOTED_FIGURE_SETTLED)
                 if the_cohort_of(row.mrn) == cohort)
    figures = sum(the_figure_settled(_visit_for(chart, row.mrn, row.at), row)
                  for row in A_FIGURE_SETTLED if the_cohort_of(row.mrn) == cohort)
    rates = sum(the_rate_settled(_visit_for(chart, mrn, at), was, instead)
                for mrn, at, was, instead in A_RATE_SCALED_WITH_ITS_HEIGHT
                if the_cohort_of(mrn) == cohort)
    doses = sum(the_dose_settled(_visit_for(chart, row.mrn, row.at), row)
                for row in A_DOSE_SETTLED if the_cohort_of(row.mrn) == cohort)
    if (claims or figures or rates or doses) and not dry_run:
        write(chart_path, chart)
    counted = {"a growth claim the chart refutes": claims,
               "a figure taken from the profile": figures,
               "a rate scaled with its height": rates,
               "a dose recomputed from that weight": doses}
    return {name: count for name, count in counted.items() if count}


def main() -> None:
    """Let every child's growth record agree with the chart beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
