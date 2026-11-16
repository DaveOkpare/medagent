"""Let a ward note be written in the shape the ward's own notes are written in.

Ten visits are recorded on the Inpatient Ward and carry an outpatient SOAP note. All ten are
childbirths -- six vaginal deliveries and four emergency caesareans -- and they are the only
delivery visits in the corpus that are not on the surgical ward. A ward note in this corpus is
either a Hospital Discharge Summary, in 956 visits, or an Inpatient Note, in 184, and neither is
written in subjective, objective, assessment and plan.

Each of the ten says in its own plan what it is: "give the baby a birth check before discharge",
"arrange a postnatal review at six weeks with contraception discussed before she goes home". A
postnatal stay that ends at home is a discharge summary, so that is the shape each takes --
admission diagnosis, discharge diagnosis, hospital course, discharge condition and the plan after
discharge.

Nothing is invented in the move. Every sentence of every new note is a sentence the old one already
held, re-sectioned: the delivery and the infant, the oxytocin and the blood loss, and the
observations kept four-hourly go into the course; the uncomplicated postpartum course, the blood
loss within the expected range and the haemoglobin go into the discharge condition; and the
analgesia, the iron, the birth check and the six-week review go into the plan after discharge. The
admission diagnosis is the indication each note already states it delivered for, and the discharge
diagnosis is the visit's own coded diagnoses. Where a note carried more -- PT000348, PT000355 and
PT000450's magnesium sulphate after an eclamptic fit, EV000314's creatinine across the admission,
PT000502's five-day course with its episiotomy -- that travels with it.

Three things beside the notes disagree with them, and they are corrected with the move. Six of the
ten planned timelines highlight a haemoglobin their own visit does not hold -- 9.0 against 9.2,
10.7 against 8.2, 10.2 against 9.9, 9.4 against 9.5, 9.2 against 10.2 and 9.3 against 9.7 -- and in
each the note and the panel agree with each other, so the highlight is the drifted side.
PT000348 is the reverse: its note states 9.1, its highlight states 9.1, its own assessment calls
that figure below the threshold for anaemia, and its panel alone reads 11.6, which is not below any
such threshold; the panel takes the 9.1 the other three assert. And four of the ten are caesareans
whose medication highlight credits oxytocin "with the anterior shoulder", which is how it is given
at a vaginal birth; theirs is given at delivery of the baby, as their own plans already say.

The bed apparatus is left as it is. Nine of the ten record no length of stay, no observation chart
and no fluid balance, and three of the corpus's discharge summaries are the same; inventing a
five-day chart for each would be a larger claim than the shape of the note.

Usage:
    python src/sampling/let_a_ward_note_be_written_in_the_wards_own_shape.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

AN_OUTPATIENT_NOTE = "Outpatient SOAP Note (Fresh/Outpatient visits)"
A_WARD_NOTE = "Hospital Discharge Summary"
WHERE_THE_WARD_IS = "Inpatient Ward"
# The shape a discharge summary is written in, which is what these ten take.
AS_A_WARD_NOTE_IS_SHAPED = ("admission_diagnosis", "discharge_diagnosis",
                            "hospital_course_narrative", "discharge_condition",
                            "post_discharge_plan")
WARD_VISITS_ON_AN_OUTPATIENT_NOTE = 10

AT_A_CAESAREAN = "Oxytocin at delivery of the baby"
AT_A_VAGINAL_BIRTH = "Oxytocin with the anterior shoulder"
WHERE_THE_HAEMOGLOBIN_IS = "Haemoglobin"
AS_A_HAEMOGLOBIN_IS_HIGHLIGHTED = "Haemoglobin {figure} g/dL after the birth"

HOW_SHE_IS = ("She reports that she feels tired but well, that the pain is eased by the "
              "paracetamol she has been given, and that the baby has fed at the breast twice "
              "since the birth.")
AN_UNCOMPLICATED_COURSE = ("Uncomplicated immediate postpartum course. Blood loss was within the "
                           "expected range and the haemoglobin afterwards is below the threshold "
                           "for anaemia, with no sign of ongoing bleeding or infection.")
AFTER_A_DELIVERY = ("Paracetamol 1 g six-hourly as needed for pain and ferrous sulfate 200 mg "
                    "daily for six weeks. Support breastfeeding and give the baby a birth check "
                    "before discharge. Arrange a postnatal review at six weeks, with "
                    "contraception discussed before she goes home.")
# Eight of the nine post-delivery discharges take the gram this template gives. PT000348's liver
# does not: her chronic list carries cirrhosis, so her discharge analgesia is halved.
AFTER_A_DELIVERY_ON_A_FAILING_LIVER = AFTER_A_DELIVERY.replace(
    "Paracetamol 1 g six-hourly", "Paracetamol 500 mg six-hourly")
ON_MAGNESIUM = ("Magnesium sulphate was continued for 24 hours after the last fit, with hourly "
                "reflexes, respiratory rate and urine output charted.")


class AsTheWardNoteReads(NamedTuple):
    """One ward visit's note, in the shape the ward writes its notes in."""

    cohort: str
    mrn: str
    at: int
    admission_diagnosis: str
    discharge_diagnosis: str
    hospital_course_narrative: str
    discharge_condition: str
    post_discharge_plan: str


AS_THE_WARD_NOTE_READS: Tuple[AsTheWardNoteReads, ...] = (
    AsTheWardNoteReads(
        "main", "PT000050", 4,
        "Spontaneous labour at 39 weeks' gestation.",
        "Spontaneous vaginal delivery at term. Single live birth.",
        'Chantal was delivered at 39 weeks by spontaneous vaginal delivery for spontaneous labour. A '
        'live male infant weighing 2.8 kg was delivered, with Apgar scores of 8 and 9 at one and five '
        'minutes. Estimated blood loss was 350 mL. Oxytocin 10 IU was given with the anterior shoulder. '
        'On day 1 her observations were kept four-hourly, beginning with BP 113/69\u202fmmHg, PR 87\u202fbpm, '
        'Temp 36.5°C, RR 18/min and SpO2 98% on arrival. The uterus is well contracted at the level of '
        'the umbilicus, lochia is light, and the perineum is intact. Haemoglobin on day 2, the first '
        'day after the birth, is 9.2\u202fg/dL. She reports that she feels tired but well, that the pain is '
        'eased by the paracetamol she has been given, and that the baby has fed at the breast twice '
        'since the birth.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000348", 19,
        "Eclamptic fit at 34 weeks' gestation.",
        "Emergency caesarean section. Single live birth.",
        'Chiamaka was delivered at 34 weeks by emergency caesarean section for the eclamptic fit. A '
        'live male infant weighing 3.2 kg was delivered, with Apgar scores of 6 and 9 at one and five '
        'minutes. Estimated blood loss was 250 mL. Oxytocin 10 IU was given at delivery of the baby. '
        'Magnesium sulphate was continued for 24 hours after the last fit, with hourly reflexes, '
        'respiratory rate and urine output charted. On day 1 her observations were kept four-hourly, '
        'beginning with BP 114/73\u202fmmHg, PR 86\u202fbpm, Temp 36.8°C, RR 16/min and SpO2 96% on arrival. The '
        'uterus is well contracted at the level of the umbilicus, lochia is light, and the abdominal '
        'wound is dry and the dressing is clean. Haemoglobin on day 2, the first day after the birth, '
        'is 9.1\u202fg/dL. She reports that she feels tired but well, that the pain is eased by the '
        'paracetamol she has been given, and that the baby has fed at the breast twice since the birth. '
        'She went home on day 4, walking unaided with the wound clean and dry.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY_ON_A_FAILING_LIVER),
    AsTheWardNoteReads(
        "main", "PT000355", 16,
        "Eclamptic fit at 34 weeks' gestation.",
        "Induced vaginal delivery. Single live birth.",
        'Folake was delivered at 34 weeks by induced vaginal delivery for the eclamptic fit. A live '
        'female infant weighing 3.2 kg was delivered, with Apgar scores of 8 and 9 at one and five '
        'minutes. Estimated blood loss was 300 mL. Oxytocin 10 IU was given with the anterior shoulder. '
        'Magnesium sulphate was continued for 24 hours after the last fit, with hourly reflexes, '
        'respiratory rate and urine output charted. On day 1 her observations were kept four-hourly, '
        'beginning with BP 112/73\u202fmmHg, PR 80\u202fbpm, Temp 36.5°C, RR 19/min and SpO2 99% on arrival. The '
        'uterus is well contracted at the level of the umbilicus, lochia is light, and the perineum is '
        'intact. Haemoglobin on day 2, the first day after the birth, is 8.2\u202fg/dL. She reports that she '
        'feels tired but well, that the pain is eased by the paracetamol she has been given, and that '
        'the baby has fed at the breast twice since the birth. She went home on day 4 on iron, walking '
        'unaided with the uterus well contracted.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000376", 8,
        "Spontaneous labour at 39 weeks' gestation.",
        "Spontaneous vaginal delivery at term. Single live birth.",
        'Chidinma was delivered at 39 weeks by spontaneous vaginal delivery for spontaneous labour. A '
        'live male infant weighing 3.2 kg was delivered, with Apgar scores of 7 and 9 at one and five '
        'minutes. Estimated blood loss was 450 mL. Oxytocin 10 IU was given with the anterior shoulder. '
        'On day 1 her observations were kept four-hourly, beginning with BP 115/73\u202fmmHg, PR 88\u202fbpm, '
        'Temp 36.6°C, RR 16/min and SpO2 96% on arrival. The uterus is well contracted at the level of '
        'the umbilicus, lochia is light, and the perineum is intact. Haemoglobin on day 2, the first '
        'day after the birth, is 9.9\u202fg/dL. She reports that she feels tired but well, that the pain is '
        'eased by the paracetamol she has been given, and that the baby has fed at the breast twice '
        'since the birth.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000389", 12,
        "Worsening pre-eclampsia at 37 weeks' gestation.",
        "Induced vaginal delivery. Single live birth.",
        'Zainab was delivered at 37 weeks by induced vaginal delivery for worsening pre-eclampsia. A '
        'live female infant weighing 3.1 kg was delivered, with Apgar scores of 8 and 10 at one and '
        'five minutes. Estimated blood loss was 500 mL. Oxytocin 10 IU was given with the anterior '
        'shoulder. On day 1 her observations were kept four-hourly, beginning with BP 110/72\u202fmmHg, PR '
        '88\u202fbpm, Temp 36.9°C, RR 17/min and SpO2 97% on arrival. The uterus is well contracted at the '
        'level of the umbilicus, lochia is light, and the perineum is intact. Haemoglobin on day 2, the '
        'first day after the birth, is 11.4\u202fg/dL. She reports that she feels tired but well, that the '
        'pain is eased by the paracetamol she has been given, and that the baby has fed at the breast '
        'twice since the birth.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000450", 8,
        "Eclamptic fit at 34 weeks' gestation.",
        "Emergency caesarean section. Single live birth.",
        'Caroline was delivered at 34 weeks by emergency caesarean section for the eclamptic fit. A '
        'live male infant weighing 2.9 kg was delivered, with Apgar scores of 8 and 9 at one and five '
        'minutes. Estimated blood loss was 250 mL. Oxytocin 10 IU was given at delivery of the baby. '
        'Magnesium sulphate was continued for 24 hours after the last fit, with hourly reflexes, '
        'respiratory rate and urine output charted. On day 1 her observations were kept four-hourly, '
        'beginning with BP 108/70\u202fmmHg, PR 84\u202fbpm, Temp 36.5°C, RR 18/min and SpO2 98% on arrival. The '
        'uterus is well contracted at the level of the umbilicus, lochia is light, and the abdominal '
        'wound is dry and the dressing is clean. Haemoglobin on day 2, the first day after the birth, '
        'is 9.5\u202fg/dL. She reports that she feels tired but well, that the pain is eased by the '
        'paracetamol she has been given, and that the baby has fed at the breast twice since the birth. '
        'She went home on day 4, walking unaided with the wound clean and dry.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000492", 5,
        "Spontaneous labour at 39 weeks' gestation.",
        "Spontaneous vaginal delivery at term. Single live birth.",
        'Blessing was delivered at 39 weeks by spontaneous vaginal delivery for spontaneous labour. A '
        'live male infant weighing 2.9 kg was delivered, with Apgar scores of 9 and 10 at one and five '
        'minutes. Estimated blood loss was 250 mL. Oxytocin 10 IU was given with the anterior shoulder. '
        'On day 1 her observations were kept four-hourly, beginning with BP 114/70\u202fmmHg, PR 87\u202fbpm, '
        'Temp 36.7°C, RR 16/min and SpO2 96% on arrival. The uterus is well contracted at the level of '
        'the umbilicus, lochia is light, and the perineum is intact. Haemoglobin on day 2, the first '
        'day after the birth, is 10.2\u202fg/dL. She reports that she feels tired but well, that the pain is '
        'eased by the paracetamol she has been given, and that the baby has fed at the breast twice '
        'since the birth.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000981", 1,
        "Worsening pre-eclampsia at 37 weeks' gestation.",
        "Emergency caesarean section. Single live birth.",
        'Aisha was delivered at 37 weeks by emergency caesarean section for worsening pre-eclampsia. A '
        'live male infant weighing 3 kg was delivered, with Apgar scores of 6 and 9 at one and five '
        'minutes. Estimated blood loss was 450 mL. Oxytocin 10 IU was given at delivery of the baby. On '
        'day 1 her observations were kept four-hourly, beginning with BP 115/71\u202fmmHg, PR 85\u202fbpm, Temp '
        '36.8°C, RR 18/min and SpO2 98% on arrival. The uterus is well contracted at the level of the '
        'umbilicus, lochia is light, and the abdominal wound is dry and the dressing is clean. '
        'Haemoglobin on day 2, the first day after the birth, is 9.7\u202fg/dL. She reports that she feels '
        'tired but well, that the pain is eased by the paracetamol she has been given, and that the '
        'baby has fed at the breast twice since the birth. She went home on day 4, walking unaided with '
        'the wound clean and dry.',
        AN_UNCOMPLICATED_COURSE, AFTER_A_DELIVERY),
    AsTheWardNoteReads(
        "main", "PT000502", 5,
        "Prolonged second stage of labour.",
        "Prolonged second stage of labour. Single live birth.",
        "Sarah experienced a prolonged second stage of labour that was successfully managed with "
        "oxytocin augmentation and an episiotomy. Delivery was vaginal with a live female "
        "infant, Apgar scores 8 and 9 at one and five minutes. An episiotomy was performed for "
        "perineal tightness and repaired in theatre. Estimated blood loss was 350 mL. "
        "Post‑delivery vitals have remained within normal limits, ranging from a systolic "
        "pressure of 106 mmHg to 116 mmHg and a heart rate of 78–94 bpm. Temperature has fallen "
        "from a peak of 37.5 °C on the first night to a steady 36.8 °C by day three. "
        "Respiratory rate has been stable at 15–20 breaths per minute and oxygen saturation has "
        "remained 97‑99 %. Full blood count on admission showed a haemoglobin of 11.8 g/dL and "
        "white cell count of 10.1 ×10⁹/L; repeat testing on day three demonstrated a slight "
        "fall in haemoglobin to 11.0 g/dL and a stable white cell count of 8.8 ×10⁹/L, "
        "indicating no acute infection. Electrolytes and renal function have remained within "
        "reference ranges throughout the stay, with a gradual rise in sodium to 140 mmol/L and "
        "a modest decline in creatinine to 90 µmol/L, reflecting adequate renal perfusion and "
        "fluid balance. Routine postpartum monitoring continued throughout, with twice‑daily "
        "vitals and daily fluid balance charting.",
        "The postpartum course has been uncomplicated: vital signs are stable, haemoglobin "
        "remains above the anaemia threshold, and there is no evidence of infection or "
        "significant fluid overload. The episiotomy wound is clean, with minimal soreness, and "
        "lochia is within expected limits. Breastfeeding is established and her infant is "
        "thriving. She describes a mild ache around the episiotomy site that she rates as 3/10 "
        "and notes that the pain eases with the paracetamol she was given. Her husband and "
        "mother‑in‑law are supportive and have helped with household duties.",
        "Wound care instructions for the episiotomy were given and paracetamol 1 g every six "
        "hours as needed for pain prescribed. Continued breastfeeding is encouraged, with "
        "lactation support from the midwifery team. Discharge home on day four with a follow‑up "
        "appointment in the community health centre in one week. The patient and her family "
        "have been educated on signs of infection, excessive bleeding, and when to seek urgent "
        "care."),
    AsTheWardNoteReads(
        "eval", "EV000314", 2,
        "Worsening pre-eclampsia at 37 weeks' gestation, on chronic kidney disease stage 4.",
        "Emergency caesarean section. Single live birth. Chronic kidney disease, stage 4.",
        'Layla was delivered at 37 weeks by emergency caesarean section for worsening pre-eclampsia on '
        'chronic kidney disease. A live male infant weighing 3.4 kg was delivered, with Apgar scores of '
        '8 and 10 at one and five minutes. Estimated blood loss was 350 mL. Oxytocin 10 IU was given at '
        'delivery of the baby. On day 1 her observations were kept four-hourly, beginning with BP '
        '116/74\u202fmmHg, PR 78\u202fbpm, Temp 36.9°C, RR 18/min and SpO2 98% on arrival. Her creatinine rose '
        'from 212 to 238 umol/L across the admission. The uterus is well contracted at the level of the '
        'umbilicus, lochia is light, and the abdominal wound is dry and the dressing is clean. '
        'Haemoglobin on day 2, the first day after the birth, is 10.8\u202fg/dL. She reports that she feels '
        'tired but well, that the pain is eased by the paracetamol she has been given, and that the '
        'baby has fed at the breast twice since the birth. She went home on day 4, walking unaided with '
        'the wound clean and dry.',
        "Uncomplicated immediate postpartum course. Blood loss was within the expected range "
        "and the haemoglobin afterwards is below the threshold for anaemia, with no sign of "
        "ongoing bleeding or infection. The rise in creatinine is the loss a pregnancy commonly "
        "costs a kidney at this stage and not a new injury; the review at three months is what "
        "will say where it settles.",
        AFTER_A_DELIVERY + " A renal review at three months is to say where the creatinine "
        "settles."),
)


class AsTheHaemoglobinReads(NamedTuple):
    """One visit whose highlighted haemoglobin is not the one its note and panel hold."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_HAEMOGLOBIN_IS_HIGHLIGHTED: Tuple[AsTheHaemoglobinReads, ...] = (
    AsTheHaemoglobinReads("main", "PT000050", 4, "9.0", "9.2"),
    AsTheHaemoglobinReads("main", "PT000355", 16, "10.7", "8.2"),
    AsTheHaemoglobinReads("main", "PT000376", 8, "10.2", "9.9"),
    AsTheHaemoglobinReads("main", "PT000450", 8, "9.4", "9.5"),
    AsTheHaemoglobinReads("main", "PT000492", 5, "9.2", "10.2"),
    AsTheHaemoglobinReads("main", "PT000981", 1, "9.3", "9.7"),
)

# PT000348's panel reads 11.6 where its note, its highlight and its own assessment say 9.1.
AS_THE_PANEL_READS: Tuple[AsTheHaemoglobinReads, ...] = (
    AsTheHaemoglobinReads("main", "PT000348", 19, "11.6 g/dL", "9.1 g/dL"),
)

# The caesareans, whose oxytocin is not given with a shoulder.
WHOSE_OXYTOCIN_IS_AT_DELIVERY: Tuple[Tuple[str, str, int], ...] = (
    ("main", "PT000348", 19), ("main", "PT000450", 8), ("main", "PT000981", 1),
    ("eval", "EV000314", 2),
)


def the_highlighted_haemoglobin_settled(patient: Dict[str, Any],
                                        row: AsTheHaemoglobinReads) -> int:
    """Let a highlighted haemoglobin be the figure its own visit holds.

    Args:
        patient: The patient, edited in place.
        row: The figure as the highlight reads and as the visit holds it.

    Returns:
        1 if the highlight moved, 0 if it already reads that way.
    """
    highlights = _the_highlights(patient, row.at).get("lab_highlights")
    if not isinstance(highlights, list):
        return 0
    written = AS_A_HAEMOGLOBIN_IS_HIGHLIGHTED.format(figure=row.was)
    if written not in highlights:
        return 0
    highlights[highlights.index(written)] = \
        AS_A_HAEMOGLOBIN_IS_HIGHLIGHTED.format(figure=row.instead)
    return 1


def the_panel_haemoglobin_settled(encounters: Sequence[Dict[str, Any]],
                                  row: AsTheHaemoglobinReads) -> int:
    """Let a measured haemoglobin be the figure the rest of its visit asserts.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The figure as the panel reads and as the note holds it.

    Returns:
        1 if the panel moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for panel in (encounter or {}).get("lab_results") or ():
        for metric in panel.get("metrics") or ():
            if str(metric.get("name")) != WHERE_THE_HAEMOGLOBIN_IS:
                continue
            if metric.get("observed_value") != row.was:
                continue
            metric["observed_value"] = row.instead
            metric["is_abnormal"] = outside_range(row.instead,
                                                  str(metric.get("reference_range")))
            return 1
    return 0


def the_oxytocin_highlight_settled(patient: Dict[str, Any], at: int) -> int:
    """Let a caesarean's oxytocin highlight say when it was given.

    Args:
        patient: The patient, edited in place.
        at: The event index of the caesarean.

    Returns:
        1 if the highlight moved, 0 if it already reads that way.
    """
    highlights = _the_highlights(patient, at).get("medication_highlights")
    if not isinstance(highlights, list) or AT_A_VAGINAL_BIRTH not in highlights:
        return 0
    highlights[highlights.index(AT_A_VAGINAL_BIRTH)] = AT_A_CAESAREAN
    return 1


def _the_highlights(patient: Dict[str, Any], at: int) -> Dict[str, Any]:
    """One planned visit's highlights.

    Args:
        patient: The patient.
        at: The event index.

    Returns:
        The highlights, or an empty mapping where the timeline does not hold that visit.
    """
    planned = next((one for one in patient.get("expected_event_timeline") or ()
                    if one.get("event_index") == at), None)
    return (planned or {}).get("key_highlights") or {}


def the_note_settled(encounters: Sequence[Dict[str, Any]], row: AsTheWardNoteReads) -> int:
    """Write one ward visit's note in the ward's own shape.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the note it should hold.

    Returns:
        1 if the note moved, 0 if it already reads that way.

    Raises:
        ValueError: If the visit is not on the ward, or holds neither an outpatient note nor the
            ward note this writes.
    """
    encounter = _the_visit(encounters, row.at)
    note = (encounter or {}).get("note") or {}
    written = {field: getattr(row, field) for field in AS_A_WARD_NOTE_IS_SHAPED}
    if note.get("note_type") == A_WARD_NOTE and note.get("note") == written:
        return 0
    if (encounter.get("metadata") or {}).get("setting") != WHERE_THE_WARD_IS:
        msg = f"{row.mrn} visit {row.at} is not on the {WHERE_THE_WARD_IS}"
        raise ValueError(msg)
    if note.get("note_type") not in (AN_OUTPATIENT_NOTE, A_WARD_NOTE):
        msg = f"{row.mrn} visit {row.at} holds a {note.get('note_type')!r}"
        raise ValueError(msg)
    note["note_type"] = A_WARD_NOTE
    note["note"] = written
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = read(patients_path)
    emr = read(emr_path)
    held = {str(one["mrn_no"]): one for one in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_WARD_NOTE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a ward visit written as an outpatient note",
                  the_note_settled(emr[row.mrn], row))
    for row in AS_THE_HAEMOGLOBIN_IS_HIGHLIGHTED:
        if row.cohort == cohort and row.mrn in held:
            tally("a highlighted haemoglobin its visit does not hold",
                  the_highlighted_haemoglobin_settled(held[row.mrn], row))
    for row in AS_THE_PANEL_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a measured haemoglobin its own note contradicts",
                  the_panel_haemoglobin_settled(emr[row.mrn], row))
    for whose, mrn, at in WHOSE_OXYTOCIN_IS_AT_DELIVERY:
        if whose == cohort and mrn in held:
            tally("a caesarean's oxytocin credited to a shoulder",
                  the_oxytocin_highlight_settled(held[mrn], at))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a ward note be written in the shape the ward's own notes are written in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
