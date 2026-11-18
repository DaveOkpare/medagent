"""
Gives back to admissions the nursing chart the rest of the corpus keeps.

Of 1,688 admitted and discharge notes, 1,660 carry an `observation_chart`, a `fluid_balance` and a
`length_of_stay_days`. Twenty-eight carry none of the three, and it is the same twenty-eight in
each case: they were written without the apparatus of a stay rather than with a thin one. Every
finding `audit_emr_detail` reports about them follows from that one absence -- a single vitals
snapshot and no chart, a note asserting observations were charted, a stay naming no day, labs at
one point in time, a summary that neither says how the patient arrived nor walks through the days.

Re-setting them to a day attendance would be the cheaper repair and the record refuses it:
twenty-seven of the twenty-eight assert a stay in their own prose, twelve are discharge summaries
and ten are intensive care daily notes. These are admissions, and what they are missing is the
chart.

Both ends of a chart are fixed by the record it belongs to. All 1,660 charts open on the arrival
observations, to the digit, and every one of the twenty-eight already holds that snapshot. The
house closes on the figures its `discharge_condition` quotes, which twelve of the twenty-eight
state. The stay's length is the one thing no record gives: a first reading found a length in
PT000486's prose and it was the prodrome, "drowsiness developing over 3 days", so none of the
twenty-eight states one. It is read from the illness and its treatment instead, against a corpus
whose stays run one to nine days and sit at five for 1,227 of 1,660.

Between those ends the rounds are written by hand from the course the narrative already describes,
on the ward clock the corpus uses (06:00 and 18:00 most, then 22:00, 12:00, 14:00 and 02:00) and
at the house's own density, a median of eleven rounds for a three-day stay and fourteen for a
five-day one. The corpus charts a stay to its last night 1,505 times and one morning past it 155
times, and both shapes are allowed here.

Nine of the twenty-eight are one obstetric template, and that template specifies its own chart:
"Observations were kept four-hourly for the first day", with hourly reflexes, respiratory rate and
urine output where magnesium sulphate was running. Each of the nine takes the stay its delivery
implies: a night for an uncomplicated vaginal birth, longer where a caesarean wound or an eclamptic
fit has to be watched.

Those nine notes are written by `let_a_ward_note_be_written_in_the_wards_own_shape`, which made
them discharge summaries in the first place and holds each one's course in its own roster. So the
sentences that name the days -- the four-hourly round on day 1, the haemoglobin on day 2, the
discharge morning -- are written there rather than here, and this pass writes only the chart, the
ledger, the stay length and the lab days for them. Two passes editing one sentence take turns for
ever; the one that owns the note keeps it.

Two admissions were named here and left, and both are taken now. PT000182's prose and its stored
panel disagreed on seven figures at once -- a creatinine of 486 against 583, a urea of 28.4 against
20.8, a potassium of 6.3 against 6.4, a haemoglobin of 6.4 against 9.1, an albumin-creatinine ratio
of 46 against 50 -- with the prose asserting its set twice, in the day 1 notes and again in the
assessment. The panel is the side that stands: the timeline quotes its figures to the digit, two
later visits cite its creatinine of 583 as her baseline, and the prose's own eGFR of 7 is the figure
a creatinine of 583 gives rather than one of 486. So the panels take day 1,
`let_a_narrative_quote_the_panel_it_summarises` reads the creatinine once they have a day, and the
five it does not read are restated here. Dating the panels of a stay this pass charted long ago is
why lab days and restatements are written whether or not the chart is.

PT000507 was the other, and the reason was its snapshot rather than its chart. Its note is headed
"Day 5 of ICU admission" and quotes its own figures as that day's -- "Vital signs stable: BP 134/94
mmHg, HR 54 bpm" -- while the schema reads a `VitalSigns` snapshot as how the patient was on
arrival, and every one of the 1,675 charts in the corpus opens on day 1. Charting a pulse of 54 on
the first day of a thirty per cent burn would have been the only chart in the corpus that does not
open on an arrival. So the snapshot is what moves: the chart runs the five days the note counts,
day 5 holds the figures the note quotes to the digit, and the snapshot is written from the day 1
round -- the tachycardia, the borderline pressure and the cool temperature a burn of that size
arrives with, before the Parkland volume the record itself orders. The timeline's account of those
vitals follows them, which is the one thing this pass writes outside the charts.

Usage:
    python src/sampling/let_a_stay_show_the_chart_it_was_watched_on.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PROFILE_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

ADMISSIONS_THE_CORPUS_CHARTS = 1660
ADMISSIONS_WITH_NO_CHART = 28
OF_THOSE_ONE_OBSTETRIC_TEMPLATE = 9
ADMISSIONS_GIVEN_A_CHART_HERE = 28
LEFT_WITH_ITS_PANELS_UNDATED = 0
LEFT_FOR_A_SNAPSHOT_THAT_IS_NOT_AN_ARRIVAL = 0
# PT000182's figures, where its prose and its own panel disagreed. Dating the panels is what let
# `let_a_narrative_quote_the_panel_it_summarises` read the creatinine, and the five it does not
# read -- a urea, a haemoglobin and an albumin-creatinine ratio in the day 1 notes, a creatinine
# and a haemoglobin in the assessment -- are restated here. The potassium of 6.3 against 6.4 is
# inside the twentieth that pass treats as agreement, so it stands.
FIGURES_ITS_PROSE_QUOTED_AGAINST_ITS_PANEL = 7
OF_THOSE_READ_BY_THE_PASS_THAT_OWNS_THE_NARRATIVE = 1
OF_THOSE_RESTATED_HERE = 5
OF_THOSE_INSIDE_THE_ROUNDING = 1
# PT000507's snapshot, which its own note dates to day 5 of the admission rather than to an
# arrival, and which is written from the day 1 round its chart now opens on.
SNAPSHOTS_WRITTEN_FROM_THEIR_OWN_ARRIVAL = 1
OF_THOSE_A_DISCHARGE_SUMMARY = 12
OF_THOSE_AN_INTENSIVE_CARE_NOTE = 10
OF_THOSE_ASSERTING_A_STAY_IN_THEIR_OWN_PROSE = 28
OF_THOSE_STATING_A_DISCHARGE_CONDITION = 12
OF_THOSE_STATING_A_STAY_LENGTH = 0
CHARTS_COVERING_THE_NIGHTS_THEY_NAME = 1505
CHARTS_RUNNING_TO_THE_DISCHARGE_MORNING = 155
# The vitals every round and every arrival snapshot carries, which a round is written in.
CHARTED_VITALS = ("BP", "PR", "Temp_celsius", "RR", "oxygen_saturation_pct")


class Observation(NamedTuple):
    """One round of observations as a nurse wrote it down, before it becomes a chart row."""

    day: int
    clock: str
    bp: str
    pulse: int
    temp: float
    breaths: int
    saturation: int
    consciousness: str
    score: int
    pain: Optional[int]
    note: str


class DayOfFluids(NamedTuple):
    """One day's intake and output, before the balance is worked out from them."""

    day: int
    oral: int
    intravenous: int
    urine: int
    other: int
    notes: str


class AsTheStayWasWatched(NamedTuple):
    """One admission's nursing apparatus: how long it ran, its rounds, its fluids, its prose."""

    mrn: str
    cohort: str
    at: int
    nights: int
    rounds: Tuple[Observation, ...]
    fluids: Tuple[DayOfFluids, ...]
    panel_days: Tuple[int, ...]
    prose: Tuple[Tuple[str, str, str], ...]
    # The charted vitals a stored snapshot holds where they are a later day's rather than the
    # arrival's, in `CHARTED_VITALS` order, with the timeline highlight that describes them.
    snapshot_was: Tuple[Any, ...] = ()
    highlight: Tuple[str, str] = ()
    # A figure the note restates against its own panel, written whether or not this pass is the
    # one that charts the stay.
    restated: Tuple[Tuple[str, str, str], ...] = ()


def as_a_round(seen: Observation) -> Dict[str, Any]:
    """One round in the shape `ObservationRound` declares.

    Args:
        seen: The round as it was written down.

    Returns:
        The chart row.
    """
    return {"day": seen.day, "clock_time": seen.clock,
            "vitals": {"BP": seen.bp, "PR": seen.pulse, "Temp_celsius": seen.temp,
                       "RR": seen.breaths, "oxygen_saturation_pct": seen.saturation},
            "pain_score": seen.pain, "consciousness": seen.consciousness,
            "early_warning_score": seen.score, "nursing_note": seen.note}


def as_a_day(given: DayOfFluids) -> Dict[str, Any]:
    """One day of the fluid chart, with the balance recomputed from its own figures.

    Args:
        given: The day's intake and output.

    Returns:
        The fluid-chart row, whose `balance_ml` is intake less everything out.
    """
    return {"day": given.day, "oral_intake_ml": given.oral,
            "intravenous_intake_ml": given.intravenous, "urine_output_ml": given.urine,
            "other_losses_ml": given.other,
            "balance_ml": given.oral + given.intravenous - given.urine - given.other,
            "notes": given.notes}


# PT000486, twenty-nine, admitted confused and febrile with a urinary source: nitrites positive,
# over ninety-eight white cells per high-power field, a white count of 18.2, a negative malaria
# test, a normal bedside glucose and a normal CT head. Treated with ceftriaxone 2 g intravenously
# and a litre of saline, and the narrative says she "improved steadily with treatment". A GCS of
# 9 clearing to alert on intravenous antibiotics, with the fever settling by the third day, is a
# five-day stay, which is also the length the corpus writes most often.
_PT000486 = AsTheStayWasWatched(
    'PT000486', 'train', 8, 5,
    (
        Observation(1, '06:00', '136/85', 83, 38.9, 17, 96, 'GCS 9', 4, None,
                    'Admitted from the emergency room, GCS 9, agitated then unresponsive to voice, febrile 38.9°C. Ceftriaxone and saline commenced.'),
        Observation(1, '12:00', '134/84', 88, 39.1, 19, 96, 'GCS 10', 5, None,
                    'Temperature peaked at 39.1°C, paracetamol given, drowsy but localises to voice.'),
        Observation(1, '18:00', '132/83', 86, 38.4, 18, 97, 'GCS 11', 3, None,
                    'Fever easing after the first ceftriaxone dose; opens eyes to voice, disoriented to time and place.'),
        Observation(1, '22:00', '130/82', 84, 38.0, 17, 97, 'GCS 12', 2, None,
                    'Settled for the night, rousable, the second half of the saline litre running.'),
        Observation(2, '02:00', '128/82', 80, 37.8, 16, 98, 'GCS 13', 1, None,
                    'Slept between rounds, rousable and following simple commands.'),
        Observation(2, '06:00', '126/80', 78, 37.4, 16, 98, 'GCS 14', 1, None,
                    'Oriented to person and place but not to the date. Tolerated oral fluids.'),
        Observation(2, '14:00', '124/79', 76, 37.1, 16, 98, 'Alert', 0, None,
                    'Alert and oriented, sat out in the chair, passed urine without discomfort.'),
        Observation(2, '22:00', '123/78', 74, 36.9, 15, 98, 'Alert', 0, None,
                    'Afebrile since the morning round, ate a light supper, no agitation.'),
        Observation(3, '06:00', '121/77', 72, 36.8, 15, 98, 'Alert', 0, None,
                    'Afebrile overnight, no confusion, walked to the bathroom unaided.'),
        Observation(3, '18:00', '122/78', 74, 36.9, 16, 98, 'Alert', 0, None,
                    'Remains afebrile on intravenous ceftriaxone, appetite improving.'),
        Observation(4, '06:00', '119/76', 70, 36.7, 15, 99, 'Alert', 0, None,
                    'Slept well, fully oriented, urine sent again as planned.'),
        Observation(4, '18:00', '120/78', 72, 36.8, 15, 98, 'Alert', 0, None,
                    'Mobilising independently on the ward, family reassured about the confusion.'),
        Observation(5, '06:00', '118/76', 70, 36.7, 14, 99, 'Alert', 0, None,
                    'Afebrile a third consecutive day, eating regular meals, no residual confusion.'),
        Observation(5, '12:00', '118/74', 68, 36.6, 14, 99, 'Alert', 0, None,
                    'Discharged home walking independently, with delirium advice for the family.'),
    ),
    (
        DayOfFluids(1, 400, 1500, 1400, 0,
                    'Saline litre as a bolus then maintenance; oral fluids encouraged once rousable.'),
        DayOfFluids(2, 1200, 1000, 1900, 0,
                    'Intravenous fluids reduced as oral intake improved.'),
        DayOfFluids(3, 1800, 0, 1700, 0,
                    'Intravenous fluids stopped; drinking freely.'),
        DayOfFluids(4, 2000, 0, 1850, 0,
                    'Drinking and passing urine without prompting.'),
        DayOfFluids(5, 1600, 0, 1500, 0,
                    'Fluid chart closed on discharge.'),
    ),
    (1, 1, 3, 1, 1, 1),
    (
        ('hospital_course_narrative',
         'improved steadily with treatment and was clinically stable for discharge.',
         'on day 1 her temperature peaked at 39.1°C and she remained drowsy; by day 2 she was alert and oriented with the fever settling to 37.1°C; she was afebrile from day 3 and mobilising unaided, with repeat electrolytes normal; she was discharged on day 5 eating regular meals, BP 118/74\u202fmmHg, PR 68\u202fbpm, Temp 36.6°C, RR 14/min, SpO2 99%.'),
        ('discharge_condition',
         'Stable, eating and mobilising independently',
         'Stable, eating and mobilising independently (BP 118/74\u202fmmHg, PR 68\u202fbpm, RR 14/min, Temp 36.6°C, SpO2 99%)'),
    ),
)

# Chantal, thirty, delivered at term by spontaneous vaginal delivery with 350 mL of blood
# lost and a haemoglobin of 9.2 the next morning. An uncomplicated birth with the uterus
# contracted, light lochia and an intact perineum is a single night, charted four-hourly
# through the day of the birth and once more on the discharge morning.
_PT000050 = AsTheStayWasWatched(
    'PT000050', 'train', 4, 1,
    (
        Observation(1, '06:00', '113/69', 87, 36.5, 18, 98, 'Alert', 0, 4,
                    'Delivered half an hour ago. Uterus well contracted at the umbilicus, lochia light, perineum intact; oxytocin given with the anterior shoulder.'),
        Observation(1, '10:00', '110/68', 84, 36.6, 17, 98, 'Alert', 0, 3,
                    'Four-hourly observations begun. Estimated blood loss 350\u202fmL at delivery, no ongoing loss. Passed urine without difficulty.'),
        Observation(1, '14:00', '112/70', 82, 36.7, 17, 99, 'Alert', 0, 3,
                    'Baby fed at the breast with a good latch. Paracetamol given for perineal soreness.'),
        Observation(1, '18:00', '109/67', 80, 36.6, 16, 99, 'Alert', 0, 2,
                    'Walked to the bathroom unaided, lochia light, no calf tenderness.'),
        Observation(1, '22:00', '108/66', 78, 36.5, 16, 98, 'Alert', 0, 2,
                    'Settled for the night, a second feed taken, uterus remains firm.'),
        Observation(2, '02:00', '110/68', 76, 36.4, 16, 98, 'Alert', 0, 1,
                    'Slept between feeds, the pad lightly stained, no fresh bleeding.'),
        Observation(2, '06:00', '112/70', 75, 36.6, 16, 99, 'Alert', 0, 1,
                    'Haemoglobin taken this morning at 9.2\u202fg/dL. Eating breakfast, tired but well.'),
        Observation(2, '10:00', '114/71', 74, 36.6, 16, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, ferrous sulfate started and a postnatal review arranged.'),
    ),
    (
        DayOfFluids(1, 1400, 0, 1150, 350,
                    'Estimated blood loss 350\u202fmL at delivery; drinking freely afterwards.'),
        DayOfFluids(2, 1000, 0, 900, 50,
                    'Lochia light; the fluid chart was closed on discharge.'),
    ),
    (2,),
    (),
)

# Chidinma, thirty-eight, the same delivery with 450 mL lost and a haemoglobin of 9.9. An uncomplicated birth with the uterus
# contracted, light lochia and an intact perineum is a single night, charted four-hourly
# through the day of the birth and once more on the discharge morning.
_PT000376 = AsTheStayWasWatched(
    'PT000376', 'train', 8, 1,
    (
        Observation(1, '06:00', '115/73', 88, 36.6, 16, 96, 'Alert', 0, 4,
                    'Delivered shortly before this round. Uterus well contracted at the umbilicus, lochia light, perineum intact.'),
        Observation(1, '10:00', '112/71', 90, 36.7, 17, 96, 'Alert', 0, 3,
                    'Four-hourly observations begun. Estimated blood loss 450\u202fmL at delivery; pad changed once, no ongoing loss.'),
        Observation(1, '14:00', '114/72', 86, 36.8, 16, 97, 'Alert', 0, 3,
                    'Baby fed at the breast. Paracetamol given and the perineal soreness is easing.'),
        Observation(1, '18:00', '116/74', 84, 36.7, 16, 97, 'Alert', 0, 2,
                    'Mobilised with help on the first attempt, then walked unaided. Lochia light.'),
        Observation(1, '22:00', '113/71', 82, 36.6, 16, 97, 'Alert', 0, 2,
                    'Settled for the night, a second feed taken, uterus firm.'),
        Observation(2, '02:00', '112/70', 80, 36.5, 15, 97, 'Alert', 0, 1,
                    'Slept between feeds, no fresh bleeding on the pad.'),
        Observation(2, '06:00', '114/72', 78, 36.6, 16, 98, 'Alert', 0, 1,
                    'Haemoglobin this morning 9.9\u202fg/dL. Eating and drinking normally.'),
        Observation(2, '10:00', '116/73', 78, 36.6, 16, 98, 'Alert', 0, 1,
                    'Discharged home with the baby on ferrous sulfate, postnatal review at six weeks.'),
    ),
    (
        DayOfFluids(1, 1500, 0, 1200, 450,
                    'Estimated blood loss 450\u202fmL at delivery, the largest of the three; oral fluids pushed.'),
        DayOfFluids(2, 1100, 0, 950, 50,
                    'Lochia light; the fluid chart was closed on discharge.'),
    ),
    (2,),
    (),
)

# Blessing, thirty-eight, the same delivery with 250 mL lost and a haemoglobin of 10.2. An uncomplicated birth with the uterus
# contracted, light lochia and an intact perineum is a single night, charted four-hourly
# through the day of the birth and once more on the discharge morning.
_PT000492 = AsTheStayWasWatched(
    'PT000492', 'train', 5, 1,
    (
        Observation(1, '06:00', '114/70', 87, 36.7, 16, 96, 'Alert', 0, 4,
                    'Delivered shortly before this round. Uterus well contracted at the umbilicus, lochia light, perineum intact.'),
        Observation(1, '10:00', '112/69', 84, 36.7, 16, 97, 'Alert', 0, 3,
                    'Four-hourly observations begun. Estimated blood loss 250\u202fmL at delivery, no ongoing loss.'),
        Observation(1, '14:00', '115/72', 82, 36.8, 17, 97, 'Alert', 0, 3,
                    'Baby fed at the breast with a good latch; paracetamol given.'),
        Observation(1, '18:00', '113/70', 79, 36.7, 16, 98, 'Alert', 0, 2,
                    'Walked to the bathroom unaided, lochia light.'),
        Observation(1, '22:00', '110/68', 77, 36.6, 16, 98, 'Alert', 0, 1,
                    'Settled for the night, uterus firm, a second feed taken.'),
        Observation(2, '02:00', '111/69', 76, 36.5, 16, 98, 'Alert', 0, 1,
                    'Slept between feeds, no fresh bleeding.'),
        Observation(2, '06:00', '113/70', 74, 36.6, 15, 98, 'Alert', 0, 1,
                    'Haemoglobin this morning 10.2\u202fg/dL. Eating breakfast, feels well.'),
        Observation(2, '10:00', '114/71', 73, 36.7, 15, 99, 'Alert', 0, 0,
                    'Discharged home with the baby, postnatal review arranged at six weeks.'),
    ),
    (
        DayOfFluids(1, 1300, 0, 1100, 250,
                    'Estimated blood loss 250\u202fmL at delivery; drinking freely afterwards.'),
        DayOfFluids(2, 1000, 0, 900, 50,
                    'Lochia light; the fluid chart was closed on discharge.'),
    ),
    (2,),
    (),
)

_PT000389 = AsTheStayWasWatched(
    'PT000389', 'train', 12, 2,
    (
        Observation(1, '06:00', '110/72', 88, 36.9, 17, 97, 'Alert', 1, 4,
                    'Delivered shortly before this round after induction for worsening pre-eclampsia. Uterus well contracted at the umbilicus, lochia light, perineum intact.'),
        Observation(1, '10:00', '138/89', 92, 36.9, 18, 97, 'Alert', 1, 3,
                    'Blood pressure rose to 138/89 on the four-hourly round; no headache, no visual disturbance, no epigastric pain. Estimated blood loss 500\u202fmL at delivery.'),
        Observation(1, '14:00', '134/86', 90, 37.0, 17, 97, 'Alert', 1, 3,
                    'Pressure easing without treatment; reflexes normal and urine output 90\u202fmL in the last hour. Baby fed at the breast.'),
        Observation(1, '18:00', '128/82', 86, 36.9, 16, 98, 'Alert', 0, 2,
                    'Walked to the bathroom unaided, lochia light, no calf tenderness.'),
        Observation(1, '22:00', '126/80', 84, 36.8, 16, 98, 'Alert', 0, 2,
                    'Settled for the night, a second feed taken, uterus firm.'),
        Observation(2, '06:00', '124/79', 80, 36.7, 16, 98, 'Alert', 0, 1,
                    'Haemoglobin this morning 11.4\u202fg/dL, needing no iron. Pressure settling without antihypertensive treatment.'),
        Observation(2, '14:00', '122/78', 78, 36.8, 16, 98, 'Alert', 0, 1,
                    'Blood pressure stable through the afternoon, no headache or visual symptoms, eating normally.'),
        Observation(2, '22:00', '120/76', 76, 36.7, 15, 98, 'Alert', 0, 1,
                    'Afebrile, lochia light, slept after the evening feed.'),
        Observation(3, '06:00', '118/75', 74, 36.7, 15, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, a blood-pressure review arranged in the community.'),
    ),
    (
        DayOfFluids(1, 1200, 500, 1250, 500,
                    'Blood loss 500\u202fmL at delivery; a 500\u202fmL crystalloid given and urine output watched hourly for the pre-eclampsia.'),
        DayOfFluids(2, 1600, 0, 1500, 50,
                    'Urine output satisfactory; intravenous access removed.'),
    ),
    (2,),
    (),
)

_PT000355 = AsTheStayWasWatched(
    'PT000355', 'train', 16, 3,
    (
        Observation(1, '06:00', '112/73', 80, 36.5, 19, 99, 'Alert', 1, 4,
                    'Delivered shortly before this round after induction for the eclamptic fit. Magnesium sulphate running; reflexes present, respiratory rate 19, urine output 80\u202fmL in the last hour.'),
        Observation(1, '10:00', '118/76', 86, 36.6, 18, 98, 'Alert', 1, 3,
                    'Magnesium sulphate continuing; reflexes present and no respiratory depression. Estimated blood loss 300\u202fmL, uterus well contracted, lochia light.'),
        Observation(1, '14:00', '122/78', 88, 36.7, 18, 98, 'Alert', 1, 3,
                    'Patellar reflexes present and urine output 70\u202fmL per hour. Baby fed at the breast. Looks pale; blood taken for a postnatal count in the morning.'),
        Observation(1, '18:00', '120/77', 86, 36.6, 17, 98, 'Alert', 1, 2,
                    'No further fits. Reflexes present, respiratory rate 17, lochia light.'),
        Observation(1, '22:00', '116/75', 84, 36.5, 17, 98, 'Alert', 0, 2,
                    'Settled for the night on magnesium sulphate, a second feed taken, uterus firm.'),
        Observation(2, '06:00', '114/74', 82, 36.6, 17, 98, 'Alert', 0, 2,
                    'Magnesium sulphate completed twenty-four hours after the last fit and stopped. Haemoglobin this morning 8.2\u202fg/dL; ferrous sulfate started.'),
        Observation(2, '14:00', '112/73', 84, 36.7, 18, 98, 'Alert', 0, 1,
                    'Pale but not breathless; walked to the bathroom with help. Lochia light.'),
        Observation(2, '22:00', '110/72', 82, 36.6, 17, 98, 'Alert', 0, 1,
                    'Afebrile, no headache or visual disturbance, slept after the evening feed.'),
        Observation(3, '06:00', '112/73', 80, 36.6, 17, 99, 'Alert', 0, 1,
                    'Walking unaided, eating well, blood pressure settled without treatment.'),
        Observation(3, '18:00', '110/72', 78, 36.7, 16, 99, 'Alert', 0, 1,
                    'No fits since admission; baby feeding well at the breast.'),
        Observation(4, '06:00', '112/72', 76, 36.6, 16, 99, 'Alert', 0, 0,
                    'Discharged home with the baby on iron, with blood-pressure and haemoglobin review arranged.'),
    ),
    (
        DayOfFluids(1, 800, 1500, 1600, 300,
                    'Magnesium sulphate and maintenance fluids; urine output watched hourly.'),
        DayOfFluids(2, 1600, 500, 1900, 50,
                    'Magnesium sulphate stopped; intravenous fluids reduced.'),
        DayOfFluids(3, 1900, 0, 1750, 50,
                    'Drinking freely; intravenous access removed.'),
    ),
    (2,),
    (),
)

_PT000348 = AsTheStayWasWatched(
    'PT000348', 'train', 19, 3,
    (
        Observation(1, '06:00', '114/73', 86, 36.8, 16, 96, 'Alert', 1, 5,
                    'Returned from theatre after the emergency caesarean for the eclamptic fit. Magnesium sulphate running; reflexes present, respiratory rate 16, catheter draining clear urine, wound dressing dry.'),
        Observation(1, '10:00', '120/78', 90, 36.9, 17, 96, 'Alert', 1, 5,
                    'Magnesium sulphate continuing; reflexes present and urine output 75\u202fmL per hour. Morphine given for wound pain.'),
        Observation(1, '14:00', '124/80', 88, 37.0, 17, 97, 'Alert', 1, 4,
                    'No further fits. Uterus well contracted at the umbilicus, lochia light, dressing clean and dry.'),
        Observation(1, '18:00', '122/79', 86, 36.9, 16, 97, 'Alert', 1, 4,
                    'Reflexes present, respiratory rate 16. Baby fed at the breast with help positioning around the wound.'),
        Observation(1, '22:00', '118/76', 84, 36.8, 16, 97, 'Alert', 0, 3,
                    'Settled for the night on magnesium sulphate; catheter draining well.'),
        Observation(2, '06:00', '116/75', 82, 36.8, 16, 97, 'Alert', 0, 3,
                    'Magnesium sulphate completed twenty-four hours after the last fit and stopped. Haemoglobin this morning 9.1\u202fg/dL. Catheter removed.'),
        Observation(2, '14:00', '114/74', 84, 36.9, 17, 98, 'Alert', 0, 3,
                    'Sat out of bed and walked a few steps with help; passed urine after the catheter came out.'),
        Observation(2, '22:00', '112/73', 82, 36.8, 16, 98, 'Alert', 0, 2,
                    'Afebrile, dressing dry, a second feed taken, no headache or visual disturbance.'),
        Observation(3, '06:00', '114/74', 80, 36.7, 16, 98, 'Alert', 0, 2,
                    'Walking to the bathroom unaided, wound clean and dry, eating normally.'),
        Observation(3, '18:00', '112/73', 78, 36.8, 16, 98, 'Alert', 0, 2,
                    'No fits since admission; blood pressure settled without treatment.'),
        Observation(4, '06:00', '112/72', 76, 36.7, 16, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, a wound review in five days and a postnatal review at six weeks.'),
    ),
    (
        DayOfFluids(1, 400, 2000, 1800, 250,
                    'Nil by mouth after theatre then sips; magnesium sulphate and maintenance fluids, catheterised.'),
        DayOfFluids(2, 1400, 1000, 2000, 50,
                    'Catheter removed; eating and drinking, intravenous fluids reduced.'),
        DayOfFluids(3, 1900, 0, 1700, 50,
                    'Drinking freely; intravenous access removed.'),
    ),
    (2,),
    (),
)

_PT000450 = AsTheStayWasWatched(
    'PT000450', 'train', 8, 3,
    (
        Observation(1, '06:00', '108/70', 84, 36.5, 18, 98, 'Alert', 1, 5,
                    'Returned from theatre after the emergency caesarean for the eclamptic fit. Magnesium sulphate running; reflexes present, respiratory rate 18, catheter draining clear urine.'),
        Observation(1, '10:00', '116/74', 88, 36.6, 18, 98, 'Alert', 1, 5,
                    'Magnesium sulphate continuing; reflexes present and urine output 85\u202fmL per hour. Wound dressing dry.'),
        Observation(1, '14:00', '120/77', 90, 36.7, 17, 98, 'Alert', 1, 4,
                    'No further fits. Uterus well contracted, lochia light. Morphine given for wound pain.'),
        Observation(1, '18:00', '118/76', 86, 36.6, 17, 98, 'Alert', 1, 4,
                    'Reflexes present, respiratory rate 17. Baby fed at the breast with help positioning.'),
        Observation(1, '22:00', '114/73', 84, 36.5, 17, 98, 'Alert', 0, 3,
                    'Settled for the night on magnesium sulphate; catheter draining well.'),
        Observation(2, '06:00', '112/72', 82, 36.6, 16, 98, 'Alert', 0, 3,
                    'Magnesium sulphate completed and stopped twenty-four hours after the last fit. Haemoglobin 9.5\u202fg/dL this morning. Catheter removed.'),
        Observation(2, '14:00', '110/71', 84, 36.7, 17, 99, 'Alert', 0, 3,
                    'Walked a few steps with help; passed urine after the catheter came out.'),
        Observation(2, '22:00', '112/72', 82, 36.6, 16, 99, 'Alert', 0, 2,
                    'Afebrile, dressing dry, a second feed taken, no headache.'),
        Observation(3, '06:00', '110/71', 80, 36.6, 16, 99, 'Alert', 0, 2,
                    'Walking unaided, wound clean and dry, eating normally.'),
        Observation(3, '18:00', '112/72', 78, 36.7, 16, 98, 'Alert', 0, 2,
                    'No fits since admission; blood pressure settled.'),
        Observation(4, '06:00', '110/70', 76, 36.6, 16, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, a wound review in five days.'),
    ),
    (
        DayOfFluids(1, 350, 1900, 1700, 250,
                    'Nil by mouth after theatre then sips; magnesium sulphate and maintenance fluids, catheterised.'),
        DayOfFluids(2, 1500, 900, 2000, 50,
                    'Catheter removed; oral intake building, intravenous fluids reduced.'),
        DayOfFluids(3, 2000, 0, 1850, 50,
                    'Drinking freely; intravenous access removed.'),
    ),
    (2,),
    (),
)

_PT000981 = AsTheStayWasWatched(
    'PT000981', 'train', 1, 3,
    (
        Observation(1, '06:00', '115/71', 85, 36.8, 18, 98, 'Alert', 0, 5,
                    'Returned from theatre after the emergency caesarean for worsening pre-eclampsia. Wound dressing dry, catheter draining clear urine, uterus well contracted.'),
        Observation(1, '10:00', '142/92', 90, 36.9, 18, 98, 'Alert', 1, 5,
                    'Blood pressure 142/92 on this round; no headache, no visual disturbance, no epigastric pain. Morphine given for wound pain.'),
        Observation(1, '14:00', '136/88', 88, 37.0, 17, 98, 'Alert', 1, 4,
                    'Pressure easing without treatment. Estimated blood loss 450\u202fmL at theatre; lochia light.'),
        Observation(1, '18:00', '130/84', 86, 36.9, 17, 98, 'Alert', 0, 4,
                    'Baby fed at the breast with help positioning around the wound. Catheter draining well.'),
        Observation(1, '22:00', '128/82', 84, 36.8, 16, 98, 'Alert', 0, 3,
                    'Settled for the night, dressing dry, no fresh lochia.'),
        Observation(2, '06:00', '126/80', 82, 36.8, 16, 98, 'Alert', 0, 3,
                    'Haemoglobin this morning 9.7\u202fg/dL; ferrous sulfate started. Catheter removed.'),
        Observation(2, '14:00', '124/79', 84, 36.9, 17, 98, 'Alert', 0, 3,
                    'Walked a few steps with help; passed urine after the catheter came out.'),
        Observation(2, '22:00', '122/78', 82, 36.8, 16, 99, 'Alert', 0, 2,
                    'Afebrile, dressing dry, a second feed taken.'),
        Observation(3, '06:00', '120/77', 80, 36.7, 16, 99, 'Alert', 0, 2,
                    'Walking to the bathroom unaided, wound clean and dry.'),
        Observation(3, '18:00', '118/76', 78, 36.8, 16, 99, 'Alert', 0, 2,
                    'Blood pressure settled without antihypertensive treatment.'),
        Observation(4, '06:00', '118/75', 76, 36.7, 15, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, a blood-pressure review in the community and a wound review in five days.'),
    ),
    (
        DayOfFluids(1, 300, 2100, 1700, 450,
                    'Nil by mouth after theatre then sips; maintenance fluids and catheterised, urine output watched for the pre-eclampsia.'),
        DayOfFluids(2, 1400, 800, 1950, 50,
                    'Catheter removed; eating and drinking, intravenous fluids reduced.'),
        DayOfFluids(3, 1800, 0, 1650, 50,
                    'Drinking freely; intravenous access removed.'),
    ),
    (2,),
    (),
)

_EV000314 = AsTheStayWasWatched(
    'EV000314', 'eval', 2, 3,
    (
        Observation(1, '06:00', '116/74', 78, 36.9, 18, 98, 'Alert', 0, 5,
                    'Returned from theatre after the emergency caesarean for worsening pre-eclampsia. Wound dressing dry, catheter draining clear urine, uterus well contracted at the umbilicus.'),
        Observation(1, '10:00', '138/90', 84, 37.0, 18, 98, 'Alert', 1, 5,
                    'Blood pressure 138/90 on this round; no headache, no visual disturbance, no epigastric pain. Analgesia given for wound pain.'),
        Observation(1, '14:00', '132/86', 82, 37.0, 17, 98, 'Alert', 1, 4,
                    'Pressure easing without treatment. Estimated blood loss 350\u202fmL at theatre; lochia light.'),
        Observation(1, '18:00', '128/82', 80, 36.9, 17, 98, 'Alert', 0, 4,
                    'Baby fed at the breast with help positioning around the wound.'),
        Observation(1, '22:00', '126/80', 78, 36.8, 16, 98, 'Alert', 0, 3,
                    'Settled for the night, dressing dry, catheter draining well.'),
        Observation(2, '06:00', '124/78', 76, 36.8, 16, 99, 'Alert', 0, 3,
                    'Haemoglobin this morning 10.8\u202fg/dL. Catheter removed.'),
        Observation(2, '14:00', '122/77', 78, 36.9, 17, 99, 'Alert', 0, 3,
                    'Walked a few steps with help; passed urine after the catheter came out.'),
        Observation(2, '22:00', '120/76', 76, 36.8, 16, 99, 'Alert', 0, 2,
                    'Afebrile, dressing dry, a second feed taken.'),
        Observation(3, '06:00', '118/75', 74, 36.7, 16, 99, 'Alert', 0, 2,
                    'Walking to the bathroom unaided, wound clean and dry, eating normally.'),
        Observation(3, '18:00', '118/74', 74, 36.8, 16, 99, 'Alert', 0, 2,
                    'Blood pressure settled without antihypertensive treatment.'),
        Observation(4, '06:00', '116/74', 72, 36.7, 15, 99, 'Alert', 0, 1,
                    'Discharged home with the baby, a blood-pressure review and a wound review arranged.'),
    ),
    (
        DayOfFluids(1, 350, 1900, 1650, 350,
                    'Nil by mouth after theatre then sips; maintenance fluids and catheterised.'),
        DayOfFluids(2, 1300, 700, 1800, 50,
                    'Catheter removed; eating and drinking, intravenous fluids reduced.'),
        DayOfFluids(3, 1700, 0, 1600, 50,
                    'Drinking freely; intravenous access removed.'),
    ),
    (2,),
    (),
)

_PT000127 = AsTheStayWasWatched(
    'PT000127', 'train', 11, 3,
    (
        Observation(1, '08:00', '98/70', 79, 36.9, 19, 95, 'Alert', 2, 7,
                    'Arrived with crushing central chest pain radiating to the left arm and jaw, diaphoretic and vomiting. ST elevation V1-V4. Aspirin, clopidogrel and tenecteplase given.'),
        Observation(1, '12:00', '102/72', 85, 36.8, 18, 96, 'Alert', 1, 4,
                    'Chest pain easing after thrombolysis; morphine given. Pulse 85, no arrhythmia on the monitor.'),
        Observation(1, '16:00', '106/74', 82, 36.7, 18, 97, 'Alert', 1, 3,
                    'Pain settling further; enoxaparin commenced twelve-hourly.'),
        Observation(1, '22:00', '108/76', 80, 36.6, 17, 97, 'Alert', 0, 2,
                    'Comfortable overnight, no further chest pain, monitor shows sinus rhythm.'),
        Observation(2, '06:00', '110/74', 76, 36.6, 16, 97, 'Alert', 0, 1,
                    'ST segments resolving on the morning tracing; pain free and morphine weaned.'),
        Observation(2, '12:00', '112/76', 74, 36.7, 16, 98, 'Alert', 0, 1,
                    'Sat out of bed with no chest pain on mild exertion.'),
        Observation(2, '18:00', '114/78', 72, 36.6, 16, 98, 'Alert', 0, 0,
                    'Pain free all day; dual antiplatelet, statin, beta-blocker and ACE inhibitor started.'),
        Observation(2, '22:00', '112/76', 72, 36.5, 16, 98, 'Alert', 0, 0,
                    'Settled for the night, no further pain, monitor unremarkable.'),
        Observation(3, '06:00', '114/78', 70, 36.6, 15, 98, 'Alert', 0, 0,
                    'Walked the corridor without chest pain or breathlessness.'),
        Observation(3, '12:00', '116/78', 70, 36.6, 15, 98, 'Alert', 0, 0,
                    'ST elevation resolved; fit for discharge on secondary prevention.'),
        Observation(3, '18:00', '116/80', 68, 36.6, 15, 99, 'Alert', 0, 0,
                    'Discharged home on dual antiplatelet therapy with cardiac rehabilitation arranged.'),
    ),
    (
        DayOfFluids(1, 800, 1000, 1500, 200,
                    'Vomited twice before arrival; maintenance fluids while nil by mouth for thrombolysis.'),
        DayOfFluids(2, 1600, 500, 1900, 0,
                    'Eating and drinking; intravenous fluids reduced.'),
        DayOfFluids(3, 1800, 0, 1650, 0,
                    'Drinking freely; cannula removed before discharge.'),
    ),
    (1, 2, 1, 1, 1),
    (

    ),
)

_PT000182 = AsTheStayWasWatched(
    'PT000182', 'train', 15, 3,
    (
        Observation(1, '08:00', '132/93', 92, 37.0, 14, 94, 'GCS 14', 4, 2,
                    'Admitted to intensive care with reduced urine output, breathlessness, vomiting and confusion. Bibasal crackles, asterixis, uraemic fetor and a pericardial rub. Potassium 6.3; calcium gluconate and insulin-dextrose given.'),
        Observation(1, '12:00', '136/90', 90, 36.9, 16, 94, 'GCS 14', 3, 2,
                    'Haemodialysis commenced through a temporary line; potassium to be rechecked after the first hour.'),
        Observation(1, '18:00', '134/88', 88, 36.8, 15, 95, 'GCS 15', 2, 1,
                    'Breathing easier after dialysis and furosemide, crackles reduced, less confused.'),
        Observation(1, '22:00', '136/86', 86, 36.8, 14, 95, 'Alert', 1, 1,
                    'Blood pressure 136/86, settled for the night, urine output improving.'),
        Observation(2, '06:00', '132/84', 84, 36.7, 14, 96, 'Alert', 0, 1,
                    'Oriented and no longer confused. Potassium within range after dialysis.'),
        Observation(2, '12:00', '130/82', 82, 36.8, 15, 96, 'Alert', 0, 0,
                    'Second dialysis session tolerated well, no cramps.'),
        Observation(2, '18:00', '128/82', 80, 36.7, 14, 96, 'Alert', 0, 0,
                    'Pericardial rub softer, asterixis gone, eating a light diet.'),
        Observation(2, '22:00', '130/84', 80, 36.6, 14, 97, 'Alert', 0, 0,
                    'Settled for the night with the fluid balance even.'),
        Observation(3, '06:00', '128/80', 78, 36.6, 14, 97, 'Alert', 0, 0,
                    'Volume status normalised, crackles cleared, weight down three kilograms from admission.'),
        Observation(3, '12:00', '126/80', 78, 36.7, 14, 97, 'Alert', 0, 0,
                    'Third dialysis session completed; urea and creatinine falling.'),
        Observation(3, '18:00', '126/78', 76, 36.6, 14, 98, 'Alert', 0, 0,
                    'Comfortable, for the renal ward with outpatient dialysis arranged.'),
    ),
    (
        DayOfFluids(1, 600, 300, 400, 1800,
                    'Oliguric on admission; 1.8\u202fL removed by haemodialysis.'),
        DayOfFluids(2, 1000, 200, 900, 1200,
                    'Second dialysis session, 1.2\u202fL removed; urine output returning.'),
        DayOfFluids(3, 1400, 0, 1300, 800,
                    'Third dialysis session, 800\u202fmL removed; volume status normalised.'),
    ),
    (1, 1, 1),
    (

    ),
    # Now that the panels carry a day, the five figures the day 1 prose quotes against them follow
    # the panel, which the timeline highlights quote to the digit and which two later visits cite
    # as her baseline creatinine. The potassium of 6.3 against 6.4 is inside the twentieth the
    # corpus rounds by, so it is left where it is.
    restated=(
        ('daily_notes', 'urea 28.4\u202fmmol/L', 'urea 20.8\u202fmmol/L'),
        ('daily_notes', 'haemoglobin 6.4\u202fg/dL', 'haemoglobin 9.1\u202fg/dL'),
        ('daily_notes', 'ACR 46\u202fmg/mmol', 'ACR 50\u202fmg/mmol'),
        ('assessment', 'creatinine 486\u202f\u00b5mol/L', 'creatinine 583\u202f\u00b5mol/L'),
        ('assessment', 'anaemia (Hb 6.4\u202fg/dL)', 'anaemia (Hb 9.1\u202fg/dL)'),
    ),
)

_PT000438 = AsTheStayWasWatched(
    'PT000438', 'train', 11, 5,
    (
        Observation(1, '08:00', '85/50', 130, 38.5, 24, 96, 'GCS 13', 7, None,
                    'Intubated and ventilated after a rapid decline in conscious level. Central line placed, urine output 30\u202fmL per hour. Saline bolus of a litre given, activated charcoal 50 g by nasogastric tube, N-acetylcysteine started.'),
        Observation(1, '11:00', '88/54', 126, 38.4, 23, 96, 'Sedated, ventilated', 7, None,
                    'Second half of the bolus running; still requiring volume.'),
        Observation(1, '14:00', '92/56', 122, 38.2, 22, 97, 'Sedated, ventilated', 6, None,
                    'Blood pressure improving after resuscitation. Lactate 2.6, pH 7.31, transaminases markedly raised.'),
        Observation(1, '20:00', '98/60', 116, 37.9, 20, 97, 'Sedated, ventilated', 5, None,
                    'Maintenance fluids at 100\u202fmL per hour; urine output 45\u202fmL per hour.'),
        Observation(2, '02:00', '102/64', 110, 37.6, 18, 98, 'Sedated, ventilated', 4, None,
                    'Haemodynamics steadier overnight; the gas shows the acidosis correcting.'),
        Observation(2, '08:00', '106/66', 104, 37.3, 18, 98, 'Sedated, ventilated', 3, None,
                    'Transaminases plateaued on the twelve-hourly check and bilirubin is stable.'),
        Observation(2, '20:00', '108/68', 100, 37.0, 17, 98, 'GCS 14', 2, 2,
                    'Sedation lightened, rousable and following commands; extubated this evening.'),
        Observation(3, '08:00', '110/70', 94, 36.9, 17, 98, 'Alert', 1, 2,
                    'Breathing on her own after extubation. Liver enzymes falling, no encephalopathy.'),
        Observation(3, '14:00', '112/70', 92, 36.8, 17, 98, 'Alert', 1, 2,
                    'Sitting out of bed, oriented, no asterixis.'),
        Observation(3, '20:00', '112/72', 90, 36.8, 16, 99, 'Alert', 0, 1,
                    'Taking oral fluids with the nausea controlled by ondansetron.'),
        Observation(4, '08:00', '114/74', 86, 36.8, 16, 99, 'Alert', 0, 1,
                    'Transaminases halved from the peak; a transplant consult is not required.'),
        Observation(4, '14:00', '114/74', 84, 36.8, 16, 99, 'Alert', 0, 1,
                    'Walked to the bathroom with one nurse; appetite returning.'),
        Observation(4, '20:00', '114/72', 84, 36.7, 16, 99, 'Alert', 0, 1,
                    'Eating a light diet and mobilising with help.'),
        Observation(5, '08:00', '116/74', 80, 36.7, 15, 99, 'Alert', 0, 0,
                    'Liver function near normal; stepped down from intensive care.'),
    ),
    (
        DayOfFluids(1, 1000, 2500, 1800, 300,
                    "The record's own ledger for this day: input 3,500\u202fmL, output 2,100\u202fmL, net positive 1,400\u202fmL."),
        DayOfFluids(2, 600, 2200, 2000, 200,
                    'Nasogastric losses settling; still largely on intravenous fluids.'),
        DayOfFluids(3, 1400, 1000, 2100, 100,
                    'Extubated and drinking; intravenous fluids halved.'),
        DayOfFluids(4, 1800, 500, 2000, 0,
                    'Eating and drinking, intravenous fluids stopped in the evening.'),
        DayOfFluids(5, 2000, 0, 1850, 0,
                    'Oral intake alone; ready for the ward.'),
    ),
    (1, 1, 1, 1),
    (
        ('daily_notes',
         '08:00 – Patient intubated and mechanically ventilated after rapid decline in GCS to 13.',
         'Day 1, 08:00 – Patient intubated and mechanically ventilated after rapid decline in GCS to 13.'),

    ),
)

_PT000038 = AsTheStayWasWatched(
    'PT000038', 'train', 6, 3,
    (
        Observation(1, '08:00', '74/46', 115, 37.1, 20, 96, 'Responds to voice', 6, None,
                    "Arrived with cold mottled skin, capillary refill over four seconds, sunken eyes and no urine passed. Two large-bore cannulae sited and Ringer's lactate 30\u202fmL/kg begun over thirty minutes."),
        Observation(1, '09:00', '88/54', 108, 37.0, 20, 97, 'Responds to voice', 4, None,
                    'First 30\u202fmL/kg given; peripheral pulses palpable and capillary refill three seconds. The 70\u202fmL/kg phase is running.'),
        Observation(1, '12:00', '96/60', 100, 37.0, 19, 98, 'Alert', 2, 2,
                    'Rehydration completed, passed 150\u202fmL of urine, alert and asking for oral fluids.'),
        Observation(1, '18:00', '100/64', 96, 36.9, 18, 98, 'Alert', 1, 2,
                    'Stools less frequent, taking oral rehydration solution, azithromycin given.'),
        Observation(1, '22:00', '102/66', 92, 36.8, 18, 98, 'Alert', 0, 1,
                    'Settled for the night with normal skin turgor and urine output of 1\u202fmL/kg per hour.'),
        Observation(2, '06:00', '104/68', 88, 36.8, 17, 98, 'Alert', 0, 1,
                    'Potassium replaced by mouth with no cramps; stool frequency falling.'),
        Observation(2, '14:00', '106/70', 86, 36.9, 17, 98, 'Alert', 0, 1,
                    'Eating a light diet and drinking freely; bicarbonate corrected on the morning gas.'),
        Observation(2, '22:00', '104/68', 84, 36.8, 16, 99, 'Alert', 0, 0,
                    'Comfortable, two formed stools today, no vomiting.'),
        Observation(3, '06:00', '106/70', 82, 36.7, 16, 99, 'Alert', 0, 0,
                    'Urine output normal, electrolytes corrected, walking unaided.'),
        Observation(3, '14:00', '108/72', 80, 36.8, 16, 99, 'Alert', 0, 0,
                    'Tolerating a full diet; urea and creatinine falling toward normal.'),
        Observation(3, '18:00', '108/70', 78, 36.7, 15, 99, 'Alert', 0, 0,
                    'For discharge with oral rehydration advice and hygiene teaching for the family.'),
    ),
    (
        DayOfFluids(1, 500, 4050, 900, 2500,
                    "Ringer's lactate 30\u202fmL/kg then 70\u202fmL/kg; profuse stool losses weighed."),
        DayOfFluids(2, 2200, 500, 1600, 900,
                    'Oral rehydration taking over from the drip.'),
        DayOfFluids(3, 2400, 0, 1800, 400,
                    'Oral intake alone; stools formed.'),
    ),
    (1, 1, 1),
    (

    ),
)

_EV000111 = AsTheStayWasWatched(
    'EV000111', 'eval', 2, 3,
    (
        Observation(1, '08:00', '81/47', 125, 39.3, 43, 96, 'GCS 11', 5, None,
                    'Brought in by a parent after three days of fever, rigors, vomiting and dark urine. Deeply jaundiced, severely pale, acidotic breathing, catheterised with reduced urine output. Artesunate 38.4 mg intravenously started.'),
        Observation(1, '12:00', '84/50', 120, 38.8, 38, 97, 'GCS 12', 4, None,
                    'Temperature falling after paracetamol and the breathing is less laboured. Four-hourly glucose 5.1\u202fmmol/L.'),
        Observation(1, '18:00', '86/52', 116, 38.2, 34, 97, 'GCS 13', 3, None,
                    'More responsive and taking sips. Urine still dark but the output is improving.'),
        Observation(1, '22:00', '88/54', 112, 37.9, 32, 98, 'GCS 14', 2, None,
                    'Settled overnight; the second artesunate dose given.'),
        Observation(2, '02:00', '88/54', 110, 37.6, 30, 98, 'GCS 14', 1, None,
                    'Slept between observations, temperature 37.6, breathing settled.'),
        Observation(2, '06:00', '90/56', 108, 37.4, 30, 98, 'Alert', 1, 2,
                    'Awake and recognising her mother; parasitaemia falling on the morning film.'),
        Observation(2, '14:00', '92/58', 104, 37.1, 28, 98, 'Alert', 0, 2,
                    'Drinking and taking small feeds; the urine is clearing.'),
        Observation(2, '22:00', '92/56', 104, 36.9, 26, 98, 'Alert', 0, 1,
                    'Afebrile this evening and the jaundice is less marked.'),
        Observation(3, '06:00', '94/58', 103, 36.8, 26, 99, 'Alert', 0, 1,
                    'Parasites cleared from the blood film; the oral course started.'),
        Observation(3, '14:00', '94/60', 102, 36.8, 24, 99, 'Alert', 0, 0,
                    "Playing on her mother's lap, eating, urine output normal."),
        Observation(3, '18:00', '96/60', 102, 36.9, 24, 99, 'Alert', 0, 0,
                    'Oral course completed; for discharge with a follow-up film arranged.'),
    ),
    (
        DayOfFluids(1, 200, 700, 350, 150,
                    'Catheterised; maintenance fluids with four-hourly glucose checks.'),
        DayOfFluids(2, 600, 400, 700, 50,
                    'Drinking; intravenous fluids reduced.'),
        DayOfFluids(3, 900, 0, 800, 0,
                    'Feeding normally; catheter removed.'),
    ),
    (1, 1, 1, 1),
    (

    ),
)

_PT000183x17 = AsTheStayWasWatched(
    'PT000183', 'train', 17, 4,
    (
        Observation(1, '08:00', '155/95', 115, 37.2, 22, 96, 'Alert', 3, 2,
                    'Admitted with oliguria under 200\u202fmL in twenty-four hours, pitting oedema to the knees, nausea and weakness. Potassium 6.7 and creatinine 4.9; calcium gluconate, insulin and dextrose given.'),
        Observation(1, '12:00', '150/92', 108, 37.1, 20, 96, 'Alert', 2, 2,
                    'Haemodialysis started; telemetry shows no arrhythmia and electrolytes are six-hourly.'),
        Observation(1, '18:00', '146/90', 102, 37.0, 19, 97, 'Alert', 2, 1,
                    'Potassium falling after dialysis; passed 120\u202fmL of urine this afternoon.'),
        Observation(1, '22:00', '140/88', 98, 36.9, 18, 97, 'Alert', 1, 1,
                    'Blood pressure down to 140/88 after dialysis; the oedema is unchanged.'),
        Observation(2, '02:00', '140/86', 96, 36.9, 18, 97, 'Alert', 1, 1,
                    'Slept between rounds; no breathlessness lying flat.'),
        Observation(2, '06:00', '138/86', 94, 36.9, 18, 97, 'Alert', 1, 1,
                    'Urine output 350\u202fmL over the day. A second dialysis session is planned.'),
        Observation(2, '14:00', '136/86', 90, 37.0, 18, 97, 'Alert', 0, 1,
                    'Second dialysis completed; nausea settled and she is eating a renal diet.'),
        Observation(2, '22:00', '134/84', 88, 36.8, 17, 98, 'Alert', 0, 0,
                    'Comfortable overnight with the oedema down to mid-calf.'),
        Observation(3, '06:00', '132/84', 86, 36.8, 17, 98, 'Alert', 0, 0,
                    'Potassium 5.1 and the urine output is improving further.'),
        Observation(3, '12:00', '130/84', 86, 36.9, 17, 98, 'Alert', 0, 0,
                    'Walked the corridor without breathlessness.'),
        Observation(3, '18:00', '130/82', 84, 36.9, 16, 98, 'Alert', 0, 0,
                    'Third dialysis; oedema to the ankles and the weight is down two kilograms.'),
        Observation(4, '06:00', '128/80', 82, 36.7, 16, 98, 'Alert', 0, 0,
                    'Potassium under 5.0 and the creatinine is falling; dialysis held today.'),
        Observation(4, '18:00', '128/82', 80, 36.8, 16, 98, 'Alert', 0, 0,
                    'For the renal ward with outpatient follow-up; the diclofenac is stopped permanently.'),
    ),
    (
        DayOfFluids(1, 300, 2200, 350, 950,
                    "The record's own ledger for this day: intake 2.5\u202fL, output 1.3\u202fL of which 350\u202fmL urine."),
        DayOfFluids(2, 800, 1200, 350, 1600,
                    'Second dialysis session; urine output still poor.'),
        DayOfFluids(3, 1200, 600, 700, 1200,
                    'Third dialysis; urine output returning.'),
        DayOfFluids(4, 1600, 0, 1300, 200,
                    'No dialysis today; passing urine freely.'),
    ),
    (1, 1, 1),
    (

    ),
)

_PT000967 = AsTheStayWasWatched(
    'PT000967', 'train', 1, 3,
    (
        Observation(1, '08:00', '101/64', 85, 39.5, 26, 96, 'Responds to voice', 4, None,
                    'Presented after three days of fever, vomiting, weakness, breathlessness and increasing drowsiness. Very pale and tachypnoeic with a flow murmur, bedside glucose 2.1\u202fmmol/L. Dextrose 10% and intravenous artesunate started.'),
        Observation(1, '10:00', '104/66', 92, 38.9, 24, 97, 'Alert', 3, None,
                    'Glucose 5.4 after the dextrose; hourly checks continuing and blood crossmatched for packed cells.'),
        Observation(1, '14:00', '106/68', 96, 38.4, 22, 97, 'Alert', 2, 2,
                    'First unit of packed cells running, tolerated well with no fever spike.'),
        Observation(1, '20:00', '108/70', 92, 37.9, 20, 98, 'Alert', 1, 2,
                    'Second unit given; less breathless and sitting up.'),
        Observation(2, '06:00', '110/70', 88, 37.4, 19, 98, 'Alert', 1, 1,
                    'Glucose stable overnight without dextrose; parasitaemia falling on the morning film.'),
        Observation(2, '14:00', '112/72', 84, 37.1, 18, 98, 'Alert', 0, 1,
                    'Haemoglobin up after transfusion; eating and drinking.'),
        Observation(2, '22:00', '112/70', 82, 36.9, 17, 98, 'Alert', 0, 1,
                    'Afebrile this evening; the third artesunate dose given.'),
        Observation(3, '06:00', '114/72', 78, 36.8, 17, 99, 'Alert', 0, 0,
                    'Parasites cleared; the oral artemisinin combination started.'),
        Observation(3, '14:00', '116/74', 76, 36.8, 16, 99, 'Alert', 0, 0,
                    'Walking unaided with no breathlessness and a normal glucose.'),
        Observation(3, '18:00', '116/72', 74, 36.7, 16, 99, 'Alert', 0, 0,
                    'For discharge once the oral course is complete, with his blood-pressure treatment resumed.'),
    ),
    (
        DayOfFluids(1, 600, 1750, 1200, 300,
                    'Dextrose and maintenance fluids with two units of packed cells; vomited twice early.'),
        DayOfFluids(2, 1800, 500, 1900, 50,
                    'Drinking freely; intravenous fluids reduced.'),
        DayOfFluids(3, 2200, 0, 1950, 0,
                    'Oral intake alone; cannula removed.'),
    ),
    (1, 1, 1, 1, 1),
    (

    ),
)

_PT000504 = AsTheStayWasWatched(
    'PT000504', 'train', 1, 5,
    (
        Observation(1, '08:00', '90/55', 108, 38.5, 22, 94, 'Alert', 4, 8,
                    "Admitted with constant epigastric pain radiating to the back, repeated vomiting and a distended tender abdomen with periumbilical bruising. Ringer's lactate 1000\u202fmL eight-hourly begun with morphine and ondansetron."),
        Observation(1, '11:00', '92/58', 106, 38.4, 22, 94, 'Alert', 4, 8,
                    'Still requiring volume; urine output 40\u202fmL per hour.'),
        Observation(1, '14:00', '96/60', 102, 38.3, 21, 95, 'Alert', 3, 7,
                    'Pain a little easier on morphine. Lipase markedly raised, white count up, C-reactive protein high.'),
        Observation(1, '20:00', '100/64', 98, 38.0, 20, 95, 'Alert', 2, 6,
                    'Goal-directed fluids continuing with urine output 55\u202fmL per hour.'),
        Observation(2, '06:00', '104/66', 94, 37.7, 19, 96, 'Alert', 2, 5,
                    'Haemodynamics improved overnight; the abdomen is still distended but less tender.'),
        Observation(2, '14:00', '106/68', 92, 37.5, 18, 96, 'Alert', 1, 5,
                    'Nil by mouth continuing on intravenous fluids with the nausea controlled.'),
        Observation(2, '22:00', '108/70', 90, 37.3, 18, 96, 'Alert', 1, 4,
                    'Comfortable between morphine doses.'),
        Observation(3, '06:00', '110/70', 88, 37.1, 18, 97, 'Alert', 0, 4,
                    'Repeat imaging today showed no necrosis; the pain is improving.'),
        Observation(3, '12:00', '110/72', 86, 37.0, 18, 97, 'Alert', 0, 4,
                    'Sitting out of bed for the first time.'),
        Observation(3, '18:00', '112/72', 86, 37.0, 17, 97, 'Alert', 0, 3,
                    'Started on sips of clear fluid and tolerated them without vomiting.'),
        Observation(4, '06:00', '114/74', 82, 36.9, 17, 97, 'Alert', 0, 3,
                    'Abdomen softer with bowel sounds returned; a light diet introduced.'),
        Observation(4, '18:00', '114/72', 80, 36.8, 16, 98, 'Alert', 0, 2,
                    'Weight stable at 77 kg and the morphine is reduced.'),
        Observation(5, '06:00', '116/74', 78, 36.8, 16, 98, 'Alert', 0, 2,
                    'Pain score 2 out of 10; eating a light diet and mobilising.'),
        Observation(5, '14:00', '116/76', 76, 36.7, 16, 98, 'Alert', 0, 2,
                    'Stable for step-down from intensive care.'),
    ),
    (
        DayOfFluids(1, 0, 3500, 2100, 1600,
                    "The record's own ledger for this day: intake 3,500\u202fmL, output 3,700\u202fmL of which 2,100\u202fmL urine."),
        DayOfFluids(2, 0, 3000, 2000, 800,
                    'Nil by mouth; goal-directed fluids continuing.'),
        DayOfFluids(3, 400, 2500, 2100, 600,
                    'Sips of clear fluid started; intravenous fluids reduced.'),
        DayOfFluids(4, 1200, 1500, 2200, 300,
                    'Light diet; intravenous fluids halved again.'),
        DayOfFluids(5, 1800, 500, 2000, 200,
                    'Eating and drinking; the drip is down to a holding rate.'),
    ),
    (1, 1, 1, 1, 1),
    (

    ),
)

_PT000751 = AsTheStayWasWatched(
    'PT000751', 'train', 2, 3,
    (
        Observation(1, '08:00', '100/60', 115, 38.5, 30, 96, 'Alert', 4, 2,
                    'Arrived by ambulance profoundly dehydrated with dry mucous membranes and Kussmaul respirations. Glucose 34\u202fmmol/L; a saline litre given then 125\u202fmL per hour, with insulin at 8 units per hour.'),
        Observation(1, '11:00', '104/64', 108, 38.2, 28, 96, 'Alert', 3, 2,
                    'Glucose down to 24 and the potassium replaced. Urine output 120\u202fmL in three hours.'),
        Observation(1, '14:00', '108/66', 102, 37.9, 26, 97, 'Alert', 2, 2,
                    'Glucose 16 and dextrose 5% started alongside the insulin; fluids kept cautious for the kidneys.'),
        Observation(1, '20:00', '112/70', 96, 37.5, 22, 97, 'Alert', 1, 1,
                    'The anion gap is closing and ketones are falling; less distressed and talking comfortably.'),
        Observation(2, '02:00', '114/72', 92, 37.2, 20, 97, 'Alert', 1, 1,
                    'Potassium 3.6 after replacement with the glucose steady on the dextrose.'),
        Observation(2, '08:00', '116/74', 88, 37.0, 18, 98, 'Alert', 0, 1,
                    'Gap closed and ketones negative; changed to subcutaneous insulin with breakfast.'),
        Observation(2, '16:00', '118/74', 84, 36.9, 18, 98, 'Alert', 0, 0,
                    'Eating and drinking; the creatinine is returning to his raised baseline.'),
        Observation(2, '22:00', '116/72', 82, 36.8, 17, 98, 'Alert', 0, 0,
                    'Comfortable overnight with a glucose of 9 before bed.'),
        Observation(3, '06:00', '118/76', 80, 36.8, 16, 98, 'Alert', 0, 0,
                    'Afebrile, fasting glucose 8 and no ketones; walking to the bathroom unaided.'),
        Observation(3, '14:00', '120/76', 78, 36.7, 16, 99, 'Alert', 0, 0,
                    'For the ward with diabetes education and his usual glargine resumed.'),
    ),
    (
        DayOfFluids(1, 200, 2500, 900, 400,
                    'A litre of saline then 125\u202fmL per hour, kept cautious on account of the kidneys.'),
        DayOfFluids(2, 1200, 1000, 1800, 100,
                    'Eating and drinking; the insulin infusion stopped.'),
        DayOfFluids(3, 1600, 0, 1500, 50,
                    'Oral intake alone; cannula removed.'),
    ),
    (1, 1, 1, 1, 1, 1),
    (
        ('daily_notes',
         'Patient arrived by ambulance in severe distress.',
         'Day 1: Patient arrived by ambulance in severe distress.'),

    ),
)

_PT000169x13 = AsTheStayWasWatched(
    'PT000169', 'train', 13, 3,
    (
        Observation(1, '08:00', '95/58', 115, 37.2, 28, 96, 'Alert', 4, 2,
                    'Arrived by ambulance after a night of extreme thirst, vomiting and rapid breathing. Kussmaul respirations and dry mucous membranes; glucose 31.2, pH 7.02, bicarbonate 10. A saline litre then 250\u202fmL per hour with an insulin infusion.'),
        Observation(1, '12:00', '100/62', 108, 37.1, 26, 96, 'Alert', 3, 2,
                    'Glucose down to 15 and potassium 3.2 replaced with 20\u202fmmol. Breathing less laboured.'),
        Observation(1, '18:00', '104/66', 100, 37.0, 22, 97, 'Alert', 2, 1,
                    'Glucose 12 with dextrose 5% added; the anion gap is narrowing and the vomiting has stopped.'),
        Observation(1, '22:00', '108/70', 94, 36.9, 20, 97, 'Alert', 1, 1,
                    'Comfortable, with potassium 3.8 after replacement.'),
        Observation(2, '06:00', '112/72', 90, 36.8, 18, 98, 'Alert', 0, 1,
                    'Acidosis resolved with bicarbonate 14; changed to subcutaneous insulin with breakfast.'),
        Observation(2, '14:00', '114/74', 86, 36.9, 18, 98, 'Alert', 0, 0,
                    'Eating and drinking with the glucose steady on the new regimen.'),
        Observation(2, '22:00', '112/72', 84, 36.8, 17, 98, 'Alert', 0, 0,
                    'Settled overnight with a glucose of 9.'),
        Observation(3, '06:00', '114/74', 82, 36.7, 16, 98, 'Alert', 0, 0,
                    'Fasting glucose 8 and no ketones; walking unaided.'),
        Observation(3, '14:00', '116/76', 80, 36.7, 16, 99, 'Alert', 0, 0,
                    'For discharge, enrolled in the low-cost insulin programme with education on not omitting doses.'),
    ),
    (
        DayOfFluids(1, 0, 3500, 1500, 700,
                    "The record's own ledger for this day: 3.5\u202fL in, 2.2\u202fL out of which 1.5\u202fL urine."),
        DayOfFluids(2, 1400, 1000, 1900, 100,
                    'Eating and drinking; the insulin infusion stopped.'),
        DayOfFluids(3, 1800, 0, 1600, 50,
                    'Oral intake alone; cannula removed.'),
    ),
    (1, 1, 1, 1),
    (

    ),
)

_PT000169x14 = AsTheStayWasWatched(
    'PT000169', 'train', 14, 5,
    (
        Observation(1, '08:00', '110/70', 110, 38.8, 22, 95, 'Alert', 3, 6,
                    'Arrived febrile at 38.8°C with a bilateral pleural rub, severe swelling of the wrists, elbows and knees and mild peripheral oedema. Methylprednisolone 1 g, cyclophosphamide 500 mg and saline started.'),
        Observation(1, '14:00', '112/72', 104, 38.2, 21, 96, 'Alert', 2, 5,
                    'Fever easing after the first steroid pulse; the pleuritic pain is less on deep breathing.'),
        Observation(1, '20:00', '114/74', 100, 37.8, 20, 96, 'Alert', 2, 5,
                    'Joint swelling unchanged; passing urine adequately.'),
        Observation(2, '06:00', '116/74', 96, 37.4, 19, 96, 'Alert', 1, 4,
                    'Second methylprednisolone pulse. Creatinine steady and the urine is still frothy.'),
        Observation(2, '14:00', '118/76', 94, 37.1, 18, 97, 'Alert', 1, 4,
                    'Pleural rub quieter; the wrists are less swollen and he can grip.'),
        Observation(2, '22:00', '116/74', 92, 36.9, 18, 97, 'Alert', 0, 3,
                    'Comfortable overnight; pantoprazole and calcium started alongside the steroid.'),
        Observation(3, '06:00', '118/76', 88, 36.8, 17, 97, 'Alert', 0, 3,
                    'Third and last methylprednisolone pulse; the creatinine is beginning to fall.'),
        Observation(3, '18:00', '120/78', 86, 36.8, 17, 97, 'Alert', 0, 2,
                    'Afebrile all day; the knees are still swollen but he is walking a few steps.'),
        Observation(4, '06:00', '122/78', 84, 36.7, 16, 98, 'Alert', 0, 2,
                    'Changed to oral prednisolone; proteinuria reducing on the morning sample.'),
        Observation(4, '18:00', '122/80', 82, 36.8, 16, 98, 'Alert', 0, 2,
                    'Mobilising with a frame and the appetite is returning.'),
        Observation(5, '06:00', '124/80', 80, 36.7, 16, 98, 'Alert', 0, 1,
                    'Creatinine down toward baseline and the joints are much improved.'),
        Observation(5, '14:00', '124/78', 78, 36.7, 16, 98, 'Alert', 0, 1,
                    'Walking unaided; seen on the rheumatology ward round.'),
        Observation(5, '20:00', '122/78', 78, 36.6, 15, 99, 'Alert', 0, 1,
                    'For discharge on oral prednisolone with a cyclophosphamide schedule arranged.'),
    ),
    (
        DayOfFluids(1, 0, 2500, 1300, 0,
                    "The record's own ledger for this day: 2.5\u202fL in, 1.3\u202fL out, net positive 1.2\u202fL."),
        DayOfFluids(2, 800, 2000, 2100, 100,
                    'Taking sips alongside the drip.'),
        DayOfFluids(3, 1400, 1000, 2000, 50,
                    'Eating a light diet; intravenous fluids halved.'),
        DayOfFluids(4, 1800, 500, 2000, 0,
                    'Oral intake building; the drip is down to a holding rate.'),
        DayOfFluids(5, 2000, 0, 1850, 0,
                    'Oral intake alone; cannula removed.'),
    ),
    (1, 1, 1, 1, 1),
    (

    ),
)

_PT000169x16 = AsTheStayWasWatched(
    'PT000169', 'train', 16, 2,
    (
        Observation(1, '08:00', '95/60', 115, 36.8, 30, 96, 'Alert', 4, 2,
                    'Arrived with nausea, vomiting, confusion and Kussmaul respirations. Glucose 35; a saline litre then 250\u202fmL per hour with insulin at 7 units per hour.'),
        Observation(1, '12:00', '100/64', 108, 36.9, 28, 96, 'Alert', 3, 2,
                    'Glucose 28 and potassium 3.3 replaced with 20\u202fmmol; less confused.'),
        Observation(1, '18:00', '104/68', 100, 36.8, 24, 97, 'Alert', 2, 1,
                    'Glucose 22 and the vomiting settled after ondansetron.'),
        Observation(1, '22:00', '108/70', 94, 36.8, 21, 97, 'Alert', 1, 1,
                    'Glucose 15 with the gap closing; taking sips.'),
        Observation(2, '06:00', '112/72', 88, 36.7, 18, 98, 'Alert', 0, 1,
                    'Anion gap closed at 12; changed to subcutaneous insulin with breakfast.'),
        Observation(2, '12:00', '114/74', 86, 36.8, 18, 98, 'Alert', 0, 0,
                    'Tolerating oral fluids and a light diet.'),
        Observation(2, '20:00', '114/72', 84, 36.7, 17, 98, 'Alert', 0, 0,
                    'Glucose steady; education given on the low-cost insulin programme.'),
        Observation(3, '06:00', '116/74', 82, 36.7, 16, 98, 'Alert', 0, 0,
                    'For discharge with advice against the home remedies that delayed his care.'),
    ),
    (
        DayOfFluids(1, 0, 3500, 800, 1200,
                    "The record's own ledger for this day: 3.5\u202fL in, 2.0\u202fL out of which 800\u202fmL urine."),
        DayOfFluids(2, 1600, 500, 1800, 100,
                    'Eating and drinking; the insulin infusion stopped.'),
    ),
    (1, 1, 1, 1),
    (

    ),
)

_PT000817 = AsTheStayWasWatched(
    'PT000817', 'train', 1, 2,
    (
        Observation(1, '08:00', '87/53', 113, 37.2, 24, 97, 'Responds to voice', 6, None,
                    "Arrived lethargic and unable to drink, with very sunken eyes, a skin pinch returning very slowly and a weak thready pulse. Ringer's lactate 30\u202fmL/kg begun over thirty minutes."),
        Observation(1, '09:00', '100/62', 104, 37.1, 22, 98, 'Responds to voice', 4, None,
                    'First 1,581\u202fmL given; the pulse is fuller and the eyes less sunken. The 70\u202fmL/kg phase is running.'),
        Observation(1, '12:00', '108/68', 96, 37.0, 20, 98, 'Alert', 2, 1,
                    'Rehydration completed and she passed urine for the first time. Taking oral rehydration salts.'),
        Observation(1, '18:00', '112/70', 90, 36.9, 19, 98, 'Alert', 1, 1,
                    'Stools less frequent and less watery; doxycycline given as a single dose.'),
        Observation(1, '22:00', '114/72', 86, 36.8, 18, 98, 'Alert', 0, 1,
                    'Settled for the night with normal skin turgor and the cramps gone.'),
        Observation(2, '06:00', '116/74', 82, 36.8, 17, 98, 'Alert', 0, 0,
                    'Urine output normal overnight; drinking oral rehydration salts after each stool.'),
        Observation(2, '14:00', '118/76', 80, 36.9, 16, 99, 'Alert', 0, 0,
                    'Eating a light diet, two formed stools today and no vomiting.'),
        Observation(3, '06:00', '118/74', 78, 36.8, 16, 99, 'Alert', 0, 0,
                    'For discharge with household chlorination advice and hand-hygiene teaching.'),
    ),
    (
        DayOfFluids(1, 900, 5270, 1200, 3800,
                    "Ringer's lactate 30\u202fmL/kg then 70\u202fmL/kg against profuse rice-water stools."),
        DayOfFluids(2, 2400, 500, 1700, 900,
                    'Oral rehydration taking over; stools settling.'),
    ),
    (1, 1),
    (

    ),
)

_PT000505 = AsTheStayWasWatched(
    'PT000505', 'train', 1, 5,
    (
        Observation(1, '08:00', '136/85', 82, 37.2, 16, 98, 'GCS 12', 2, 6,
                    'Admitted after a blow to the left side of the head with a lucid interval then progressive headache, vomiting and drowsiness. GCS 12, right-sided weakness grade 3, left pupil sluggish. Mannitol given and taken to theatre.'),
        Observation(1, '12:00', '132/82', 78, 37.0, 14, 99, 'GCS 13', 1, 5,
                    'Returned from a left temporoparietal craniotomy with the clot evacuated and two units transfused. Pupils now equal and reactive.'),
        Observation(1, '16:00', '128/80', 76, 36.9, 14, 99, 'GCS 14', 1, 5,
                    'Neurological observations hourly; right-sided power improving to grade 4.'),
        Observation(1, '22:00', '126/78', 74, 36.8, 14, 99, 'GCS 15', 0, 4,
                    'Fully orientated; wound drain 80\u202fmL and the dressing is dry. Levetiracetam started.'),
        Observation(2, '06:00', '124/78', 72, 36.8, 14, 99, 'Alert', 0, 4,
                    'No seizures overnight; power grade 4 plus on the right and walking with help.'),
        Observation(2, '14:00', '126/80', 74, 36.9, 15, 98, 'Alert', 0, 3,
                    'Drain removed after 200\u202fmL in total; the wound is clean.'),
        Observation(2, '22:00', '124/78', 72, 36.8, 14, 99, 'Alert', 0, 3,
                    'Headache controlled on paracetamol; eating normally.'),
        Observation(3, '08:00', '122/76', 70, 36.7, 14, 99, 'Alert', 0, 2,
                    'Power equal on both sides and no headache on sitting up.'),
        Observation(3, '20:00', '122/78', 72, 36.8, 14, 99, 'Alert', 0, 2,
                    'Mobilising independently on the ward.'),
        Observation(4, '08:00', '120/76', 70, 36.7, 14, 99, 'Alert', 0, 1,
                    'Wound healing with no fever spikes since surgery.'),
        Observation(4, '20:00', '122/76', 70, 36.8, 14, 99, 'Alert', 0, 1,
                    'No seizures; levetiracetam continuing twice daily.'),
        Observation(5, '08:00', '120/74', 68, 36.7, 14, 99, 'Alert', 0, 1,
                    'Neurologically intact; for discharge with head-injury advice.'),
        Observation(5, '14:00', '120/76', 68, 36.7, 14, 99, 'Alert', 0, 0,
                    'Discharged home on levetiracetam with a neurosurgical review in two weeks.'),
    ),
    (
        DayOfFluids(1, 1000, 1500, 2100, 200,
                    "The record's own ledger for this day: 2,500\u202fmL in, 2,300\u202fmL out of which 200\u202fmL from the wound drain."),
        DayOfFluids(2, 1800, 500, 2000, 100,
                    'Drain removed; eating and drinking.'),
        DayOfFluids(3, 2200, 0, 2000, 0,
                    'Oral intake alone; cannula removed.'),
        DayOfFluids(4, 2000, 0, 1850, 0,
                    'Drinking freely.'),
        DayOfFluids(5, 1800, 0, 1700, 0,
                    'Fluid chart closed before discharge.'),
    ),
    (1, 1, 1, 1),
    (

    ),
)

_PT000183x16 = AsTheStayWasWatched(
    'PT000183', 'train', 16, 7,
    (
        Observation(1, '08:00', '150/90', 108, 38.8, 24, 96, 'Alert', 3, 7,
                    'Admitted with trismus under two centimetres, sustained generalised spasms and fever. Tetanus immune globulin 5000 IU and toxoid given; metronidazole and diazepam started.'),
        Observation(1, '14:00', '158/96', 116, 38.6, 26, 95, 'Alert', 4, 8,
                    'Spasm triggered by movement and settled with diazepam; the pressure and pulse rose with it.'),
        Observation(1, '20:00', '146/88', 104, 38.4, 22, 96, 'Alert', 3, 7,
                    'Quieter between spasms in a darkened side room, tolerating sips.'),
        Observation(2, '06:00', '152/92', 110, 38.2, 24, 96, 'Alert', 3, 7,
                    'Two spasms overnight, both settling with diazepam; the trismus is unchanged.'),
        Observation(2, '18:00', '144/86', 100, 37.9, 21, 96, 'Alert', 2, 6,
                    'Fewer spasms today and she is taking blended food.'),
        Observation(3, '06:00', '156/94', 112, 38.0, 23, 96, 'Alert', 3, 6,
                    'Autonomic swings overnight with the pressure up to 156/94 during a spasm.'),
        Observation(3, '18:00', '140/84', 96, 37.6, 20, 97, 'Alert', 2, 5,
                    'A calmer afternoon; the mouth opening is now three centimetres.'),
        Observation(4, '06:00', '142/86', 94, 37.4, 19, 97, 'Alert', 2, 5,
                    'One spasm overnight. Creatinine steady at her raised baseline.'),
        Observation(4, '18:00', '136/82', 90, 37.2, 18, 97, 'Alert', 1, 4,
                    'Sitting out of bed and swallowing more comfortably.'),
        Observation(5, '06:00', '134/82', 88, 37.0, 18, 97, 'Alert', 1, 4,
                    'No spasms for eighteen hours; the diazepam is reduced.'),
        Observation(5, '18:00', '132/80', 86, 36.9, 17, 98, 'Alert', 0, 3,
                    'Eating soft food with a mouth opening of four centimetres.'),
        Observation(6, '06:00', '130/80', 84, 36.8, 17, 98, 'Alert', 0, 3,
                    'Spasm-free overnight; metronidazole continuing.'),
        Observation(6, '18:00', '128/78', 82, 36.8, 16, 98, 'Alert', 0, 2,
                    'Walking to the bathroom with one nurse.'),
        Observation(7, '06:00', '128/80', 80, 36.7, 16, 98, 'Alert', 0, 2,
                    'No spasms for two days and the rigidity is much reduced.'),
        Observation(7, '14:00', '126/78', 78, 36.7, 16, 98, 'Alert', 0, 1,
                    'Mobilising independently; the antibiotic course is complete.'),
        Observation(7, '20:00', '126/76', 78, 36.7, 16, 98, 'Alert', 0, 1,
                    'For discharge tomorrow with the booster schedule explained.'),
        Observation(8, '06:00', '124/76', 76, 36.6, 16, 99, 'Alert', 0, 1,
                    'Discharged home with tetanus boosters arranged and wound-care advice.'),
    ),
    (
        DayOfFluids(1, 300, 1200, 800, 0,
                    "The record's own ledger for this day: 1,500\u202fmL in, 800\u202fmL of urine out, no nasogastric loss."),
        DayOfFluids(2, 600, 1500, 1350, 100,
                    'Blended food started alongside the drip.'),
        DayOfFluids(3, 900, 1400, 1400, 100,
                    'Swallowing better; intravenous fluids reduced.'),
        DayOfFluids(4, 1400, 1000, 1800, 100,
                    'Eating soft food; the drip is down to a holding rate.'),
        DayOfFluids(5, 1800, 600, 1950, 50,
                    'Oral intake taking over.'),
        DayOfFluids(6, 2100, 0, 1750, 50,
                    'Oral intake alone; cannula removed.'),
        DayOfFluids(7, 2200, 0, 1900, 50,
                    'Eating and drinking normally.'),
    ),
    (1, 1, 1, 1),
    (

    ),
)

_PT000511 = AsTheStayWasWatched(
    'PT000511', 'train', 1, 7,
    (
        Observation(1, '08:00', '120/76', 110, 39.2, 22, 96, 'Alert', 3, 7,
                    'Brought from home after ten days of step-wise fever, headache, abdominal discomfort, constipation and intermittent confusion. Febrile, toxic and dehydrated with a distended, guarded abdomen. Ceftriaxone 2 g and a saline litre given.'),
        Observation(1, '14:00', '116/72', 114, 39.5, 23, 96, 'Alert', 4, 7,
                    'Temperature peaked at 39.5°C; the abdomen remains distended and a surgical review was requested.'),
        Observation(1, '20:00', '118/74', 108, 38.9, 22, 96, 'Alert', 3, 6,
                    'Maintenance saline at 150\u202fmL per hour, nil by mouth pending the surgical opinion.'),
        Observation(2, '06:00', '120/76', 104, 38.6, 21, 97, 'Alert', 2, 6,
                    'Ultrasound showed free fluid but no definite perforation; managed without surgery for now.'),
        Observation(2, '18:00', '118/74', 100, 38.2, 20, 97, 'Alert', 2, 5,
                    'Guarding less marked and she passed flatus; vomited once this morning.'),
        Observation(3, '06:00', '116/74', 98, 37.9, 19, 97, 'Alert', 1, 5,
                    'No vomiting since yesterday and the abdomen is softer.'),
        Observation(3, '18:00', '118/76', 96, 37.6, 19, 97, 'Alert', 1, 4,
                    'Started on sips of clear fluid, tolerated without pain.'),
        Observation(4, '06:00', '116/74', 92, 37.4, 18, 98, 'Alert', 1, 4,
                    'Afebrile for the first morning; bowel sounds have returned.'),
        Observation(4, '18:00', '118/76', 90, 37.2, 18, 98, 'Alert', 0, 3,
                    'A light diet introduced and tolerated.'),
        Observation(5, '06:00', '114/72', 86, 37.0, 17, 98, 'Alert', 0, 3,
                    'The blood culture confirmed Salmonella Typhi; ceftriaxone continuing.'),
        Observation(5, '18:00', '116/74', 84, 36.9, 17, 98, 'Alert', 0, 2,
                    'Eating and drinking with a soft, non-tender abdomen.'),
        Observation(6, '06:00', '114/74', 82, 36.8, 17, 98, 'Alert', 0, 2,
                    'Afebrile two days and the weight is back to 53 kg.'),
        Observation(6, '18:00', '116/76', 80, 36.8, 16, 98, 'Alert', 0, 1,
                    'Mobilising independently on the ward.'),
        Observation(7, '06:00', '114/72', 78, 36.7, 16, 99, 'Alert', 0, 1,
                    'No fever and no abdominal pain; the perforation never declared itself.'),
        Observation(7, '14:00', '116/74', 78, 36.8, 16, 99, 'Alert', 0, 1,
                    'Oral step-down planned and the surgical team are happy to discharge.'),
        Observation(7, '20:00', '114/72', 76, 36.7, 16, 99, 'Alert', 0, 0,
                    'For discharge tomorrow with the antibiotic course to finish at home.'),
        Observation(8, '06:00', '116/74', 76, 36.7, 16, 99, 'Alert', 0, 0,
                    'Discharged home to complete the course, with advice to return if the pain comes back.'),
    ),
    (
        DayOfFluids(1, 0, 2500, 800, 150,
                    "The record's ledger, read as this day's: 2,500\u202fmL in, 800\u202fmL of urine and 150\u202fmL of stool out."),
        DayOfFluids(2, 400, 2200, 1500, 200,
                    'Nil by mouth easing to sips; one vomit.'),
        DayOfFluids(3, 900, 1800, 1900, 150,
                    'Sips of clear fluid; intravenous fluids reduced.'),
        DayOfFluids(4, 1500, 1000, 2000, 100,
                    'Light diet introduced.'),
        DayOfFluids(5, 2000, 500, 2100, 50,
                    'Eating and drinking; the drip is down to a holding rate.'),
        DayOfFluids(6, 2200, 0, 1950, 50,
                    'Oral intake alone; cannula removed.'),
        DayOfFluids(7, 2300, 0, 2050, 50,
                    'Eating and drinking normally.'),
    ),
    (1, 1, 1, 1, 1),
    (

    ),
)

_PT000406 = AsTheStayWasWatched(
    'PT000406', 'train', 23, 7,
    (
        Observation(1, '08:00', '119/76', 77, 36.9, 16, 98, 'Alert', 0, 0,
                    'Admitted severely agitated and disinhibited after several nights without sleep, with grandiose delusions and poor oral intake. Olanzapine 5 mg started.'),
        Observation(1, '14:00', '126/80', 84, 36.9, 17, 98, 'Alert', 0, 0,
                    'Pacing the ward and intrusive with other patients; took only a few mouthfuls of lunch.'),
        Observation(1, '22:00', '122/78', 80, 36.8, 16, 98, 'Alert', 0, 0,
                    'Slept about two hours after the olanzapine, then awake and talking rapidly.'),
        Observation(2, '08:00', '118/74', 76, 36.8, 16, 98, 'Alert', 0, 0,
                    'Still pressured but less intrusive; ate half a breakfast.'),
        Observation(2, '20:00', '120/76', 78, 36.9, 16, 98, 'Alert', 0, 0,
                    'Calmer this evening and accepted the medication without argument.'),
        Observation(3, '08:00', '116/72', 74, 36.8, 16, 98, 'Alert', 0, 0,
                    'Slept six hours; speech slower and the grandiose themes less insistent.'),
        Observation(3, '20:00', '118/74', 76, 36.8, 16, 98, 'Alert', 0, 0,
                    'Ate a full supper and sat with family during visiting.'),
        Observation(4, '08:00', '112/70', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'Slept seven hours. Postural pressure checked on standing with no dizziness.'),
        Observation(4, '20:00', '116/74', 74, 36.8, 16, 98, 'Alert', 0, 0,
                    'Engaging in ward activities with no disinhibited behaviour today.'),
        Observation(5, '08:00', '114/72', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'Eating regular meals and accepting that he has been unwell.'),
        Observation(5, '20:00', '118/76', 74, 36.8, 16, 98, 'Alert', 0, 0,
                    'Mood level; discussed the overspending with his family.'),
        Observation(6, '08:00', '116/74', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'Slept through the night; weight steady and the bloods repeated.'),
        Observation(6, '20:00', '116/72', 72, 36.8, 16, 98, 'Alert', 0, 0,
                    'No grandiosity today and discharge planning discussed.'),
        Observation(7, '08:00', '118/74', 70, 36.7, 16, 98, 'Alert', 0, 0,
                    'Settled, insight improving and keen to go home.'),
        Observation(7, '14:00', '116/74', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'Family taught the early warning signs of relapse.'),
        Observation(7, '20:00', '118/74', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'For discharge tomorrow on olanzapine with weekly review.'),
        Observation(8, '08:00', '118/74', 72, 36.7, 16, 98, 'Alert', 0, 0,
                    'Discharged home with family supervision and an outpatient appointment in a week.'),
    ),
    (
        DayOfFluids(1, 600, 500, 900, 0,
                    'Poor oral intake on admission; a litre of saline offered over the day.'),
        DayOfFluids(2, 1200, 0, 1100, 0,
                    'Drinking without prompting; the drip stopped.'),
        DayOfFluids(3, 1800, 0, 1650, 0,
                    'Eating full meals.'),
        DayOfFluids(4, 2000, 0, 1850, 0,
                    'Intake and output settled.'),
        DayOfFluids(5, 2100, 0, 1900, 0,
                    'Eating and drinking normally.'),
        DayOfFluids(6, 2000, 0, 1800, 0,
                    'No concerns; the chart kept for the weight record.'),
        DayOfFluids(7, 2100, 0, 1950, 0,
                    'Fluid chart closed before discharge.'),
    ),
    (1, 1, 1, 1, 1, 1, 6),
    (
        ('hospital_course_narrative',
         'Treated with olanzapine 5 mg; mood settled over 3 weeks on olanzapine with restored sleep and improving insight.',
         'Treated with olanzapine 5 mg. On day 1 he slept about two hours and remained disinhibited; by day 3 he was sleeping six hours with the pressured speech easing; from day 5 he was eating regular meals and accepting that he had been unwell, and he went home on day 8. His mood settled over 3 weeks on olanzapine, with restored sleep and improving insight.'),
        ('discharge_condition',
         'Stable, eating and mobilising independently',
         'Stable, eating and mobilising independently (BP 118/74\u202fmmHg, PR 72\u202fbpm, RR 16/min, Temp 36.7°C, SpO2 98%)'),
    ),
)

# PT000507, whose note is headed "Day 5 of ICU admission" and whose stored snapshot held that
# day's figures rather than an arrival. Thirty per cent of the body surface, mixed depth, anterior
# trunk and both arms, 61.5 kg: the Parkland volume the record itself orders is 4 x 61.5 x 30 =
# 7,380 mL, which is the 3,690 over the first eight hours and 3,690 over the next sixteen its
# medication highlights name. The arrival is what a burn of that size arrives with -- tachycardic,
# cool and in pain before resuscitation -- and day 5 holds the figures the note quotes, to the
# digit, including the pulse of 54 it reports. The airway is patent on arrival and intubated later
# the same day, because day 5 says he is "no longer intubated".
_PT000507 = AsTheStayWasWatched(
    'PT000507', 'train', 1, 5,
    (
        Observation(1, '06:00', '104/68', 124, 36.2, 26, 96, 'Alert', 7, 8,
                    'Arrived with partial and full-thickness burns of the anterior trunk and both arms, 30% of the body surface by Lund-Browder chart. Airway patent, no circumferential burns. Ringer\'s lactate and intravenous morphine started, urinary catheter inserted, burns dressed with silver sulfadiazine.'),
        Observation(1, '14:00', '100/62', 128, 36.6, 28, 95, 'Alert', 7, 7,
                    'First eight hours of Ringer\'s lactate complete. Intubated and ventilated for airway protection as facial and upper-chest oedema increased.'),
        Observation(1, '22:00', '108/70', 118, 37.1, 18, 99, 'GCS 6 (E1V1M4)', 6, None,
                    'Sedated and ventilated, second phase of the Parkland volume running. Urine output 1.0 mL/kg/hr.'),
        Observation(2, '06:00', '112/74', 112, 37.4, 16, 99, 'GCS 6 (E1V1M4)', 5, None,
                    'Resuscitation volume finished overnight and maintenance fluids started. Dressings changed, silver sulfadiazine reapplied, no signs of infection.'),
        Observation(2, '14:00', '116/76', 108, 37.6, 16, 98, 'GCS 6 (E1V1M4)', 5, None,
                    'Temperature highest of the stay with no other sign of sepsis. Blankets and warmed fluids continued for heat lost through the burn.'),
        Observation(2, '22:00', '118/78', 104, 37.2, 15, 99, 'GCS 6 (E1V1M4)', 4, None,
                    'Settled on the ventilator, passing urine freely, no new organ dysfunction.'),
        Observation(3, '06:00', '120/80', 98, 37.0, 15, 99, 'GCS 6 (E1V1M4)', 3, None,
                    'Electrolytes and renal function drawn with the full blood count this morning.'),
        Observation(3, '14:00', '124/82', 94, 37.3, 16, 98, 'GCS 6 (E1V1M4)', 3, None,
                    'Dressings intact, wounds clean. Nasogastric feeding established and absorbed.'),
        Observation(3, '22:00', '126/84', 88, 36.9, 15, 99, 'GCS 6 (E1V1M4)', 2, None,
                    'Stable overnight, pressure areas cared for, limbs elevated.'),
        Observation(4, '06:00', '128/86', 82, 36.8, 16, 98, 'drowsy', 2, 4,
                    'Sedation lightened for a weaning trial; opens eyes and follows commands, coughing on the tube.'),
        Observation(4, '14:00', '130/88', 72, 37.0, 17, 98, 'Alert', 1, 3,
                    'Extubated to room air. Speaking, swallowing safely, saturations held through the afternoon.'),
        Observation(4, '22:00', '132/90', 66, 36.9, 16, 98, 'Alert', 1, 3,
                    'Breathing comfortably on room air, sitting out of bed for the first time.'),
        Observation(5, '06:00', '134/94', 54, 37.0, 16, 98, 'Alert', 1, 2,
                    'Spontaneously breathing on room air with a patent airway. Pain 2 out of 10 on morphine 5 mg every six hours. Tetanus-diphtheria toxoid given. Dressings intact, no signs of infection.'),
        Observation(5, '14:00', '132/90', 58, 36.8, 16, 98, 'Alert', 1, 2,
                    'Serum albumin repeated; wounds reviewed with the burns team and the dressing plan continued.'),
        Observation(5, '22:00', '130/88', 62, 36.9, 15, 99, 'Alert', 0, 1,
                    'Eating, drinking and mobilising to the chair. Analgesia to be reviewed for a step down in the morning.'),
    ),
    (
        DayOfFluids(1, 0, 7380, 1450, 2300,
                    'Parkland resuscitation, 3,690 mL over the first eight hours and 3,690 over the next sixteen; evaporative losses from 30% of the body surface.'),
        DayOfFluids(2, 0, 4200, 1900, 2100,
                    'Maintenance fluids with nasogastric water; losses still high through the burn.'),
        DayOfFluids(3, 200, 3400, 2000, 1900,
                    'Nasogastric feeding started and intravenous fluids reduced.'),
        DayOfFluids(4, 1000, 2600, 2050, 1700,
                    'Drinking after extubation; intravenous fluids weaned.'),
        DayOfFluids(5, 1000, 2500, 1800, 850,
                    'Intake 3,500 mL and output 2,650 mL over the day, a balance of +850 mL.'),
    ),
    (1, 1, 2, 2, 4),
    (
        ('daily_notes', 'Urine output 0.8 mL/kg/hr (adequate)',
         'Urine output 1.2 mL/kg/hr (adequate)'),
    ),
    ('134/94', 54, 37.0, 16, 98),
    ('Vital signs within normal limits for age',
     'Tachycardic at 124 bpm on arrival, blood pressure 104/68 mmHg, temperature 36.2 C'),
)


AS_THE_STAY_WAS_WATCHED: Tuple[AsTheStayWasWatched, ...] = (
    _PT000486, _PT000050, _PT000376, _PT000492,
    _PT000389, _PT000355, _PT000348, _PT000450, _PT000981, _EV000314,
    _PT000127, _PT000182, _PT000438, _PT000038, _EV000111,
    _PT000183x17, _PT000967, _PT000504, _PT000751,
    _PT000169x13, _PT000169x14, _PT000169x16,
    _PT000817, _PT000505,
    _PT000183x16, _PT000511, _PT000406,
    _PT000507,
)


def the_arrival_round_matches(snapshot: Dict[str, Any], first: Observation) -> bool:
    """Whether a chart's first round holds the arrival observations, as all 1,660 others do.

    Args:
        snapshot: The visit's own `vitals`.
        first: The first round written for it.

    Returns:
        Whether every charted vital agrees to the digit.
    """
    charted = as_a_round(first)["vitals"]
    return all(str(charted.get(name)) == str(snapshot.get(name)) for name in CHARTED_VITALS)


def the_stay_settled(event: Dict[str, Any], row: AsTheStayWasWatched) -> bool:
    """Write one admission's chart, fluid chart, stay length, lab days and prose, in place.

    Args:
        event: The visit, corrected in place.
        row: The apparatus written for it.

    Returns:
        Whether anything was written, which is `False` once the chart is already there.

    Raises:
        ValueError: If the chart would not open on the arrival the record holds, if the rounds do
            not cover the stay, if a lab day is not a day the chart holds, or if a clause the
            prose rewrites is not there exactly once.
    """
    if event.get("observation_chart"):
        return False
    if row.snapshot_was:
        the_arrival_restored(event, row)
    if not the_arrival_round_matches(event.get("vitals") or {}, row.rounds[0]):
        msg = f"{row.mrn} visit {row.at}: the first round is not the arrival the record holds"
        raise ValueError(msg)
    charted_days = the_days_the_rounds_number(row)
    if charted_days not in (list(range(1, row.nights + 1)), list(range(1, row.nights + 2))):
        msg = (f"{row.mrn} visit {row.at}: the rounds cover {charted_days}, which is neither "
               f"day 1 to day {row.nights} nor the discharge morning after it")
        raise ValueError(msg)
    body = (event.get("note") or {}).get("note") or {}
    for field, was, instead in row.prose:
        standing = str(body.get(field) or "")
        if standing.count(was) != 1:
            msg = (f"{row.mrn} visit {row.at}: {field} holds the clause "
                   f"{standing.count(was)} times, not once")
            raise ValueError(msg)
        body[field] = standing.replace(was, instead, 1)
    event["length_of_stay_days"] = row.nights
    event["observation_chart"] = [as_a_round(one) for one in row.rounds]
    event["fluid_balance"] = [as_a_day(one) for one in row.fluids]
    return True


def the_days_the_rounds_number(row: AsTheStayWasWatched) -> List[int]:
    """The days a row's rounds number, which are the days its panels may be drawn on."""
    return sorted({one.day for one in row.rounds})


def the_restatements_written(event: Dict[str, Any], row: AsTheStayWasWatched) -> bool:
    """Write a figure a charted stay's note restates against its own panel, in place.

    Separate from `prose`, which is written with the chart: several of those clauses append to the
    sentence they anchor on, so writing them twice would compound them. A restatement replaces a
    figure with another figure, so it can be read for whether it has already been written and a
    stay that was charted long ago can still take one.

    Args:
        event: The visit, corrected in place.
        row: The apparatus written for it.

    Returns:
        Whether any figure was written.

    Raises:
        ValueError: If a clause is not in its field exactly once.
    """
    body = (event.get("note") or {}).get("note") or {}
    written = 0
    for field, was, instead in row.restated:
        standing = str(body.get(field) or "")
        if instead in standing:
            continue
        if standing.count(was) != 1:
            msg = (f"{row.mrn} visit {row.at}: {field} holds {was!r} "
                   f"{standing.count(was)} times, not once")
            raise ValueError(msg)
        body[field] = standing.replace(was, instead, 1)
        written += 1
    return bool(written)


def the_lab_days_written(event: Dict[str, Any], row: AsTheStayWasWatched) -> bool:
    """Date a stay's panels to the days its own chart numbers, in place.

    A stay that was already charted can still have undated panels, so this is written whether or
    not the chart is.

    Args:
        event: The visit, corrected in place.
        row: The apparatus written for it.

    Returns:
        Whether a day was written, which is `False` once the panels carry one.

    Raises:
        ValueError: If the row does not name one day per panel, or names a day the chart does not
            number.
    """
    panels = event.get("lab_results") or []
    if not row.panel_days or all(panel.get("day") for panel in panels):
        return False
    charted = the_days_the_rounds_number(row)
    if len(panels) != len(row.panel_days) or any(day not in charted for day in row.panel_days):
        msg = (f"{row.mrn} visit {row.at}: {len(row.panel_days)} lab days for {len(panels)} "
               f"panels, against a chart numbering {charted}")
        raise ValueError(msg)
    for panel, day in zip(panels, row.panel_days):
        panel["day"] = day
    return True


def the_arrival_restored(event: Dict[str, Any], row: AsTheStayWasWatched) -> bool:
    """Write the arrival a stay's chart opens on over a snapshot dated to a later day, in place.

    Args:
        event: The visit, corrected in place.
        row: The apparatus written for it, carrying the figures being replaced.

    Returns:
        Whether the snapshot was written.

    Raises:
        ValueError: If the snapshot holds neither the figures measured nor the arrival's.
    """
    snapshot = event.get("vitals") or {}
    arrival = as_a_round(row.rounds[0])["vitals"]
    if all(str(snapshot.get(name)) == str(arrival[name]) for name in CHARTED_VITALS):
        return False
    standing = tuple(str(snapshot.get(name)) for name in CHARTED_VITALS)
    if standing != tuple(str(one) for one in row.snapshot_was):
        msg = (f"{row.mrn} visit {row.at}: the snapshot reads {standing}, neither the figures "
               f"measured nor the arrival its chart opens on")
        raise ValueError(msg)
    snapshot.update(arrival)
    return True


def the_highlight_written(patient: Dict[str, Any], row: AsTheStayWasWatched) -> bool:
    """Write the timeline's account of a snapshot that has been corrected, in place.

    Args:
        patient: The patient, corrected in place.
        row: The apparatus written for their stay, carrying the highlight.

    Returns:
        Whether the highlight was written.

    Raises:
        ValueError: If the timeline has no entry for the stay, or does not hold the old
            highlight exactly once.
    """
    was, instead = row.highlight
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != row.at:
            continue
        highlights = (entry.get("key_highlights") or {}).get("vitals_highlights") or []
        if instead in highlights:
            return False
        if highlights.count(was) != 1:
            msg = (f"{row.mrn} event {row.at}: the timeline holds {was!r} "
                   f"{highlights.count(was)} times, not once")
            raise ValueError(msg)
        highlights[highlights.index(was)] = instead
        return True
    msg = f"{row.mrn}: no timeline entry for event {row.at}"
    raise ValueError(msg)


def _the_visit(charts: Dict[str, Any], row: AsTheStayWasWatched) -> Dict[str, Any]:
    """The visit a row addresses, by its own event index.

    Raises:
        ValueError: If the cohort no longer holds it.
    """
    event = next((one for one in charts.get(row.mrn) or []
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    if event is None:
        msg = f"No visit {row.at} of {row.mrn}"
        raise ValueError(msg)
    return event


def _charts(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's unwatched admissions the chart the rest of the corpus keeps."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in (one for one in AS_THE_STAY_WAS_WATCHED if one.cohort == cohort):
        event = _the_visit(charts, row)
        for label, written in (("an admission given the chart it was watched on",
                                the_stay_settled(event, row)),
                               ("a panel dated to the day its stay drew it",
                                the_lab_days_written(event, row)),
                               ("a note restating the figure its own panel holds",
                                the_restatements_written(event, row))):
            if written:
                counted[label] = counted.get(label, 0) + 1
    if counted and not dry_run:
        write(path, charts)
    return counted


def _profiles(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Write one cohort's timeline accounts of a corrected snapshot.

    Raises:
        ValueError: If a measured patient is no longer in the cohort.
    """
    path = DATA_DIR / PROFILE_FILES[cohort]
    patients = read(path)
    written = 0
    for row in (one for one in AS_THE_STAY_WAS_WATCHED
                if one.cohort == cohort and one.highlight):
        patient = next((one for one in patients if str(one.get("mrn_no")) == row.mrn), None)
        if patient is None:
            msg = f"No patient {row.mrn}"
            raise ValueError(msg)
        written += the_highlight_written(patient, row)
    if written and not dry_run:
        write(path, patients)
    return {"a timeline describing the arrival it now holds": written} if written else {}


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Correct one cohort's charts and the timelines that describe them."""
    return {**_charts(cohort, dry_run), **_profiles(cohort, dry_run)}


def main() -> None:
    """Let every admission show the chart its own stay was watched on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
