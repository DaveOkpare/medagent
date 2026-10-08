"""
Gives a pregnancy the record carries past term the delivery it never had.

Eleven records reach thirty-four weeks or more, or record an eclamptic fit, and then carry on for
months with no birth anywhere. PT000178 is seen at thirteen, seventeen, thirty and thirty-five weeks
with a pre-eclampsia, and attends six more times without delivering. PT000061 has eclampsia twice
and never gives birth. A record that simply stops after a term pregnancy has lost nothing -- the
patient is still pregnant on the day the record ends -- but one that goes on attending is missing
the single most important thing that happened to her.

So each gets the delivery its own obstetrics implies. An eclampsia is delivered within two days,
because delivering is the treatment; a pre-eclampsia near term is delivered within the fortnight it
would be induced in; an otherwise well pregnancy at thirty-six weeks goes to term. The infant, the
blood loss, the mode and the haemoglobin afterwards all vary with the record they belong to, so no
two of the eleven births read alike.

Usage:
    python src/sampling/let_the_pregnancy_reach_its_delivery.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

A_DELIVERY = re.compile(r"\bdeliver|normal labour|caesarean|c-?section|obstructed labour|"
                        r"vaginal birth|live ?birth|stillbirth|second stage|puerper|postpartum", re.I)
A_GESTATION = re.compile(r"(\d{1,2})\s*(?:\+\d)?\s*weeks?['’\s‐‑‒–—-]{0,4}(?:of\s+)?gestation", re.I)
# A fit, not the pre-eclampsia that precedes one: "pre-eclampsia" ends in the same word, and reading
# it as a fit made every pre-eclamptic record deliver under magnesium.
ECLAMPSIA = re.compile(r"(?<![a-z-])eclampsia\b", re.I)
PRE_ECLAMPSIA = re.compile(r"pre-?eclampsia", re.I)
# A visit the coding says is about the pregnancy. A gestation mentioned in the prose of a visit
# coded for something else is background, or a plan, and not where a delivery follows from.
AN_ANTENATAL_VISIT = re.compile(r"pregnan|eclampsia|antenatal|gestation|obstetric|gravid", re.I)
# Whether a visit already knows about the pregnancy, in its coding or in what it wrote down.
A_PREGNANCY_IS_MENTIONED = re.compile(r"pregnan|gestation|antenatal|gravid|obstetric|deliver|"
                                      r"puerper|postpartum|live ?birth|caesarean", re.I)
# A pregnancy is not knowable before the first missed period, so a visit earlier than this is not
# silent about it, it simply predates knowing.
A_PREGNANCY_IS_KNOWABLE_AFTER_DAYS = 35.0
# When antenatal care starts, which is what a visit before then can and cannot say.
BOOKING_HAPPENS_AT_WEEKS = 12
# The one fact a visit inside a pregnancy was missing, before booking and after it.
BEFORE_SHE_IS_BOOKED = (" A urine pregnancy test taken today is positive and by dates she is "
                        "{weeks} weeks pregnant; antenatal booking has been arranged.")
ONCE_SHE_IS_BOOKED = (" By dates she is {weeks} weeks pregnant; the pregnancy is being followed at "
                      "the antenatal clinic and no obstetric concern was raised today.")
# A pregnancy is at term from here, and this is the gestation an induction aims for.
A_PREGNANCY_IS_AT_TERM_FROM_WEEKS = 34
A_BABY_IS_BORN_AT_WEEKS = 39
DAYS_IN_A_WEEK = 7
# How soon each presentation is delivered. An eclamptic fit is delivered because delivering is the
# treatment; a pre-eclampsia near term is induced within the fortnight.
A_FIT_IS_DELIVERED_WITHIN_DAYS = 2
A_PRE_ECLAMPSIA_IS_DELIVERED_WITHIN_DAYS = 14
# A delivery written into a record has to leave at least this long before the visit after it, so the
# birth does not land on top of the visit that follows it.
A_BIRTH_NEEDS_DAYS_CLEAR = 2
# A delivery that a record already holds within this long of a term visit is that visit's delivery.
A_DELIVERY_BELONGS_TO_A_VISIT_WITHIN_DAYS = 70

# What varies between one birth and the next, drawn by the patient's own record number.
THE_INFANT_IS = ("male", "female")
THE_INFANT_WEIGHS_KG = (2.6, 2.8, 2.9, 3.0, 3.1, 3.2, 3.4)
THE_APGARS_WERE = ("8 and 9", "7 and 9", "9 and 10", "6 and 9", "8 and 10")
THE_BLOOD_LOSS_WAS_ML = (250, 300, 350, 400, 450, 500)
THE_HAEMOGLOBIN_AFTERWARDS = (9.4, 9.8, 10.1, 10.5, 10.8, 11.2)
A_HAEMOGLOBIN_RANGE = "11.5-15.5 g/dL"
A_HAEMOGLOBIN_IS_LOW_UNDER = 11.5

# What the biodata says about a patient once she has given birth, and how long she is still feeding.
STILL_FEEDING_FOR_DAYS = 180.0
WHILE_SHE_IS_STILL_FEEDING = "Currently breastfeeding (post-delivery)"
ONCE_SHE_HAS_WEANED = "History of prior pregnancy (not currently pregnant or breastfeeding)"

A_LIVE_BIRTH = {"name": "Single live birth", "icd10_code": "Z37.0"}
HOW_SHE_DELIVERED = {
    "emergency caesarean section": {"name": "Emergency caesarean section", "icd10_code": "O82"},
    "induced vaginal delivery": {"name": "Induced vaginal delivery", "icd10_code": "O61.0"},
    "spontaneous vaginal delivery": {"name": "Spontaneous vaginal delivery at term",
                                     "icd10_code": "O80"},
}
WHERE_A_BIRTH_HAPPENS = "Inpatient Ward"
HOW_URGENT_A_BIRTH_IS = "Acute / New Presentation"
# The most events a stored record holds, which the schema enforces. A record already at the limit
# cannot take the birth, and the sweep leaves it rather than writing an event nothing will load.
A_RECORD_HOLDS_AT_MOST_EVENTS = 34
# A birth is written up the way the corpus already writes the one birth it holds: a ward admission
# in the subjective/objective/assessment/plan shape, by the clinician who saw the pregnancy through.
HOW_A_BIRTH_IS_WRITTEN_UP = "Outpatient SOAP Note (Fresh/Outpatient visits)"


class Birth(NamedTuple):
    """One delivery, as the record that was missing it needs it written."""

    days_ago: float
    weeks: int
    by_caesarean: bool
    after_a_fit: bool
    hurried: bool
    infant: str
    weight_kg: float
    apgars: str
    blood_loss_ml: int
    haemoglobin: float
    author: Dict[str, Any]


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _named(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for, as one string."""
    return " | ".join(str(item.get("name") or "")
                      for item in (encounter.get("metadata") or {}).get("diagnoses") or [])


def _prose_of(encounter: Dict[str, Any]) -> str:
    """Everything one visit's note says, as one string."""
    return " ".join(str(written) for written in ((encounter.get("note") or {}).get("note") or {}).values()
                    if isinstance(written, str))


def the_birth_that_is_missing(patient: Dict[str, Any],
                              encounters: List[Dict[str, Any]]) -> Optional[Birth]:
    """The delivery a record that carries a term pregnancy past its end never recorded.

    Args:
        patient: The patient, whose record number settles what varies between births.
        encounters: Their visits.

    Returns:
        The birth to write in, or `None` where the record needs none.
    """
    if str(patient.get("sex") or "") != "F":
        return None
    dated = [(days, encounter) for encounter in encounters if (days := _days_ago(encounter)) is not None]
    if not dated:
        return None
    births = [days for days, encounter in dated if A_DELIVERY.search(_named(encounter))]
    # The latest antenatal visit is the one the delivery follows. Taking the earliest instead picks
    # up a gestation mentioned in a plan and delivers the patient a year before she is due.
    for days, encounter in sorted(dated, key=lambda row: row[0]):
        if not AN_ANTENATAL_VISIT.search(_named(encounter)):
            continue
        weeks = _the_gestation_at(encounter)
        fit = bool(ECLAMPSIA.search(_named(encounter)))
        if not fit and (weeks is None or weeks < A_PREGNANCY_IS_AT_TERM_FROM_WEEKS):
            continue
        if any(born <= days for born in births):
            continue
        when = _when_she_delivers(days, weeks, encounter, dated)
        if when is None:
            continue
        # The gestation at the birth is the gestation at the last antenatal visit plus the weeks
        # between the two, not the one the visit stated: a fortnight passes and she is two weeks on.
        carried = (weeks or A_BABY_IS_BORN_AT_WEEKS) + round((days - when) / DAYS_IN_A_WEEK)
        return _as_written_for(patient, when, carried, encounter, fit)
    return None


def _the_gestation_at(encounter: Dict[str, Any]) -> Optional[int]:
    """How many weeks pregnant the record says she was at one visit."""
    found = A_GESTATION.search(_named(encounter) + " " + _prose_of(encounter))
    return int(found.group(1)) if found else None


def _when_she_delivers(days: float, weeks: Optional[int], encounter: Dict[str, Any],
                       dated: List[Any]) -> Optional[float]:
    """How many days ago the birth happened, or `None` where the record leaves no room for it."""
    if ECLAMPSIA.search(_named(encounter)):
        waits = A_FIT_IS_DELIVERED_WITHIN_DAYS
    elif PRE_ECLAMPSIA.search(_named(encounter)):
        waits = A_PRE_ECLAMPSIA_IS_DELIVERED_WITHIN_DAYS
    else:
        waits = max(A_FIT_IS_DELIVERED_WITHIN_DAYS,
                    (A_BABY_IS_BORN_AT_WEEKS - (weeks or A_BABY_IS_BORN_AT_WEEKS)) * DAYS_IN_A_WEEK)
    after = [other for other, _ in dated if other < days]
    if not after:
        return None
    # A record has to leave room for the pregnancy to run the course its own obstetrics implies. One
    # that ends a week after a thirty-four-week visit has not lost a delivery -- the patient is still
    # pregnant when the record stops -- and writing one in would invent a preterm birth.
    room = days - max(after)
    return days - waits if room - A_BIRTH_NEEDS_DAYS_CLEAR >= waits else None


def _as_written_for(patient: Dict[str, Any], when: float, weeks: int,
                    encounter: Dict[str, Any], after_a_fit: bool) -> Birth:
    """One birth, with everything that varies drawn from the patient's own record number."""
    draw = int(re.sub(r"\D", "", str(patient.get("mrn_no") or "0")) or 0)
    hurried = after_a_fit or bool(PRE_ECLAMPSIA.search(_named(encounter)))
    return Birth(
        days_ago=when, weeks=max(weeks, A_PREGNANCY_IS_AT_TERM_FROM_WEEKS),
        # A hurried delivery goes to theatre only where the cervix is against it, which is about
        # half the time; the rest are induced and deliver vaginally.
        by_caesarean=hurried and draw % 2 == 0,
        after_a_fit=after_a_fit, hurried=hurried,
        infant=THE_INFANT_IS[draw % len(THE_INFANT_IS)],
        weight_kg=THE_INFANT_WEIGHS_KG[draw % len(THE_INFANT_WEIGHS_KG)],
        apgars=THE_APGARS_WERE[draw % len(THE_APGARS_WERE)],
        blood_loss_ml=THE_BLOOD_LOSS_WAS_ML[draw % len(THE_BLOOD_LOSS_WAS_ML)],
        haemoglobin=THE_HAEMOGLOBIN_AFTERWARDS[draw % len(THE_HAEMOGLOBIN_AFTERWARDS)],
        author=(encounter.get("note") or {}).get("author_role") or {})


def _given_name(patient: Dict[str, Any]) -> str:
    """What the notes call the patient."""
    return str(patient.get("name") or "The patient").split()[0]


def the_encounter_for(patient: Dict[str, Any], birth: Birth, event_index: int) -> Dict[str, Any]:
    """The visit that records one birth.

    Args:
        patient: The patient giving birth.
        birth: What happened.
        event_index: The number this visit takes in the record.

    Returns:
        The encounter, ready to go into the record.
    """
    given = _given_name(patient)
    how = the_mode_of(birth)
    why = ("the eclamptic fit" if birth.after_a_fit
           else "worsening pre-eclampsia" if birth.hurried else "spontaneous labour")
    return {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index,
            "date_offset": f"-{int(round(birth.days_ago))} days",
            "setting": WHERE_A_BIRTH_HAPPENS,
            "severity": "Severe" if birth.by_caesarean else "Moderate",
            "acuity": HOW_URGENT_A_BIRTH_IS, "is_condition_related": False,
            "linked_condition": None,
            "diagnoses": [dict(HOW_SHE_DELIVERED[how]), dict(A_LIVE_BIRTH)],
        },
        "vitals": _vitals_for(patient, birth),
        "note": {"note_type": HOW_A_BIRTH_IS_WRITTEN_UP, "author_role": birth.author, "note": {
            "subjective": (
                f"{given} was delivered at {birth.weeks} weeks by {how} for {why}. She reports that "
                f"she feels tired but well, that the pain is eased by the paracetamol she has been "
                f"given, and that the baby has fed at the breast twice since the birth."),
            "objective": (
                f"A live {birth.infant} infant weighing {birth.weight_kg:g} kg was delivered, with "
                f"Apgar scores of {birth.apgars} at one and five minutes. Estimated blood loss was "
                f"{birth.blood_loss_ml} mL. The uterus is well contracted at the level of the "
                f"umbilicus, lochia is light, and the "
                f"{'abdominal wound is dry and the dressing is clean' if birth.by_caesarean else 'perineum is intact'}. "
                f"Haemoglobin on the first day after the birth is {birth.haemoglobin:g} g/dL."),
            "assessment": (
                f"Delivery at {birth.weeks} weeks by {how} for {why}, with a single live birth and "
                f"an uncomplicated immediate postpartum course. Blood loss was within the expected "
                f"range and the haemoglobin afterwards is "
                f"{'below' if birth.haemoglobin < A_HAEMOGLOBIN_IS_LOW_UNDER else 'at'} the "
                f"threshold for anaemia, with no sign of ongoing bleeding or infection."),
            "plan": (
                f"{'Continue magnesium sulphate for 24 hours after the last fit and keep hourly reflexes, respiratory rate and urine output charted. ' if birth.after_a_fit else ''}"
                f"Keep observations four-hourly for the first day. Oxytocin 10 IU was given with the "
                f"anterior shoulder. Paracetamol 1 g six-hourly as needed for pain, ferrous sulfate "
                f"200 mg daily for six weeks. Support breastfeeding, give the baby a birth check "
                f"before discharge, and arrange a postnatal review at six weeks with contraception "
                f"discussed before she goes home."),
        }},
        "lab_results": [{
            "panel_name": "Postnatal Blood Count", "specimen": "Whole Blood / Serum", "day": 1,
            "indication": "Blood loss at delivery",
            "metrics": [{"name": "Haemoglobin",
                         "observed_value": f"{birth.haemoglobin:g} g/dL",
                         "reference_range": A_HAEMOGLOBIN_RANGE,
                         "is_abnormal": birth.haemoglobin < A_HAEMOGLOBIN_IS_LOW_UNDER}],
        }],
        "imaging_results": [],
        "medications": _medications_for(birth),
        "is_refined": False,
    }


def the_mode_of(birth: Birth) -> str:
    """How one birth was delivered, named as the coding names it."""
    if birth.by_caesarean:
        return "emergency caesarean section"
    return "induced vaginal delivery" if birth.hurried else "spontaneous vaginal delivery"


def _vitals_for(patient: Dict[str, Any], birth: Birth) -> Dict[str, Any]:
    """The observations charted after one birth, settled on the patient's own build."""
    draw = int(re.sub(r"\D", "", str(patient.get("mrn_no") or "0")) or 0)
    return {"BP": f"{108 + draw % 9}/{68 + draw % 7}", "PR": 76 + draw % 13,
            "Temp_celsius": round(36.5 + (draw % 5) / 10, 1), "RR": 16 + draw % 4,
            "oxygen_saturation_pct": 96 + draw % 4,
            "weight_kg": patient.get("weight_kg"), "muac_cm": None, "head_cm": None,
            "height_cm": patient.get("height_cm")}


def _medications_for(birth: Birth) -> List[Dict[str, Any]]:
    """What one birth was given."""
    orders = [{"drug_name": "oxytocin", "dosage": 10.0, "dosage_unit": "IU",
               "route": "intramuscular", "frequency": "once only", "duration": "single dose",
               "adherence_status_verified": True},
              {"drug_name": "ferrous sulfate", "dosage": 200.0, "dosage_unit": "mg",
               "route": "oral", "frequency": "once daily", "duration": "6 weeks",
               "adherence_status_verified": True}]
    if birth.after_a_fit:
        orders.insert(0, {"drug_name": "magnesium sulphate", "dosage": 1.0, "dosage_unit": "g",
                          "route": "intravenous", "frequency": "every hour",
                          "duration": "24 hours after the last fit",
                          "adherence_status_verified": True})
    return orders


def the_timeline_entry_for(birth: Birth, encounter: Dict[str, Any], given: str) -> Dict[str, Any]:
    """The planned-event entry that matches a written-in birth."""
    metadata = encounter["metadata"]
    how = the_mode_of(birth)
    return {
        "event_index": metadata["event_index"],
        "planned_date_offset": metadata["date_offset"],
        "care_setting": metadata["setting"], "severity": metadata["severity"],
        "acuity": metadata["acuity"], "is_condition_related": False, "linked_condition": None,
        "encounter_summary": (
            f"{given} was delivered at {birth.weeks} weeks by {how}, with a live {birth.infant} "
            f"infant of {birth.weight_kg:g} kg and an uncomplicated immediate postpartum course."),
        "key_highlights": {
            "diagnosis_highlights": [item["name"] for item in metadata["diagnoses"]],
            "vitals_highlights": ["Observations stable after delivery"],
            "lab_highlights": [f"Haemoglobin {birth.haemoglobin:g} g/dL after the birth"],
            "imaging_highlights": [],
            "medication_highlights": ["Oxytocin with the anterior shoulder", "Ferrous sulfate"],
            "note_highlights": [f"Estimated blood loss {birth.blood_loss_ml} mL", "Breastfeeding"],
        },
    }


def delivered(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
              record: Dict[str, Any]) -> int:
    """Write the delivery a record is missing into it, in place.

    A record's events are numbered in the order they happened, so a birth in the middle of one
    renumbers everything after it, and the conversations that cite those events are renumbered with
    it. Appending the birth at the end instead leaves the numbering running backwards against the
    dates, which is what the viewer calls `event_dates_unordered`.

    Args:
        patient: The patient, whose planned timeline and encounter count follow the birth.
        encounters: Their visits, which the birth joins.
        record: Their conversations, whose citations follow the renumbering.

    Returns:
        One where a birth was written in, zero where the record needed none.
    """
    birth = the_birth_that_is_missing(patient, encounters)
    if birth is None or len(encounters) + 1 > A_RECORD_HOLDS_AT_MOST_EVENTS:
        return 0
    encounter = the_encounter_for(patient, birth, len(encounters) + 1)
    _pregnancy_noted_through(encounters, birth)
    encounters.append(encounter)
    moved = _numbered_in_the_order_they_happened(encounters)
    _timeline_renumbered(patient, birth, encounter, moved)
    _citations_renumbered(record, moved)
    patient["expected_num_encounters"] = len(encounters)
    patient["pregnancy_status"] = (WHILE_SHE_IS_STILL_FEEDING
                                   if birth.days_ago <= STILL_FEEDING_FOR_DAYS
                                   else ONCE_SHE_HAS_WEANED)
    return 1


def _pregnancy_noted_through(encounters: List[Dict[str, Any]], birth: Birth) -> int:
    """Say at every visit the pregnancy spans that the patient was pregnant, in place.

    Writing the delivery in makes the months before it part of a pregnancy, and a visit inside those
    months that says nothing about it now reads as a gap. The visits themselves are for other
    things, so what is added is the one fact they were missing: how far along she was.

    Args:
        encounters: The patient's visits, before the birth joins them.
        birth: The birth the pregnancy ended in.

    Returns:
        How many visits were given the mention.
    """
    conceived = birth.days_ago + birth.weeks * DAYS_IN_A_WEEK
    noted = 0
    for encounter in encounters:
        days = _days_ago(encounter)
        if days is None or not birth.days_ago < days <= conceived - A_PREGNANCY_IS_KNOWABLE_AFTER_DAYS:
            continue
        if A_PREGNANCY_IS_MENTIONED.search(_named(encounter) + " " + _prose_of(encounter)):
            continue
        weeks = birth.weeks - int(round((days - birth.days_ago) / DAYS_IN_A_WEEK))
        wording = ONCE_SHE_IS_BOOKED if weeks >= BOOKING_HAPPENS_AT_WEEKS else BEFORE_SHE_IS_BOOKED
        sections = (encounter.get("note") or {}).get("note") or {}
        for section, written in sections.items():
            if isinstance(written, str):
                sections[section] = written.rstrip() + wording.format(weeks=weeks)
                noted += 1
                break
    return noted


def _numbered_in_the_order_they_happened(encounters: List[Dict[str, Any]]) -> Dict[int, int]:
    """Renumber a record's visits oldest first, in place, and say where each number went.

    Args:
        encounters: The patient's visits, reordered in place.

    Returns:
        Each old event number and the number it now has.
    """
    encounters.sort(key=lambda encounter: -(_days_ago(encounter) or 0.0))
    moved = {}
    for position, encounter in enumerate(encounters, start=1):
        was = int((encounter.get("metadata") or {}).get("event_index") or position)
        moved[was] = position
        encounter["metadata"]["event_index"] = position
    return moved


def _timeline_renumbered(patient: Dict[str, Any], birth: Birth, encounter: Dict[str, Any],
                         moved: Dict[int, int]) -> None:
    """Put the birth on the planned timeline and renumber the entries around it, in place."""
    timeline = patient.setdefault("expected_event_timeline", [])
    for entry in timeline:
        was = int(entry.get("event_index") or 0)
        entry["event_index"] = moved.get(was, was)
    timeline.append(the_timeline_entry_for(birth, encounter, _given_name(patient)))
    timeline.sort(key=lambda entry: int(entry.get("event_index") or 0))


def _citations_renumbered(record: Dict[str, Any], moved: Dict[int, int]) -> None:
    """Point every conversation at the number its visit now has, in place."""
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            cited = segment.get("linked_emr_event_indices")
            if cited:
                segment["linked_emr_event_indices"] = [moved.get(int(one), int(one)) for one in cited]


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's unfinished pregnancies their deliveries."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    births = 0
    for patient in patients:
        encounters = emr.get(patient["mrn_no"])
        if encounters is not None:
            births += delivered(patient, encounters, seeds.get(patient["mrn_no"]) or {})
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return {"births written in": births}


def main() -> None:
    """Let every pregnancy the record carries past term reach its delivery."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
