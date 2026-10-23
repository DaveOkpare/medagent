"""Make EV000041's antenatal visit one a tubal pregnancy could rupture after.

Zeinabou's chart holds a routine antenatal visit two weeks ago with a fundal height of 24 cm, a
fetal heart of 148 bpm and an obstetric ultrasound reporting "single live intrauterine fetus,
growth appropriate for 26 weeks gestation". The next day she was carried in at 76/49 mmHg and
opened for a ruptured left ampullary ectopic pregnancy, 1.8 litres of haemoperitoneum, a left
salpingectomy and three units of blood. A pregnancy seen in the uterus at twenty-four weeks cannot
rupture in the tube the following morning, and a tube does not hold a pregnancy to twenty-four
weeks at all: one of the two visits is describing something that did not happen.

The admission is five days of ward notes, an operative log and an hourly observation chart. The
antenatal visit is one note. So the note moves, and it moves to the visit that makes the admission
make sense rather than to a different diagnosis: a booking visit at about seven weeks, with no scan
done and the uterus not yet palpable, at a primary health centre twenty-one kilometres from the
nearest hospital. That is how a tubal pregnancy goes unnoticed and ruptures a fortnight later, and
it is what the record otherwise reads like -- the referral for a dating scan she had not had, and
the shoulder-tip pain she arrived with.

What goes is what could only be true of a pregnancy in the uterus: the fundal height, the fetal
heart, the fetal movements and the ultrasound report. What stays is everything the booking visit
also does -- the blood pressure, the urine dipstick, the iron and folic acid, the tetanus toxoid --
and the danger signs are now written as the ones that matter here, the one-sided pain and the pain
at the tip of the shoulder.

The assessment also held the only broken sentence in either cohort, "Normal pregnancy at
approximately.", with the number of weeks missing. It is rewritten whole rather than patched,
since the gestation it was missing is the thing that was wrong.

Her pregnancy field is settled by
`let_the_pregnancy_status_follow_the_pregnancy_the_record_holds`, which reads the salpingectomy.

Usage:
    python src/sampling/let_the_booking_visit_come_before_the_rupture.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
PATIENT_FILE = DATA_DIR / "patient_eval.json"
EMR_FILE = DATA_DIR / "emr_eval.json"
SEED_FILE = DATA_DIR / "session_seeds_eval.json"

THE_RECORD = "EV000041"
THE_VISIT = 4
THE_SESSION = "S-004"
THE_SEGMENT = "SEG-01"

AS_THE_VISIT_IS_DIAGNOSED = {"name": "Antenatal Care, Booking Visit", "icd10_code": "Z34.9"}

AS_THE_NOTE_SHOULD_READ: Dict[str, str] = {
    "subjective":
        "09:00 – Zeinabou reports that her last menstrual period was about seven weeks ago "
        "and that a urine pregnancy test bought at the market was positive. She has mild nausea in "
        "the mornings, denies vaginal bleeding and denies abdominal pain. She has had no scan in "
        "this pregnancy and asks what antenatal care involves and when she should come back.",
    "objective":
        "09:10 – Vitals: BP 118/74 mmHg, PR 82 bpm, Temp 36.7°C, RR 16/min, SpO₂ 98% "
        "on room air, weight 56.5 kg, height 160.2 cm. Abdomen: soft and non-tender; the uterus is "
        "not palpable above the pubic symphysis at this gestation and no adnexal mass is felt. The "
        "fetal heart is not audible on a Pinard stethoscope this early. Urinalysis (dipstick) "
        "performed – protein negative. No ultrasound is available at this centre.",
    "assessment":
        "Pregnancy of approximately seven weeks by dates, booked today. Where the pregnancy is "
        "sitting has not been established: no scan has been done and the uterus is not yet "
        "palpable, so an intrauterine pregnancy cannot be assumed from the examination. She is "
        "well, with no bleeding, no abdominal pain and no clinical evidence of anaemia.",
    "plan":
        "1. Dating and localisation ultrasound requested at the district hospital, to be done as "
        "soon as she can travel. 2. Continue ferrous sulfate + folic acid 200 mg orally once daily "
        "indefinitely (adherence verified). 3. Administer tetanus toxoid vaccination as per "
        "national schedule. 4. Danger signs explained and written down – one-sided lower "
        "abdominal pain, pain at the tip of the shoulder, fainting or light-headedness, any vaginal "
        "bleeding – with instruction to go straight to hospital and not wait for the next "
        "appointment. 5. Schedule next antenatal visit in 4 weeks, or sooner once the scan is done. "
        "6. Reinforce nutrition, adequate rest and an iron-rich diet. Hand over summary to on-call "
        "midwife for continuity of care.",
}
AS_THE_DIPSTICK_IS_INDICATED = \
    "Routine screening for proteinuria as part of the antenatal booking assessment."
AS_THE_VISIT_IS_SUMMARISED = (
    "Zeinabou booked for antenatal care at about seven weeks by dates, after a positive pregnancy "
    "test. The uterus was not yet palpable and no scan had been done, so where the pregnancy was "
    "sitting was not established; a dating and localisation ultrasound was requested. Blood "
    "pressure and urinalysis were unremarkable. Iron/folic acid, tetanus toxoid and the danger "
    "signs to return for were reviewed.")
AS_THE_HIGHLIGHTS_SHOULD_READ: Dict[str, List[str]] = {
    "diagnosis_highlights": ["Antenatal Care, Booking Visit"],
    "vitals_highlights": ["Blood pressure within normal limits"],
    "lab_highlights": ["Urinalysis (Dipstick): no proteinuria"],
    "imaging_highlights": [],
    "medication_highlights": ["Iron and folic acid supplementation"],
    "note_highlights": [],
}
AS_THE_SEGMENT_NAMES_ITS_TOPIC = "Antenatal care booking visit and schedule"
THE_DIPSTICK = "Urinalysis (Dipstick)"


def the_visit_of(encounters: List[Dict[str, Any]], event_index: int) -> Optional[Dict[str, Any]]:
    """One visit of a record, by its event index.

    Args:
        encounters: The patient's visits.
        event_index: The index to find.

    Returns:
        The encounter, or `None` where the record holds no such visit.
    """
    for encounter in encounters:
        if encounter["metadata"].get("event_index") == event_index:
            return encounter
    return None


def the_note_rewritten(encounter: Dict[str, Any]) -> bool:
    """Rewrite the visit's note, diagnosis, dipstick indication and scan.

    Args:
        encounter: The antenatal visit, corrected in place.

    Returns:
        Whether anything changed.
    """
    before = json.dumps(encounter, sort_keys=True, ensure_ascii=False)
    encounter["metadata"]["diagnoses"] = [dict(AS_THE_VISIT_IS_DIAGNOSED)]
    (encounter.get("note") or {}).get("note", {}).update(AS_THE_NOTE_SHOULD_READ)
    for panel in encounter.get("lab_results") or ():
        if panel.get("panel_name") == THE_DIPSTICK:
            panel["indication"] = AS_THE_DIPSTICK_IS_INDICATED
    encounter["imaging_results"] = []
    return json.dumps(encounter, sort_keys=True, ensure_ascii=False) != before


def the_timeline_rewritten(patient: Dict[str, Any], event_index: int) -> Optional[str]:
    """Rewrite the timeline entry for one visit, and say what it used to summarise.

    Args:
        patient: The patient, corrected in place.
        event_index: The visit's index.

    Returns:
        The summary it held before, so the brief quoting it can be found, or `None`.
    """
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != event_index:
            continue
        was = entry.get("encounter_summary")
        entry["encounter_summary"] = AS_THE_VISIT_IS_SUMMARISED
        entry["key_highlights"] = {key: list(value)
                                   for key, value in AS_THE_HIGHLIGHTS_SHOULD_READ.items()}
        return was if was != AS_THE_VISIT_IS_SUMMARISED else None
    return None


def the_segment_rewritten(seeds: Dict[str, Any], was: str) -> bool:
    """Name the conversation's topic for the booking visit and requote its summary.

    Args:
        seeds: The cohort's conversations, corrected in place.
        was: The summary the timeline used to hold, as the brief quotes it.

    Returns:
        Whether the brief's quotation changed.
    """
    for session in (seeds.get(THE_RECORD) or {}).get("sessions") or ():
        if session.get("session_id") != THE_SESSION:
            continue
        for segment in session.get("segments") or ():
            if segment.get("segment_id") != THE_SEGMENT:
                continue
            segment["specific_condition_name"] = AS_THE_SEGMENT_NAMES_ITS_TOPIC
            details = str(segment.get("details") or "")
            if was not in details:
                return False
            segment["details"] = details.replace(was, AS_THE_VISIT_IS_SUMMARISED)
            return True
    return False


def correct(dry_run: bool) -> Counter:
    """Correct the one record.

    Args:
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    seeds = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    encounter = the_visit_of(emr.get(THE_RECORD) or [], THE_VISIT)
    patient = next((one for one in patients if one["mrn_no"] == THE_RECORD), None)
    if encounter is None or patient is None:
        return tally
    if the_note_rewritten(encounter):
        tally["an antenatal visit a tubal pregnancy could not have ruptured after"] += 1
        if not dry_run:
            write(EMR_FILE, emr)
    was = the_timeline_rewritten(patient, THE_VISIT)
    if was is not None:
        tally["a timeline summary of the visit as it was not"] += 1
        if not dry_run:
            write(PATIENT_FILE, patients)
        if the_segment_rewritten(seeds, was):
            tally["a brief quoting the summary of the visit as it was not"] += 1
            if not dry_run:
                write(SEED_FILE, seeds)
    return tally


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tally = correct(args.dry_run)
    print(f"eval: {sum(tally.values())} corrections")
    for what, count in tally.most_common():
        print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
