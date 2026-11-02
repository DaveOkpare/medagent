"""A record describes its own patient, and a urinary infection gets a drug that reaches it.

Covers the faults `let_the_record_fit_the_person_it_is_about` corrects: a header stating a
condition the patient's age or sex rules out, a toddler's occupation reading newborn, a note
written for a child in an adult's chart, a nebulised dose taken from the drug beside it, and
nitrofurantoin chosen to treat a febrile or admitted urinary infection it cannot reach.

The antibiotic rule is the one that needed guarding most. A first attempt rewrote every mention of
the drug and so turned "sensitive to nitrofurantoin and ceftriaxone" into one drug named twice,
inverted "nitrofurantoin does not reach the kidney", and rewrote the oral step-downs that follow a
parenteral course -- for a drug that has no oral form to step down to.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_record_fit_the_person_it_is_about import (
    AS_THE_ANTIBIOTIC_IS_CHOSEN, AS_THE_CEFTRIAXONE_READS, AS_THE_CONVERSATION_READS,
    A_CONFLICT_THAT_WAS_NOT_THEIRS, NITROFURANTOIN, THE_BLOCKS_THAT_QUOTE_THE_ORDER,
    THE_CEFTRIAXONE_A_CLINIC_GIVES, THE_CEFTRIAXONE_AN_ADMISSION_GIVES, _the_prescriptions_renamed,
    _the_segment, it_treats_more_than_cystitis, the_ceftriaxone_for)

AN_OCCUPATION_ONLY_A_NEWBORN_HAS = "None (newborn)"
A_NEWBORN_IS_UNDER = 1
THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
THE_ROSTERS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
               for name in ("patients", "patient_eval")}
THE_CONVERSATIONS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
                     for name in ("session_seeds", "session_seeds_eval")}
# Whose country the Lord's Resistance Army actually fought in.
WHOSE_WAR_IT_WAS = "Ugandan"
# An age threshold a note states, which must be a rule's and not the patient's own age rounded.
A_STATED_AGE_THRESHOLD = re.compile(
    r"[^.;\n]{0,80}(?:>|>=|\u2265|over|above|aged?\s*>?|older than)\s*(\d{1,3})\s*"
    r"(?:year|yr)s?[^.;\n]{0,60}", re.I)
# The guideline thresholds this corpus's notes legitimately cite.
AN_AGE_A_RULE_STATES = frozenset({1, 2, 5, 6, 12, 16, 18, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80})
DAYS_PER_YEAR = 365.25
# Ringer's lactate is not a lactation, so the word is spelled out rather than stemmed.
A_BIRTH = re.compile(r"\bdeliver(?:y|ed)\b|\bpuerper|\bpostpartum\b|\bbreastfe|\blactating\b"
                     r"|\blactation\b|\bpara\s*[1-9]|\bgave birth\b", re.I)


def _the_rostered_encounters():
    """Every encounter the pass names as having chosen the wrong antibiotic.

    Returns:
        The patient's number and the encounter, for each row of the roster.
    """
    for chart in THE_CHARTS.values():
        for mrn, encounters in chart.items():
            for encounter in encounters:
                if encounter["metadata"]["event_index"] in AS_THE_ANTIBIOTIC_IS_CHOSEN.get(mrn, ()):
                    yield mrn, encounter


def test_a_culture_sensitivity_list_is_not_a_prescription():
    """Rewriting one keeps the organism's other sensitivity and names one drug twice."""
    held = "Urine culture grew E. coli sensitive to nitrofurantoin and ceftriaxone."
    assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_a_refusal_after_the_drug_is_not_a_prescription():
    """The clause carrying the refusal can follow the mention rather than precede it."""
    held = "A fluoroquinolone is avoided, and nitrofurantoin does not reach the kidney at this rate."
    assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_an_oral_step_down_is_not_rewritten():
    """Ceftriaxone has no oral form, so a step-down to an oral agent is correct as written."""
    for held in ("IV ceftriaxone completed, switched to oral nitrofurantoin.",
                 "Discharged home on oral nitrofurantoin for 5 days.",
                 "Antibiotic narrowed to oral nitrofurantoin.",
                 "Preparing oral nitrofurantoin step-down.",
                 "De-escalation to oral nitrofurantoin on Day 4."):
        assert _the_prescriptions_renamed(held, THE_CEFTRIAXONE_AN_ADMISSION_GIVES) == held


def test_a_dosed_mention_takes_the_whole_order_and_a_bare_one_only_the_name():
    """"Nitrofurantoin course" must not become a dose with a course after it."""
    dosed = _the_prescriptions_renamed("Nitrofurantoin 100 mg PO BID commenced.",
                                       THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert dosed == f"{AS_THE_CEFTRIAXONE_READS['intravenous']} commenced."
    bare = _the_prescriptions_renamed("Completed 5-day Nitrofurantoin course.",
                                      THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert bare == "Completed 5-day ceftriaxone course."


def test_an_oral_marker_on_the_prescription_takes_the_new_route():
    """A nursing note that called the wrong drug oral must not call its replacement oral."""
    written = _the_prescriptions_renamed("Continued PO Nitrofurantoin, oral intake 300 ml.",
                                         THE_CEFTRIAXONE_AN_ADMISSION_GIVES)
    assert written == "Continued IV ceftriaxone, oral intake 300 ml."


def test_a_clinic_is_not_given_a_five_day_infusion():
    """An outpatient gets the daily intramuscular injection, an admission the intravenous dose."""
    clinic = {"note": {"note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)"}}
    admitted = {"note": {"note_type": "Inpatient Note"}}
    assert the_ceftriaxone_for(clinic) == THE_CEFTRIAXONE_A_CLINIC_GIVES
    assert the_ceftriaxone_for(admitted) == THE_CEFTRIAXONE_AN_ADMISSION_GIVES


def test_the_replacement_is_dosed_in_grams():
    """The orders it overwrites carry milligrams, so a bare 2.0 would have read as 2 mg."""
    for giving in (THE_CEFTRIAXONE_A_CLINIC_GIVES, THE_CEFTRIAXONE_AN_ADMISSION_GIVES):
        assert giving["dosage_unit"] == "g"


def test_no_rostered_visit_still_orders_the_antibiotic_it_cannot_use():
    """The correction reached the order, not only the prose."""
    for mrn, encounter in _the_rostered_encounters():
        for order in encounter.get("medications") or ():
            assert not NITROFURANTOIN.search(str(order.get("drug_name"))), mrn


def test_no_rostered_visit_quotes_the_antibiotic_anywhere():
    """The same prescription is quoted in the note, the nursing chart and a lab indication."""
    for mrn, encounter in _the_rostered_encounters():
        texts = [value for value in ((encounter.get("note") or {}).get("note") or {}).values()
                 if isinstance(value, str)]
        for block, field in THE_BLOCKS_THAT_QUOTE_THE_ORDER:
            texts += [entry.get(field) for entry in encounter.get(block) or ()
                      if isinstance(entry.get(field), str)]
        for text in texts:
            assert not NITROFURANTOIN.search(text), f"{mrn}: {text[:80]}"


def test_a_rostered_visit_is_past_what_the_bladder_holds():
    """The roster is only correct while each visit is still febrile or an admission."""
    for mrn, encounter in _the_rostered_encounters():
        assert it_treats_more_than_cystitis(encounter), mrn


def test_a_rostered_visit_is_not_still_called_uncomplicated():
    """Swapping the drug alone would leave ceftriaxone treating an uncomplicated cystitis."""
    stale = re.compile(r"uncomplicated|\(cystitis\)", re.I)
    for mrn, encounter in _the_rostered_encounters():
        assessment = ((encounter.get("note") or {}).get("note") or {}).get("assessment")
        if isinstance(assessment, str):
            assert not stale.search(assessment), f"{mrn}: {assessment[:90]}"


def test_no_rostered_replacement_doubles_a_route_or_a_frequency():
    """The pattern must swallow the dose, route and frequency it replaces, not leave one behind."""
    doubled = re.compile(r"ceftriaxone[^.;\n]{0,45}?once daily\s+(?:bid|bd|tds|TID|q12h|PO)\b",
                         re.I)
    for mrn, encounter in _the_rostered_encounters():
        for text in ((encounter.get("note") or {}).get("note") or {}).values():
            if isinstance(text, str):
                assert not doubled.search(text), mrn


def test_no_occupation_calls_a_walking_child_a_newborn():
    """Four toddlers and pre-schoolers carried a newborn's occupation."""
    for roster in THE_ROSTERS.values():
        for patient in roster:
            if patient.get("occupation") != AN_OCCUPATION_ONLY_A_NEWBORN_HAS:
                continue
            assert patient.get("age", 0) < A_NEWBORN_IS_UNDER, patient["mrn_no"]


def test_no_record_names_a_war_that_never_reached_its_country():
    """Eight Rwandan records carried a displacement from a conflict fought in Uganda."""
    for roster in THE_ROSTERS.values():
        for patient in roster:
            displaced = (patient.get("sociocultural") or {}).get("displacement_status") or ""
            if "Lord's Resistance" not in displaced:
                continue
            assert patient.get("nationality") == WHOSE_WAR_IT_WAS, patient["mrn_no"]


def test_a_corrected_displacement_still_records_a_displacement():
    """The conflict comes out of the line; the family was still displaced and resettled."""
    corrected = [patient for roster in THE_ROSTERS.values() for patient in roster
                 if patient["mrn_no"] in ("PT000016", "PT000519", "PT000773")]
    assert len(corrected) == 3
    for patient in corrected:
        displaced = patient["sociocultural"]["displacement_status"]
        assert displaced != A_CONFLICT_THAT_WAS_NOT_THEIRS
        assert "displaced" in displaced and "resettled" in displaced


def test_no_conversation_presents_an_illness_its_patient_has_no_body_for():
    """A woman with no birth on file cannot present with a breastfeeding complication."""
    for mrn, rows in AS_THE_CONVERSATION_READS.items():
        conversations = next(held[mrn] for held in THE_CONVERSATIONS.values() if mrn in held)
        for session_id, segment_id, held, wanted in rows:
            segment = _the_segment(conversations, session_id, segment_id)
            assert segment is not None, f"{mrn} {session_id}/{segment_id}"
            assert segment["specific_condition_name"] == wanted
            assert held not in segment["details"]


def test_the_record_that_ruled_out_the_mastitis_still_holds_no_birth():
    """The premise of that re-pointing: a ruptured ectopic is the only pregnancy on her file."""
    record = json.dumps(THE_CHARTS["emr"]["PT000161"], ensure_ascii=False)
    assert "ectopic" in record.lower()
    assert A_BIRTH.search(record) is None


def test_a_re_pointed_conversation_is_renamed_where_its_session_lists_it() -> None:
    """Two of that session's briefs list the topic they share with it by name."""
    conversations = THE_CONVERSATIONS["session_seeds"]["PT000298"]
    for session in conversations["sessions"]:
        if session["session_id"] != "S-005":
            continue
        for brief in session["segments"]:
            assert "Mastitis" not in brief["details"], brief["segment_id"]
            assert "breastfeeding complications" not in brief["details"], brief["segment_id"]
        listed = [brief["details"] for brief in session["segments"]
                  if brief["segment_id"] != "SEG-03"]
        assert all("SEG-03 (Pelvic inflammatory disease)" in details for details in listed)
        return
    raise AssertionError("PT000298 S-005 is no longer on file")


def test_neither_re_pointed_conversation_belongs_to_a_record_with_a_birth() -> None:
    """The premise for both: no delivery, no breastfeeding, anywhere in their charts."""
    for mrn in ("PT000161", "PT000298"):
        record = json.dumps(THE_CHARTS["emr"][mrn], ensure_ascii=False)
        assert A_BIRTH.search(record) is None, mrn


def test_no_note_states_an_age_threshold_that_is_its_own_patients_age():
    """A threshold is a rule's figure. EV000321's read "over 44 years old", her own age rounded."""
    from jobs.common.date_offsets import parse_date_offset_days_ago

    for roster, chart in (("patients", "emr"), ("patient_eval", "emr_eval")):
        for patient in THE_ROSTERS[roster]:
            age, mrn = patient.get("age"), str(patient["mrn_no"])
            if not isinstance(age, (int, float)):
                continue
            for encounter in THE_CHARTS[chart].get(mrn) or ():
                offset = (encounter.get("metadata") or {}).get("date_offset")
                days = parse_date_offset_days_ago(offset) if offset else 0
                then = age - (days or 0) / DAYS_PER_YEAR
                for written in ((encounter.get("note") or {}).get("note") or {}).values():
                    if not isinstance(written, str):
                        continue
                    for found in A_STATED_AGE_THRESHOLD.finditer(written):
                        said = int(found.group(1))
                        if said in AN_AGE_A_RULE_STATES:
                            continue
                        assert said not in (round(then), int(then), int(then) + 1), \
                            (mrn, round(then, 2), found.group(0))
