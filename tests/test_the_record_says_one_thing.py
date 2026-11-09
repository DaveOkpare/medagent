"""What the latest reviewer round left behind, pinned so none of it can come back.

Covers the faults no check in `viz/build_graph.py` owns: header prose written for another patient, a
background listing a disease nobody has, a note looking back past a child's birth, a drug that does
not exist, a dose the patient's own weight contradicts, two admissions claiming one night, a note
quoting a weight its own chart denies, an adult given an age counted in months, an HIV-positive
record reporting a negative test, a qualitative result summarised as a range, a highlight
quoting a figure its own lab panel denies, one blood sample reporting two cell
volumes, a blood count that contradicts its own arithmetic, a result flagged against a range it
does not sit outside, and a highlight naming a panel its own encounter never ran.
"""

import copy
import json
from collections import Counter
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

import semantic_checks as checks
from sampling.redraw_the_shared_panel import _unit_pattern
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_background_list_only_what_the_record_holds import (
    HOW_FAR_BACK_A_DENIAL_REACHES, IT_IS_A_DENIAL, the_backgrounds_settled,
    the_conditions_the_record_accounts_for)
from sampling.let_the_problem_list_say_what_they_have import the_chart_held
from sampling.let_the_chart_open_on_the_arrival_it_recorded import (
    AS_THE_ARRIVAL_IS_MEASURED, the_arrival_row, when_a_row_was_taken)
from sampling.let_the_disability_flag_follow_the_body import is_disabling
from sampling.let_the_order_obey_the_record_it_sits_in import the_order_added, the_order_replaced
from sampling.let_the_urea_follow_the_creatinine_beside_it import (
    A_KIDNEY_HAS_FAILED_ABOVE, A_UREA_RARELY_EXCEEDS, as_the_report_writes_it,
    it_is_too_low_for, the_creatinine_in_micromoles, the_pairs_in, the_urea_in_millimoles,
    the_urea_restated, the_urea_the_creatinine_allows, where_it_sits_in_its_own_range)
from sampling.let_the_note_name_only_the_illnesses_the_record_holds import (
    A_GRAM_IN_MILLIGRAMS, A_KIDNEY_CANNOT_CLEAR_A_GRAM_UNDER, A_LOG_OF_EACH_DAY,
    A_NOTE_THAT_NAMES_AN_ILLNESS_THE_RECORD_LACKS, A_STANDING_TREATMENT,
    HOW_FAR_BACK_A_CONDITION_REACHES, IT_IS_NOT_YET_TAKEN, it_is_already_taken,
    the_dose_restated, the_illnesses_named)
from sampling.let_the_bone_drug_be_one_the_kidney_allows import (
    A_BISPHOSPHONATE_IS_WITHHELD_UNDER, the_filtration_rate_now)
from sampling.let_the_child_be_the_age_the_record_makes_them import (
    AN_INTERVAL, A_CHILD_IS_UNDER, AS_CLOSE_AS_A_NOTE_GETS_IT, the_age_at)
from sampling.fix_prescription_errors import WEIGHT_BASED_DOSES, _dose_this_body_wants
from data.lab_values import outside_range, reading
from sampling.let_the_screening_note_be_about_the_adult_screened import (
    AN_ADULT_ARM_IS_WIDER_THAN_CM, A_MEASURE_ONLY_A_CHILD_IS_GIVEN)
from sampling.let_the_chart_record_the_result_the_header_reports import (
    Template, it_reads_against, the_abnormality_of, the_lines_the_header_states,
    the_panel_written, the_templates_of)
from sampling.let_the_header_name_the_panel_the_chart_ran import (
    A_NAME_WHERE_THE_LETTER_BELONGS, IT_IS_A_PICTURE, IT_STATES_NO_RESULT, the_analyte_restored,
    the_panels_the_chart_ran, the_test_named)
from sampling.let_the_header_state_the_result_the_chart_holds import (
    the_highlight_stated, the_panels_of)
from sampling.draw_the_blood_count_from_its_parts import A_BLOOD_COUNT, the_lines_of
from sampling.let_the_red_cells_follow_the_count_they_are_part_of import (
    THE_IDENTITY_NEEDS, rounding_can_explain_it, the_half_step_of)
from sampling.let_one_sample_give_one_cell_volume import (
    THE_COUNT_THAT_MEASURES_IT, _the_volumes_of, the_finding_survives, the_nearest_of)
from sampling.let_the_header_name_the_panel_the_chart_ran import the_note_mentions
from sampling.let_the_highlight_quote_the_figure_the_panel_recorded import (
    A_HIGHLIGHT_CORRECTED, A_PANEL_CORRECTED, the_highlight_settled, the_note_quotes,
    the_prose_of, the_values_by_name, they_are_the_same_reading)
from sampling.let_the_note_weigh_the_body_the_chart_weighed import (
    A_BLOCK_WRITTEN_ON_THE_DAY_WEIGHED, A_CHILDS_CASE_IN_AN_ADULT_RECORD, A_MEASURED_WEIGHT,
    IT_IS_THE_BABYS, THE_SAME_BODY_WITHIN_KG, it_quotes_nobodys_weighing, the_body_weighed_at)
from sampling.let_the_header_be_written_for_this_record import (
    A_FIRST_VISIT, A_MARRIAGE, MORE_THAN_ONE_CONVERSATION, NOBODY_IS_MARRIED_UNDER,
    THE_SCHEME_ENROLS_THEM_FREE_FROM, WHERE_THE_OLD_ARE_ENROLLED,
    the_record_screened_for_hiv_and_found_nothing, the_record_treats_hiv)
from sampling.let_the_narrative_describe_the_body_it_is_about import (
    AN_ADULT_IS, A_CHILDHOOD_NOUN, AS_AN_ADULT_IS_CALLED, IT_NARRATES_THE_ADMISSION,
    the_record_settled)
from sampling.let_no_two_stays_hold_the_same_night import (
    A_BED, it_is_the_same_admission_escalating, the_stays_in)
from sampling.let_the_trade_be_named_for_the_person_who_works_it import (
    IT_OFFERS_BOTH_WORDS, as_the_worker_would_be_called)
from sampling.let_the_pregnancy_status_follow_the_pregnancy_the_record_holds import (
    A_NEW_PREGNANCY_CAN_BE_KNOWN_AFTER_DAYS, what_the_field_should_say,
    when_a_pregnancy_last_ended)
from sampling.let_the_care_plan_stand_on_the_latest_review import the_review_it_should_stand_on
from sampling.integrity_rules import NAMED_AS_A_SECOND_EPISODE, repeated_one_off_events
from sampling.let_every_figure_be_one_the_chart_holds import (
    _the_field_corrected, it_is_a_reading_a_cuff_reports)
from sampling.let_the_infusion_be_charted_at_its_rate import (
    AS_THE_INFUSION_RUNS, it_is_charted_without_a_rate, the_rate_restated)
from sampling.let_one_course_be_started_once import (
    AS_THE_SUMMARY_STARTS_A_COURSE, the_courses_of, the_visits_inside_a_running_course)
from sampling.let_the_second_visit_say_it_is_the_second import (
    it_tells_itself_as_a_first_visit, the_repeats_that_read_as_a_first_visit)
from sampling.let_the_diagnosis_not_precede_itself import (
    AN_ORDER_THAT_LEAKED_BACKWARDS, AS_THE_PROGRESSION_READS, A_DIAGNOSIS_THAT_LEAKED_BACKWARDS,
    THE_LEAK_LEFT_WHOLE, the_claim_that_it_is_new, the_visit_of,
    the_visits_that_name_it_too_early, the_words_of)
from sampling.let_the_forearm_fracture_be_filed_as_a_forearm import (
    A_CODE_FOR_THE_OTHER_LIMB, IT_IS_A_LEG, IT_IS_NOT_A_DECOMPENSATION, THE_INJURY,
    THE_SUMMARY_DATES_IT, it_describes_the_other_limb, it_is_one_of_these_fractures,
    when_the_note_says_it_happened)
from sampling.let_the_scan_be_the_study_its_view_names import (
    AN_ULTRASOUND, A_BEAMS_DIRECTION, A_CROSS_SECTION, A_PLAIN_FILM, A_SONOGRAPHERS_WINDOW,
    it_is_filed_as_the_wrong_machine, it_was_a_plain_film, the_machine_a_report_names,
    the_machine_the_view_names, the_prose_renamed)
from sampling.let_the_look_back_name_the_visit_it_means import the_latest_of, the_visits_of
from schema.base import PregnancyStatus

DATA_DIR = ROOT / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
HE = re.compile(r"\b(his|him|himself|he)\b", re.IGNORECASE)
SHE = re.compile(r"\b(her|hers|herself|she)\b", re.IGNORECASE)
AN_INVENTED_DRUG = re.compile(r"denosumabate", re.IGNORECASE)
A_WEEKLY_BISPHOSPHONATE = re.compile(r"alendronate", re.IGNORECASE)
# What a milligram order of an inhaled anticholinergic would be: a thousand times the dose.
TIOTROPIUM_IS_MEASURED_IN = ("mcg", "µg")
NIFEDIPINE_REACHES_AT_MOST = 90.0
_GAP = r"[\s\u2011\u2010\u202f\u00a0]*"
# An age counted in months, which belongs to no adult.
AN_AGE_IN_MONTHS = re.compile(r"\d+" + _GAP + r"(?:month|week|day)" + _GAP + r"old", re.IGNORECASE)
AN_HIV_TEST_READ_AS_NEGATIVE = re.compile(
    r"HIV[^.;\n]{0,70}?(negative|non[\u2011-]?reactive|nonreactive)"
    r"|(negative|non[\u2011-]?reactive)[^.;\n]{0,25}HIV", re.IGNORECASE)
# A cryptococcal antigen is reported beside an HIV result and is routinely negative in its own
# right, on either side of the word.
IT_IS_ANOTHER_ANTIGEN = re.compile(
    r"(CrAg|cryptococcal|crypto)[^.;\n]{0,20}negative"
    r"|negative[^.;\n]{0,20}(CrAg|cryptococcal|crypto)", re.IGNORECASE)
HOW_FAR_ANOTHER_ANTIGEN_SITS = 30
# Old enough to be dosed and counselled as an adult; `A_CHILD_IS_UNDER` is a much younger child,
# the age below which a note cannot look back past a birth.
A_CHILD_IS_UNDER_YEARS = 16.0
# Albendazole is 400 mg from the second birthday and 200 mg for a child between one and two.
A_FULL_ALBENDAZOLE_DOSE_FROM_YEARS = 2.0
# A Gram stain and an organism whose stain is the other one. The window is the clause either side,
# because a note writes "cultures grew Gram-positive bacilli; sensitivities returned E. coli".
A_GRAM_POSITIVE = re.compile(r"Gram[\s\u2010-\u2015-]?positive", re.IGNORECASE)
A_GRAM_NEGATIVE = re.compile(r"Gram[\s\u2010-\u2015-]?negative", re.IGNORECASE)
AN_ORGANISM_THAT_STAINS_NEGATIVE = re.compile(
    r"E\.?\s*coli|Escherichia|Klebsiella|Pseudomonas|Salmonella|Shigella|Proteus|Neisseria"
    r"|Haemophilus|Acinetobacter", re.IGNORECASE)
AN_ORGANISM_THAT_STAINS_POSITIVE = re.compile(
    r"Staphyloc|Streptoc|Pneumoc?occ|Enterococc|Listeria|Clostrid", re.IGNORECASE)
A_STAIN_AND_ITS_ORGANISM_WITHIN = 200
# Where an adult's body mass index has to reach before an obesity entry is supported. The threshold
# is the overweight band rather than the obese one, because a list entry carries a judgement made
# at some earlier weight and a few kilograms lost since do not make it wrong.
AN_ADULT_IS_OVER = 18.0
OVERWEIGHT_BEGINS_AT = 25.0
A_HALF_ALBENDAZOLE_DOSE_MG = 200.0


def the_note_of(encounter):
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def the_serology_is_reactive(encounter):
    """Whether an HIV panel of this encounter came back reactive."""
    return any("HIV" in (panel.get("panel_name") or "")
               and any((metric.get("observed_value") or "").lower().startswith("reactive")
                       for metric in panel.get("metrics") or ())
               for panel in encounter.get("lab_results") or ())


@pytest.fixture(scope="module")
def cohorts():
    return [tuple(json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in files)
            for files in COHORTS]


def _prose(encounter):
    return [written for written in ((encounter.get("note") or {}).get("note") or {}).values()
            if isinstance(written, str)]


def the_encounter_the_entry_is_about(encounters, entry):
    """The visit a timeline entry describes, found by the number it carries.

    Three hundred and ninety-four records number their visits with gaps in them, so counting
    `event_index` places into the list arrives at a visit several admissions later -- or runs past
    the end of it, which skipped the entry altogether.
    """
    index = entry.get("event_index")
    if not index:
        return None
    return next((encounter for encounter in encounters
                 if (encounter.get("metadata") or {}).get("event_index") == index), None)


def test_no_stigma_note_is_written_about_the_other_sex(cohorts):
    """A stigma note is about the patient from end to end, so its pronouns are theirs."""
    for patients, _, _ in cohorts:
        for patient in patients:
            written = (patient.get("sociocultural") or {}).get("stigma_sensitivity")
            if not isinstance(written, str):
                continue
            wrong = SHE if patient["sex"] == "M" else HE
            assert not wrong.search(written), f"{patient['mrn_no']}: {written}"


def test_no_record_claims_a_first_visit_over_earlier_ones(cohorts):
    """"First time using this service" cannot stand on a record holding earlier conversations."""
    for patients, _, seeds in cohorts:
        for patient in patients:
            sessions = (seeds.get(patient["mrn_no"]) or {}).get("sessions") or []
            if len(sessions) <= MORE_THAN_ONE_CONVERSATION:
                continue
            for field in ("occupation", "proxy_details", "disposition"):
                written = patient.get(field)
                if isinstance(written, str):
                    assert not A_FIRST_VISIT.search(written), f"{patient['mrn_no']} {field}"


def test_no_problem_list_claims_an_hiv_the_record_screened_out(cohorts):
    """HIV stays on a list only where something other than the list says the patient has it."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            if not any("hiv" in held.lower() for held in patient["medical_conditions"]):
                continue
            mrn = patient["mrn_no"]
            encounters = emr.get(mrn) or []
            if not the_record_screened_for_hiv_and_found_nothing(encounters):
                continue
            assert the_record_treats_hiv(encounters, seeds.get(mrn) or {}), mrn


# The three clauses the background pass reports rather than cuts, all of which are right as they
# stand: a denial ("no prior history of chronic hypertension"), a laboratory finding ("the lipid
# profile shows dyslipidaemia") and a list of cardiovascular risk factors, which is not a problem
# list. The count is pinned so no fourth slips in behind them.
HOW_MANY_CLAUSES_WANT_A_READING = 3


def test_no_background_names_a_disease_the_record_never_holds(cohorts):
    """The rule is settled: the pass has nothing left to take out of any background.

    The pass itself is the measure, rather than a second reading of the same rule written here: it
    knows that an item naming two illnesses stays while the record holds either of them, and that
    portal hypertension is not the hypertension a problem list means.
    """
    reported = []
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = copy.deepcopy(emr.get(patient["mrn_no"]) or [])
            held = the_conditions_the_record_accounts_for(patient, encounters)
            changed, loose = the_backgrounds_settled(encounters, held)
            assert not changed, f"{patient['mrn_no']}: {changed} backgrounds still to prune"
            reported += [f"{patient['mrn_no']} {one}" for one in loose]
    assert len(reported) == HOW_MANY_CLAUSES_WANT_A_READING, f"{len(reported)}: {reported}"


def test_no_note_looks_back_past_a_childs_birth(cohorts):
    """A child cannot recall an episode from before they were born."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) >= A_CHILD_IS_UNDER:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                age = the_age_at(patient, encounter)
                for written in _prose(encounter):
                    for match in AN_INTERVAL.finditer(written):
                        assert AN_INTERVAL.search(match.group(0))
                        counted = match.group(1)
                        if not counted:
                            continue
                        years = int(counted) * {"year": 365.25, "month": 30.4, "week": 7.0,
                                                "day": 1.0}[match.group(2).lower()] / 365.25
                        assert years <= age + AS_CLOSE_AS_A_NOTE_GETS_IT, \
                            f"{patient['mrn_no']} aged {age:.2f}: {match.group(0)}"


def test_no_note_prescribes_a_drug_that_does_not_exist(cohorts):
    """"Denosumabate" is a merge of two drug names and is not one of them."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for written in _prose(encounter):
                    assert not AN_INVENTED_DRUG.search(written), mrn
                for order in encounter.get("medications") or ():
                    assert not AN_INVENTED_DRUG.search(order["drug_name"]), mrn


def test_no_failing_kidney_is_given_a_weekly_bisphosphonate(cohorts):
    """A record whose latest eGFR withholds a bisphosphonate does not order one."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            rate = the_filtration_rate_now(encounters)
            if rate is None or rate >= A_BISPHOSPHONATE_IS_WITHHELD_UNDER:
                continue
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    assert not A_WEEKLY_BISPHOSPHONATE.search(order["drug_name"]), \
                        f"{mrn} at eGFR {rate}"


def test_every_artesunate_dose_follows_the_weight_measured_that_day(cohorts):
    """Artesunate is 2.4 mg/kg, or 3 mg/kg under twenty kilograms, from the day's own weight."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if mrn not in held:
                continue
            for encounter in encounters:
                weight = (encounter.get("vitals") or {}).get("weight_kg") or held[mrn]["weight_kg"]
                for order in encounter.get("medications") or ():
                    if "artesunate" not in order["drug_name"].lower() or not weight:
                        continue
                    rule = WEIGHT_BASED_DOSES["artesunate"]
                    wanted = _dose_this_body_wants(rule, weight)
                    assert abs(order["dosage"] - wanted) / wanted <= rule["tolerance"], \
                        f"{mrn} E{encounter['metadata']['event_index']}: " \
                        f"{order['dosage']} mg for {weight} kg, wanted {wanted} mg"


def test_a_small_body_gets_the_higher_dose_per_kilogram():
    """Under twenty kilograms artesunate is 3 mg/kg, and at or above it 2.4 mg/kg."""
    rule = WEIGHT_BASED_DOSES["artesunate"]
    assert _dose_this_body_wants(rule, 19.0) == pytest.approx(57.0)
    assert _dose_this_body_wants(rule, 20.0) == pytest.approx(48.0)


def test_a_treatment_dose_of_enoxaparin_rounds_to_a_syringe_that_exists():
    """Enoxaparin is dispensed in fixed syringes, so its weight-based dose lands on one."""
    rule = WEIGHT_BASED_DOSES["enoxaparin"]
    assert _dose_this_body_wants(rule, 63.6) == pytest.approx(60.0)
    assert _dose_this_body_wants(rule, 66.6) == pytest.approx(70.0)


def test_no_note_quotes_a_weight_no_day_of_the_record_weighed(cohorts):
    """A weight a visit measures is the reading its own chart holds, or the one before it.

    A stay's later days are weighed on days the chart holds no reading for, so this asks it of
    the blocks a visit writes on the day it was weighed.
    """
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            if mrn in A_CHILDS_CASE_IN_AN_ADULT_RECORD:
                continue
            for encounter in encounters:
                if not (encounter.get("vitals") or {}).get("weight_kg"):
                    continue
                weighed = the_body_weighed_at(tuple(encounters), encounter)
                for field, written in (the_note_of(encounter)).items():
                    if field not in A_BLOCK_WRITTEN_ON_THE_DAY_WEIGHED:
                        continue
                    for found in A_MEASURED_WEIGHT.finditer(written):
                        assert not it_quotes_nobodys_weighing(written, found, weighed), (
                            f"{mrn} {field}: note says {found.group('figure')} kg, chart says "
                            f"{weighed.today_kg} and last weighed {weighed.at_the_last_weighing_kg}")


def test_no_note_quotes_a_weight_no_day_of_the_stay_could_hold(cohorts):
    """Wherever a note measures a weight, it is within ten kilograms of the body admitted.

    Past that, no day of the stay could have taken the reading, whatever day the line describes.
    """
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            if mrn in A_CHILDS_CASE_IN_AN_ADULT_RECORD:
                continue
            for encounter in encounters:
                stored = (encounter.get("vitals") or {}).get("weight_kg")
                if not stored:
                    continue
                weighed = the_body_weighed_at(tuple(encounters), encounter)
                for field, written in (the_note_of(encounter)).items():
                    if not isinstance(written, str):
                        continue
                    for found in A_MEASURED_WEIGHT.finditer(written):
                        if not it_quotes_nobodys_weighing(written, found, weighed):
                            continue
                        assert abs(float(found.group("figure")) - stored) \
                            <= THE_SAME_BODY_WITHIN_KG, \
                            f"{mrn} {field}: note says {found.group('figure')} kg, chart {stored}"


def test_no_adult_record_is_narrated_as_an_infant(cohorts):
    """A patient of eighteen or more is never given an age counted in months."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if (held.get(mrn, {}).get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in encounters:
                for field, written in (the_note_of(encounter)).items():
                    if not isinstance(written, str):
                        continue
                    for found in AN_AGE_IN_MONTHS.finditer(written):
                        around = written[max(0, found.start() - 70):found.end() + 40]
                        if IT_IS_THE_BABYS.search(around):
                            continue
                        pytest.fail(f"{mrn} {field}: {found.group(0)}")


def test_no_record_reports_an_hiv_positive_patient_as_negative(cohorts):
    """A record that holds HIV never reads a test of it as negative at a reactive encounter."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if not any("HIV" in condition
                       for condition in (held.get(mrn, {}).get("medical_conditions") or ())):
                continue
            for encounter in encounters:
                if not the_serology_is_reactive(encounter):
                    continue
                for field, written in (the_note_of(encounter)).items():
                    if not isinstance(written, str):
                        continue
                    for found in AN_HIV_TEST_READ_AS_NEGATIVE.finditer(written):
                        if IT_IS_ANOTHER_ANTIGEN.search(
                                written[max(0, found.start() - 10):
                                        found.end() + HOW_FAR_ANOTHER_ANTIGEN_SITS]):
                            continue
                        pytest.fail(f"{mrn} {field}: {found.group(0)}")


def test_no_highlight_quotes_a_figure_its_own_panel_denies(cohorts):
    """A header highlight gives the figure the panel beside it recorded, or none at all."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            for entry in patient.get("expected_event_timeline") or ():
                encounter = the_encounter_the_entry_is_about(encounters, entry)
                if encounter is None:
                    continue
                recorded = the_values_by_name(encounter)
                prose = the_prose_of(encounter)
                for highlight in ((entry.get("key_highlights") or {}).get("lab_highlights") or ()):
                    left = Counter()
                    the_highlight_settled(highlight, recorded, prose, left)
                    assert not left[A_HIGHLIGHT_CORRECTED] and not left[A_PANEL_CORRECTED], \
                        f"{patient['mrn_no']}: {highlight}"


def test_a_reading_written_differently_is_the_same_reading():
    """Punctuation and a trailing zero do not make two figures two results."""
    assert they_are_the_same_reading("6.0 mmol/L", "6 mmol/L")
    assert they_are_the_same_reading("1860 pg/mL", "1,860 pg/mL")
    assert not they_are_the_same_reading("8.8 g/dL", "9 g/dL")
    assert not they_are_the_same_reading("6 mmol/L", "6 g/L")


def test_a_bare_figure_in_a_note_is_not_a_quotation():
    """A note has to give the unit beside a figure, or the metric's own name in front of it."""
    assert not the_note_quotes("admitted 7 days ago, 7 episodes overnight", "7 x10^9/L", "platelet count")
    assert the_note_quotes("platelets fell to 7 x10^9/L", "7 x10^9/L", "platelet count")
    assert the_note_quotes("urine protein 2+ on dipstick", "2+", "protein")
    assert not the_note_quotes("2 litres of fluid given", "2+", "protein")


def test_a_panel_drawn_twice_keeps_the_figure_the_highlight_chose(cohorts):
    """A highlight of a repeated panel reports the draw worth reporting, and is not overwritten.

    This pinned PT000189's thirteenth entry against `encounters[12]`, which is that record's
    eighteenth visit: its visits are numbered 1, 2, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, and
    the figure it pinned was held by neither the visit it counted to nor the one the entry is
    about. PT000110's third visit draws a haemoglobin twice and its highlight keeps the first.
    """
    patients, emr, _ = cohorts[0]
    entry = next(entry for entry in next(patient for patient in patients
                                         if patient["mrn_no"] == "PT000110")["expected_event_timeline"]
                 if entry["event_index"] == 3)
    highlights = (entry["key_highlights"] or {})["lab_highlights"]
    assert any("Hemoglobin 7.0 g/dL" in highlight for highlight in highlights)
    drawn = the_values_by_name(the_encounter_the_entry_is_about(emr["PT000110"], entry))
    assert len({metric["observed_value"]
                for metric in drawn[("Full Blood Count", "hemoglobin")]}) > 1


def test_one_sample_gives_one_cell_volume(cohorts):
    """A cell volume quoted outside the blood count is one the blood count of that draw recorded."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                measured = _the_volumes_of(encounter, measured=True)
                quoted = _the_volumes_of(encounter, measured=False)
                if not measured or not quoted:
                    continue
                recorded = {reading(metric["observed_value"]) for metric in measured}
                for metric in quoted:
                    assert reading(metric["observed_value"]) in recorded, \
                        f"{mrn}: {metric['observed_value']} against {sorted(str(f) for f in recorded)}"


def test_the_nearest_draw_is_the_one_a_copy_takes(cohorts):
    """A microcytic copy lands on the microcytic count, not on an arbitrary day of the stay."""
    drawn = [{"observed_value": "92 fL", "reference_range": "80-100 fL"},
             {"observed_value": "61 fL", "reference_range": "80-100 fL"}]
    assert the_nearest_of(drawn, 68.0) == "61 fL"
    assert the_nearest_of(drawn, 90.0) == "92 fL"
    assert the_nearest_of(drawn, None) is None


def test_a_finding_is_not_turned_into_its_opposite():
    """Replacing a value is a correction only while it stays on the same side of its range."""
    macrocytic = {"observed_value": "108 fL", "reference_range": "80-100 fL"}
    assert not the_finding_survives(macrocytic, "94 fL")
    assert the_finding_survives(macrocytic, "113 fL")


def test_the_blood_count_is_the_panel_that_measures_the_index():
    """The pass holds the copies to the blood count, not to each other."""
    assert THE_COUNT_THAT_MEASURES_IT == "Full Blood Count"


def test_every_blood_count_agrees_with_its_own_arithmetic(cohorts):
    """A cell volume is the haematocrit over the red cell count, so any two of them fix the third."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                        continue
                    lines = the_lines_of(panel.get("metrics") or [])
                    if any(name not in lines for name in THE_IDENTITY_NEEDS):
                        continue
                    if lines["volume"].figure <= 0 or lines["red cells"].figure <= 0:
                        continue
                    assert rounding_can_explain_it(lines), (
                        f"{mrn}: {lines['red cells'].written} against haematocrit "
                        f"{lines['haematocrit'].written} and volume {lines['volume'].written}")


def test_a_written_figure_claims_the_precision_it_is_written_to():
    """A haematocrit written 53.8 claims a tenth; one written 54 claims a whole point."""
    tenths = the_lines_of([{"name": "Haematocrit", "observed_value": "53.8 %"}])["haematocrit"]
    whole = the_lines_of([{"name": "Haematocrit", "observed_value": "54 %"}])["haematocrit"]
    assert the_half_step_of(tenths) == pytest.approx(0.05)
    assert the_half_step_of(whole) == pytest.approx(0.5)


def test_every_result_is_flagged_by_its_own_range(cohorts):
    """`is_abnormal` says what the value and the range beside it say, wherever they compare."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        beyond = outside_range(metric.get("observed_value"),
                                               metric.get("reference_range"))
                        if beyond is None:
                            continue
                        assert metric.get("is_abnormal") == beyond, (
                            f"{mrn} {metric.get('name')}: {metric.get('observed_value')} against "
                            f"{metric.get('reference_range')} flagged {metric.get('is_abnormal')}")


def test_a_counts_unit_is_matched_with_its_own_exponent():
    """A red cell count's figure is never written over a white cell count that happened to hold it."""
    assert "12" in _unit_pattern("x10^12/L")
    assert "12" not in _unit_pattern("x10^9/L")
    assert _unit_pattern("%") is None


def test_no_empty_highlight_names_a_test_the_encounter_has_no_record_of(cohorts):
    """A highlight that states no result, for a panel the visit never ran, claims nothing."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            for entry in patient.get("expected_event_timeline") or ():
                encounter = the_encounter_the_entry_is_about(encounters, entry)
                if encounter is None:
                    continue
                ran = the_panels_the_chart_ran(encounter)
                prose = the_prose_of(encounter)
                for highlight in ((entry.get("key_highlights") or {}).get("lab_highlights") or ()):
                    if ":" not in highlight:
                        continue
                    name, summary = highlight.split(":", 1)
                    if summary.strip() not in IT_STATES_NO_RESULT:
                        continue
                    assert the_test_named(name.strip()) in ran or the_note_mentions(prose, name.strip()), \
                        f"{patient['mrn_no']}: {highlight}"


def test_no_patient_lends_their_name_to_the_alpha_fetoprotein(cohorts):
    """The analyte is named for a Greek letter, not for whoever the record happens to be about."""
    for patients, _, _ in cohorts:
        for patient in patients:
            for entry in patient.get("expected_event_timeline") or ():
                for highlight in ((entry.get("key_highlights") or {}).get("lab_highlights") or ()):
                    assert not A_NAME_WHERE_THE_LETTER_BELONGS.search(highlight), \
                        f"{patient['mrn_no']}: {highlight}"


def test_the_letter_keeps_whichever_hyphen_the_record_wrote(cohorts):
    """Restoring the analyte does not also rewrite the hyphen, which would fight the renaming."""
    assert the_analyte_restored("Betty-Fetoprotein: 6 ng/mL") == "Alpha-Fetoprotein: 6 ng/mL"
    assert the_analyte_restored("Betty\u2011Fetoprotein: 6 ng/mL") == "Alpha\u2011Fetoprotein: 6 ng/mL"
    assert the_analyte_restored("Alpha\u2011Fetoprotein: 6 ng/mL") == "Alpha\u2011Fetoprotein: 6 ng/mL"


def test_no_picture_is_filed_among_the_results(cohorts):
    """A chest film and an ECG are not laboratory panels."""
    for patients, _, _ in cohorts:
        for patient in patients:
            for entry in patient.get("expected_event_timeline") or ():
                for highlight in ((entry.get("key_highlights") or {}).get("lab_highlights") or ()):
                    assert not IT_IS_A_PICTURE.match(highlight), f"{patient['mrn_no']}: {highlight}"


def test_one_test_called_several_things_is_one_test():
    """The groups are what let a header and a chart that spell a panel differently be compared."""
    assert the_test_named("Renal Function Panel") == the_test_named("Electrolytes and Renal Function")
    assert the_test_named("CBC") == the_test_named("Full Blood Count")
    assert the_test_named("Urinalysis") == the_test_named("Urinalysis (Dipstick)")
    assert the_test_named("Sputum Smear Microscopy for AFB") != the_test_named("GeneXpert")


A_QUALITATIVE_PANEL = Template("Malaria Rapid Diagnostic Test", "Whole Blood / Serum",
                               (("P. falciparum HRP2 antigen", "Negative"),))
A_NUMERIC_PANEL = Template("C-Reactive Protein", "Whole Blood / Serum", (("CRP", "<5 mg/L"),))


def test_a_qualitative_result_unlike_its_range_is_abnormal():
    """A range that states the normal answer makes any other answer the abnormal one."""
    assert the_abnormality_of("Positive", "Negative")
    assert not the_abnormality_of("Negative", "Negative")
    assert the_abnormality_of("E. coli", "No growth")
    assert not the_abnormality_of("Non-reactive", "Non-reactive")


def test_a_reading_is_only_written_in_the_form_its_range_takes():
    """"Severely elevated" is not a number and a numeric range cannot judge it."""
    assert it_reads_against("27.8 mmol/L", "3.9-7.8 mmol/L")
    assert not it_reads_against("severely elevated", "3.9-7.8 mmol/L")
    assert it_reads_against("Positive", "Negative")
    assert not it_reads_against("228 mg/L", "Negative")
    assert the_lines_the_header_states("severely elevated", A_NUMERIC_PANEL) is None


def test_a_bare_value_belongs_to_a_panel_that_reports_one_line():
    """"Malaria Rapid Diagnostic Test: Negative" names the test in front of the colon."""
    assert the_lines_the_header_states("Negative", A_QUALITATIVE_PANEL) == \
        {"P. falciparum HRP2 antigen": "Negative"}
    assert the_lines_the_header_states("P. falciparum HRP2 antigen Positive", A_QUALITATIVE_PANEL) == \
        {"P. falciparum HRP2 antigen": "Positive"}


def test_a_panel_written_from_a_header_carries_every_line_and_its_range():
    """A panel is written whole or not at all, with the range the corpus reports it against."""
    panel = the_panel_written(A_QUALITATIVE_PANEL, {"P. falciparum HRP2 antigen": "Positive"})
    assert panel["panel_name"] == "Malaria Rapid Diagnostic Test"
    assert panel["specimen"] == "Whole Blood / Serum"
    assert panel["metrics"] == [{"name": "P. falciparum HRP2 antigen", "observed_value": "Positive",
                                 "reference_range": "Negative", "is_abnormal": True}]


def test_a_panels_template_is_the_shape_the_corpus_writes_most(cohorts):
    """The commonest shape is the panel as the corpus means it; the rarest can be a stub."""
    templates = the_templates_of({name: emr for name, (_, emr, _) in
                                  zip(("main", "eval"), cohorts)})
    blood_count = templates[the_test_named("Full Blood Count")]
    assert len(blood_count.lines) > 3, [name for name, _ in blood_count.lines]
    assert all(limits for _, limits in blood_count.lines)


# A mid-upper-arm circumference is a routine adult nutrition screen and reads 25-32 cm in these
# records; only a figure in a small child's range is somebody else's measurement.
AN_ARM_CIRCUMFERENCE_STATED = re.compile(
    r"(?i)(?:MUAC|mid[\s\u2011-]*upper[\s\u2011-]*arm(?:\s+circumference)?)[^0-9\n]{0,24}(\d+(?:\.\d+)?)")
A_GROWTH_CHART = re.compile(r"(?i)\d+(?:st|nd|rd|th)\s*(?:centile|percentile)|\bcentile\b")
IT_IS_A_CHILD_FAILING_TO_GROW = re.compile(r"(?i)poor weight gain|failure to thrive|faltering growth")
IT_IS_SOMEBODY_ELSES_INFANT = re.compile(r"(?i)\b(?:infant|baby|newborn|neonate)\b")


def test_no_adult_chart_records_a_childs_measurement(cohorts):
    """A head circumference is taken in infancy, and a child's arm circumference is not an adult's."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if (held.get(mrn, {}).get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in encounters:
                vitals = encounter.get("vitals") or {}
                assert vitals.get("head_cm") is None, f"{mrn}: head {vitals.get('head_cm')}"
                arm = vitals.get("muac_cm")
                assert arm is None or arm >= AN_ADULT_ARM_IS_WIDER_THAN_CM, f"{mrn}: MUAC {arm}"


def test_the_measures_only_a_child_is_given_are_named():
    """The pass clears exactly the two fields a grown body has no reading for."""
    assert A_MEASURE_ONLY_A_CHILD_IS_GIVEN == ("head_cm", "muac_cm")


def test_no_adult_note_plots_a_weight_on_a_growth_chart(cohorts):
    """A centile line is a child's chart; an adult's weight is reported against a previous one."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if (held.get(mrn, {}).get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    found = A_GROWTH_CHART.search(written)
                    assert found is None, f"{mrn} {field}: {found.group(0)}"


def test_no_adult_note_states_a_small_childs_arm_circumference(cohorts):
    """An arm circumference is measured in adults too; a figure under the adult range is not theirs."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if (held.get(mrn, {}).get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    for found in AN_ARM_CIRCUMFERENCE_STATED.finditer(written):
                        assert float(found.group(1)) >= AN_ADULT_ARM_IS_WIDER_THAN_CM, \
                            f"{mrn} {field}: {found.group(0)}"


def test_no_adult_is_described_as_failing_to_grow(cohorts):
    """Poor weight gain is how a clinic describes a child; an adult loses weight."""
    for patients, emr, _ in cohorts:
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, encounters in emr.items():
            if (held.get(mrn, {}).get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    for found in IT_IS_A_CHILD_FAILING_TO_GROW.finditer(written):
                        around = written[max(0, found.start() - 120):found.end() + 40]
                        if IT_IS_SOMEBODY_ELSES_INFANT.search(around):
                            continue
                        pytest.fail(f"{mrn} {field}: {found.group(0)}")


def test_no_qualitative_result_is_summarised_as_a_range(cohorts):
    """A test whose answer is a word has no normal range for the header to place it within."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            for entry in patient.get("expected_event_timeline") or ():
                encounter = the_encounter_the_entry_is_about(encounters, entry)
                if encounter is None:
                    continue
                panels = the_panels_of(encounter)
                for highlight in ((entry.get("key_highlights") or {}).get("lab_highlights") or ()):
                    assert the_highlight_stated(highlight, panels, panels) is None, \
                        f"{patient['mrn_no']}: {highlight}"


def test_no_inhaled_anticholinergic_is_ordered_in_milligrams(cohorts):
    """Tiotropium is micrograms: a milligram order is a thousandfold overdose."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    if "tiotropium" in order["drug_name"].lower():
                        assert order["dosage_unit"] in TIOTROPIUM_IS_MEASURED_IN, mrn
                    if "nifedipine" in order["drug_name"].lower():
                        assert order["dosage"] <= NIFEDIPINE_REACHES_AT_MOST, mrn


def test_no_two_stays_hold_the_same_night(cohorts):
    """A patient is in one bed at a time, unless the second record is the first escalating."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            stays = the_stays_in(encounters)
            for earlier, later in zip(stays, stays[1:]):
                start = abs(days_ago(str(earlier["metadata"]["date_offset"])) or 0)
                nights = earlier.get("length_of_stay_days") or 1
                arrival = abs(days_ago(str(later["metadata"]["date_offset"])) or 0)
                if arrival <= start - nights:
                    continue
                assert it_is_the_same_admission_escalating(earlier, later), \
                    (f"{mrn}: E{earlier['metadata']['event_index']} for {nights} nights, then "
                     f"E{later['metadata']['event_index']} {start - arrival:.0f} days later")


def test_the_settings_a_patient_is_kept_in_are_ordered_by_intensity():
    """The transfer rule reads the setting's position, so the order has to mean something."""
    assert A_BED == ("Inpatient Ward", "ICU / Intensive Care")


def test_no_segment_claims_a_condition_the_record_cannot_account_for(cohorts):
    """A life-threatening presentation names an illness the record holds somewhere."""
    for patients, emr, seeds in cohorts:
        for patient in patients:
            mrn = patient["mrn_no"]
            view = checks.build_record(patient, list(emr.get(mrn) or []), seeds.get(mrn) or {})
            held = [encounter.diagnosis_text for encounter in view.encounters] + list(view.conditions)
            for segment in view.segments:
                if segment.severity != "Life Threatening" or not segment.linked:
                    continue
                assert any(checks.same_condition(segment.condition, one) for one in held), \
                    f"{mrn} {segment.label}: {segment.condition}"


# The childhood algorithm covers the under-fives: its danger signs, its feeding questions and its
# diarrhoea plans all stop there.
IMCI_REACHES_TO = 5.0
A_CHILD_PROTOCOL = re.compile(r"\bIMCI\b|integrated management of childhood|\bplan [ABC]:"
                              r"|childhood danger sign|under-?five", re.IGNORECASE)
A_PAEDIATRIC_RANGE = re.compile(r"pae?diatric (?:range|limit|reference|normal)", re.IGNORECASE)
# What a note calls the patient when the template came from a child's record.
A_CHILD_IS_THE_PATIENT = re.compile(r"\bthe (?:child|infant|toddler)\b", re.IGNORECASE)
IT_IS_SOMEBODY_ELSES_CHILD = re.compile(
    r"\b(?:her|his|their|its|a|an|adult|one)\s*$", re.IGNORECASE)
HOW_FAR_BACK_A_POSSESSIVE_REACHES = 12


def test_no_ghanaian_of_seventy_is_uninsured(cohorts):
    """Ghana's scheme enrols everyone of that age for nothing, so nobody there is uninsured."""
    for patients, _, _ in cohorts:
        for patient in patients:
            if patient.get("nationality") != WHERE_THE_OLD_ARE_ENROLLED:
                continue
            if float(patient.get("age") or 0) < THE_SCHEME_ENROLS_THEM_FREE_FROM:
                continue
            assert patient.get("has_insurance"), patient["mrn_no"]


def test_nobody_under_eighteen_is_married(cohorts):
    """A minor's record carries no marriage, cohabitation, widowhood or divorce."""
    for patients, _, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 99) >= NOBODY_IS_MARRIED_UNDER:
                continue
            assert not A_MARRIAGE.search(str(patient.get("marital_status") or "")), \
                f"{patient['mrn_no']} at {patient['age']}: {patient['marital_status']}"


def test_no_adult_is_called_a_boy_or_a_girl(cohorts):
    """A figure beside the noun settles it: nobody is a fifty-eight-year-old boy."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                for written in _prose(encounter):
                    found = A_CHILDHOOD_NOUN.search(written)
                    assert not found, (f"{patient['mrn_no']} "
                                       f"E{encounter['metadata']['event_index']}: {found.group(0)}")


def test_no_adults_narrative_calls_the_patient_a_child(cohorts):
    """The ward narrative describes the body it is about, not a child's."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                body = (encounter.get("note") or {}).get("note") or {}
                for field in IT_NARRATES_THE_ADMISSION:
                    written = body.get(field)
                    if not isinstance(written, str):
                        continue
                    for found in A_CHILD_IS_THE_PATIENT.finditer(written):
                        lead = written[max(0, found.start()
                                           - HOW_FAR_BACK_A_POSSESSIVE_REACHES):found.start()]
                        assert IT_IS_SOMEBODY_ELSES_CHILD.search(lead), \
                            (f"{patient['mrn_no']} E{encounter['metadata']['event_index']} "
                             f"[{field}]: {found.group(0)}")


def test_the_adult_noun_is_written_for_both_sexes():
    """The correction needs a word for each sex, or it writes "adult" into a sentence."""
    assert set(AS_AN_ADULT_IS_CALLED) == {"M", "F"}


def test_the_subjective_field_keeps_its_proxy():
    """"His adult child. The child reports..." is the son who brought him in, and he stays.

    The protection is the field the sentence is in, not the words around it: a proxy speaks in
    `subjective`, which the correction does not read, and the lead guard alone cannot tell a son
    from a template.
    """
    said = "Etienne arrived with his adult child. The child reports that he drank bleach."
    patient = {"mrn_no": "PT000000", "age": 79, "sex": "M"}
    encounters = [{"metadata": {"event_index": 1},
                   "note": {"note": {"subjective": said,
                                     "daily_notes": "The child became more comfortable."}}}]
    the_record_settled(patient, encounters)
    body = encounters[0]["note"]["note"]
    assert body["subjective"] == said
    assert body["daily_notes"] == "The patient became more comfortable."
    assert "subjective" not in IT_NARRATES_THE_ADMISSION


def test_no_childhood_protocol_is_applied_past_the_age_it_covers(cohorts):
    """IMCI stops at five, so a note on an older child does not quote it."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) <= IMCI_REACHES_TO:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                for written in _prose(encounter):
                    found = A_CHILD_PROTOCOL.search(written)
                    assert not found, (f"{patient['mrn_no']} at {patient['age']} "
                                       f"E{encounter['metadata']['event_index']}: {found.group(0)}")


def test_no_adult_is_measured_against_a_paediatric_range(cohorts):
    """An adult's observations are read against adult ranges."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) < AN_ADULT_IS:
                continue
            for encounter in emr.get(patient["mrn_no"]) or ():
                for written in _prose(encounter):
                    found = A_PAEDIATRIC_RANGE.search(written)
                    assert not found, (f"{patient['mrn_no']} "
                                       f"E{encounter['metadata']['event_index']}: {found.group(0)}")


# ---------------------------------------------------------------------------------------------
# A trade named for the person who works it.

def test_no_womans_trade_is_named_for_a_man(cohorts):
    """No woman is called a fisherman or a businessman."""
    for patients, _, _ in cohorts:
        for patient in patients:
            if patient.get("sex") != "F":
                continue
            occupation = patient.get("occupation") or ""
            assert not re.search(r"\b(?:fisherman|businessman)\b", occupation, re.I), \
                f"{patient['mrn_no']}: {occupation}"


def test_no_mans_trade_is_named_for_a_woman(cohorts):
    """No man is called a seamstress, except in the pair spelling that offers both words."""
    for patients, _, _ in cohorts:
        for patient in patients:
            if patient.get("sex") != "M":
                continue
            occupation = patient.get("occupation") or ""
            if IT_OFFERS_BOTH_WORDS.search(occupation):
                continue
            assert not re.search(r"\b(?:seamstress|businesswoman)\b", occupation, re.I), \
                f"{patient['mrn_no']}: {occupation}"


def test_the_pair_spelling_names_the_trade_and_is_left_alone():
    """"Tailor / seamstress" offers both words, so neither sex has it rewritten."""
    assert as_the_worker_would_be_called("Tailor / seamstress", "M") == "Tailor / seamstress"
    assert as_the_worker_would_be_called("Tailor / seamstress", "F") == "Tailor / seamstress"


def test_a_renamed_trade_keeps_its_capital():
    """A word at the start of the field stays capitalised and one inside it does not."""
    assert as_the_worker_would_be_called("Fisherman", "F") == "Fisherwoman"
    assert as_the_worker_would_be_called("Retired fisherman", "F") == "Retired fisherwoman"


def test_a_trade_that_names_no_sex_is_untouched():
    """Fishmonger and tailor name the job, so both sexes keep them."""
    for trade in ("Fishmonger", "Fish trader (fishmonger)", "Tailor", "Apprentice tailor"):
        assert as_the_worker_would_be_called(trade, "M") == trade
        assert as_the_worker_would_be_called(trade, "F") == trade


# ---------------------------------------------------------------------------------------------
# A pregnancy field that follows the pregnancy the record holds.

def test_no_record_of_an_ended_pregnancy_says_she_was_never_pregnant(cohorts):
    """An ectopic pregnancy and a miscarriage are pregnancies the patient had."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if patient.get("pregnancy_status") != PregnancyStatus.NONE.value:
                continue
            assert when_a_pregnancy_last_ended(emr.get(patient["mrn_no"]) or []) is None, \
                patient["mrn_no"]


def test_no_pregnancy_is_under_way_days_after_the_one_that_ended(cohorts):
    """A pregnancy cannot be known again sooner than ovulation and a positive test allow."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if patient.get("pregnancy_status") != PregnancyStatus.CURRENTLY_PREGNANT.value:
                continue
            ended = when_a_pregnancy_last_ended(emr.get(patient["mrn_no"]) or [])
            assert ended is None or ended >= A_NEW_PREGNANCY_CAN_BE_KNOWN_AFTER_DAYS, \
                f"{patient['mrn_no']}: {ended} days"


def test_a_pregnancy_in_a_differential_is_not_a_pregnancy_anybody_had():
    """"ectopic pregnancy" weighed up as a cause of abdominal pain settles nothing."""
    weighing_it_up = [{"metadata": {"date_offset": "-4 months",
                                    "linked_condition": "Acute abdominal pain triage"}}]
    assert when_a_pregnancy_last_ended(weighing_it_up) is None


def test_a_field_already_saying_she_was_pregnant_is_left_alone():
    """Breastfeeding and a history of pregnancy both already say it, so neither is rewritten."""
    for already in (PregnancyStatus.BREASTFEEDING.value,
                    PregnancyStatus.HISTORY_OF_PREGNANCY.value):
        assert what_the_field_should_say(already, 2.0) is None


# ---------------------------------------------------------------------------------------------
# A visit a tubal pregnancy could have ruptured after.

def test_no_visit_sees_a_pregnancy_in_the_uterus_before_a_tubal_rupture(cohorts):
    """A pregnancy seen in the uterus cannot rupture in the tube afterwards."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            visits = {encounter["metadata"]["event_index"]: encounter
                      for encounter in emr.get(patient["mrn_no"]) or []}
            ruptured = [index for index, encounter in visits.items()
                        if "ectopic" in str(encounter["metadata"].get("linked_condition")
                                            or "").lower()]
            if not ruptured:
                continue
            first_rupture = min(ruptured)
            for index, encounter in visits.items():
                if index >= first_rupture:
                    continue
                written = json.dumps(encounter, ensure_ascii=False)
                assert not re.search(r"live intrauterine|intrauterine (?:fetus|gestation)\b|"
                                     r"fundal height \d|fetal heart rate \d", written, re.I), \
                    f"{patient['mrn_no']} E{index} before the rupture at E{first_rupture}"


def test_no_note_ends_a_sentence_on_a_missing_measurement(cohorts):
    """A sentence breaking off on "approximately." has lost the figure it was about to give."""
    dangling = re.compile(r"\b(?:approximately|approx|roughly|measuring|namely|versus)\s*\."
                          r"(?!\s*\d)", re.I)
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if isinstance(written, str):
                        assert not dangling.search(written), \
                            f"{mrn} E{encounter['metadata']['event_index']} {field}"


# ---------------------------------------------------------------------------------------------
# One mechanism and one limb.

def test_no_child_is_in_three_major_accidents(cohorts):
    """Two serious accidents is a hard childhood; three is a chart assembled out of other children.

    One record reaches two and is the only one in either cohort that does: a near-drowning and a
    road traffic polytrauma, each quoted by a conversation built on it. The third it used to carry
    was also the one whose own note, summary, code and acuity disagreed with each other, which is
    what marked it as the spurious one.
    """
    major = re.compile(r"drowning|polytrauma|road traffic|severe burns|stabbing|gunshot|"
                       r"blast|crush", re.I)
    for patients, emr, _ in cohorts:
        for patient in patients:
            if (patient.get("age") or 99) >= A_CHILD_IS_UNDER_YEARS:
                continue
            accidents = [encounter["metadata"]["event_index"]
                         for encounter in emr.get(patient["mrn_no"]) or []
                         if major.search(str(encounter["metadata"].get("linked_condition") or ""))]
            assert len(accidents) <= 2, f"{patient['mrn_no']}: {accidents}"


def test_a_visits_summary_names_the_limb_its_own_note_names(cohorts):
    """A note about a forearm and a summary about a lower leg are not the same visit."""
    an_arm = re.compile(r"forearm|radius|ulna|humerus|wrist", re.I)
    a_leg = re.compile(r"lower leg|tibia|fibula|femur|thigh|ankle", re.I)
    for patients, emr, _ in cohorts:
        for patient in patients:
            summaries = {entry.get("event_index"): str(entry.get("encounter_summary") or "")
                         for entry in patient.get("expected_event_timeline") or []}
            for encounter in emr.get(patient["mrn_no"]) or []:
                written = " ".join(value for value in the_note_of(encounter).values()
                                   if isinstance(value, str))
                summary = summaries.get(encounter["metadata"]["event_index"], "")
                if not an_arm.search(written) or a_leg.search(written):
                    continue
                assert not a_leg.search(summary), \
                    f"{patient['mrn_no']} E{encounter['metadata']['event_index']}"


# ---------------------------------------------------------------------------------------------
# A dose a child's body can take.

def test_every_childs_order_sits_inside_the_paediatric_range(cohorts):
    """The corpus's own mg/kg bounds, which now cover diclofenac too."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if (patient.get("age") or 99) >= checks.rules.PAEDIATRIC_DOSING_MAX_AGE:
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                weight = (encounter.get("vitals") or {}).get("weight_kg") or patient.get("weight_kg")
                if not weight:
                    continue
                for order in encounter.get("medications") or ():
                    assert checks._paediatric_dose_problem(order, float(weight)) is None, \
                        f"{patient['mrn_no']} E{encounter['metadata']['event_index']}"


def test_diclofenac_has_a_paediatric_range_of_its_own():
    """A drug absent from the table is a drug no dose of which can be too large."""
    assert "diclofenac" in checks.rules.PAEDIATRIC_MG_PER_KG_DOSE


def test_a_once_daily_diclofenac_order_in_an_adolescent_is_within_range():
    """1-3 mg/kg a day given in one dose is a real order and must not be flagged."""
    order = {"drug_name": "Diclofenac", "dosage": 75.0, "dosage_unit": "mg"}
    assert checks._paediatric_dose_problem(order, 41.4) is None


def test_an_adult_diclofenac_tablet_in_a_small_child_is_flagged():
    """Three and a half milligrams per kilogram is more in one dose than a whole day's maximum."""
    order = {"drug_name": "Diclofenac", "dosage": 75.0, "dosage_unit": "mg"}
    assert checks._paediatric_dose_problem(order, 20.9) is not None


# ---------------------------------------------------------------------------------------------
# A care plan standing on the latest review.

def test_no_care_plan_reads_only_an_old_review(cohorts):
    """A plan for what to do next has to see the illness as it is now."""
    for patients, emr, seeds in cohorts:
        for mrn, record in seeds.items():
            visits = the_visits_of(emr.get(mrn) or [])
            for session in record.get("sessions") or ():
                held_on = days_ago(session.get("date_offset") or "")
                for segment in session.get("segments") or ():
                    assert the_review_it_should_stand_on(segment, held_on, visits) is None, \
                        f"{mrn}/{session['session_id']}/{segment['segment_id']}"


def test_the_latest_of_takes_the_most_recent_visit():
    """Fewest days ago is the most recent, which is the one a plan has to stand on."""
    assert the_latest_of([(600.0, 2), (270.0, 3), (65.0, 5)]) == 5


def test_the_latest_of_takes_nothing_from_nothing():
    """A plan already reading the newest visit has no later one to be given."""
    assert the_latest_of([]) is None


# ---------------------------------------------------------------------------------------------
# A forearm fracture filed as a forearm.

@pytest.fixture(scope="module")
def forearm_fractures(cohorts):
    """Every visit of the condition both templates were writing, with its timeline entry."""
    found = []
    for patients, emr, _ in cohorts:
        for patient in patients:
            entries = {entry.get("event_index"): entry
                       for entry in patient.get("expected_event_timeline") or ()}
            for encounter in emr.get(patient["mrn_no"]) or ():
                if it_is_one_of_these_fractures(encounter):
                    found.append((patient["mrn_no"], encounter,
                                  entries.get(encounter["metadata"].get("event_index"))))
    return found


def test_the_corpus_holds_these_fractures(forearm_fractures):
    """The guard reaches them, so the rules below are testing something."""
    assert len(forearm_fractures) >= 31


def test_no_forearm_fracture_is_summarised_as_a_broken_leg(forearm_fractures):
    """The summary is the layer a conversation quotes, so its limb has to be the right one."""
    for mrn, encounter, entry in forearm_fractures:
        summary = str((entry or {}).get("encounter_summary") or "")
        assert not IT_IS_A_LEG.search(summary), \
            f"{mrn} E{encounter['metadata']['event_index']}: {summary[:90]}"
        assert not it_describes_the_other_limb(summary), \
            f"{mrn} E{encounter['metadata']['event_index']}: {summary[:90]}"


def test_no_forearm_fracture_examines_a_leg(forearm_fractures):
    """A lower leg nobody diagnosed, imaged or treated is the other template's limb."""
    for mrn, encounter, _ in forearm_fractures:
        written = " ".join(value for value in the_note_of(encounter).values()
                           if isinstance(value, str))
        assert not IT_IS_A_LEG.search(written), f"{mrn} E{encounter['metadata']['event_index']}"


def test_no_forearm_fracture_carries_the_lower_legs_code(forearm_fractures):
    """S82.9 is a fracture of the lower leg and belongs to no forearm."""
    for mrn, encounter, _ in forearm_fractures:
        written = json.dumps(encounter, ensure_ascii=False)
        assert A_CODE_FOR_THE_OTHER_LIMB not in written, \
            f"{mrn} E{encounter['metadata']['event_index']}"


def test_no_forearm_radiograph_is_filed_as_a_cross_section(forearm_fractures):
    """"AP and lateral" is a radiograph's view, and no CT is reported in it."""
    for mrn, encounter, _ in forearm_fractures:
        for image in encounter.get("imaging_results") or ():
            assert not it_was_a_plain_film(image), \
                f"{mrn} E{encounter['metadata']['event_index']}"


def test_a_fracture_summary_dates_the_collision_as_its_own_note_does(forearm_fractures):
    """One interval is sampled for the note and another for the summary, and they must agree."""
    for mrn, encounter, entry in forearm_fractures:
        interval = when_the_note_says_it_happened(encounter)
        said = THE_SUMMARY_DATES_IT.search(str((entry or {}).get("encounter_summary") or ""))
        if interval is None or said is None:
            continue
        assert said.group(1) == interval, \
            f"{mrn} E{encounter['metadata']['event_index']}: {said.group(1)!r} vs {interval!r}"


def test_no_fresh_fracture_is_a_chronic_decompensation(forearm_fractures):
    """Being hit by a motorcycle is not a chronic illness decompensating."""
    for mrn, encounter, _ in forearm_fractures:
        assert encounter["metadata"].get("acuity") != IT_IS_NOT_A_DECOMPENSATION, \
            f"{mrn} E{encounter['metadata']['event_index']}"


def test_the_two_templates_for_this_fracture_name_the_same_bone():
    """One condition, one limb: the eval template follows the one that writes the notes."""
    import data.encounter_templates  # noqa: F401  (registers the authored templates)
    from data.encounter_clinical_library import CLINICAL_TEMPLATES
    from data.eval_clinical_templates import CONDITION_LIBRARY
    written = CONDITION_LIBRARY[THE_INJURY]
    for line in list(written["symptoms"]) + list(written["exam_findings"]):
        assert not IT_IS_A_LEG.search(line), line
        assert not it_describes_the_other_limb(line), line
    assert written["icd10"].startswith("S52")
    assert "forearm" in CLINICAL_TEMPLATES[THE_INJURY].diagnosis.lower()


def test_the_note_interval_keeps_its_own_typography():
    """A note writing "4-5 days" with a non-breaking hyphen hands that spelling back."""
    encounter = {"metadata": {},
                 "note": {"note": {"subjective": "after a motorcycle collision 4‑5 days ago."}}}
    assert when_the_note_says_it_happened(encounter) == "4‑5 days"


def test_a_note_that_never_dates_the_collision_asks_for_no_interval():
    """An inpatient note with no history field leaves the summary's own interval alone."""
    assert when_the_note_says_it_happened({"metadata": {}, "note": {}}) is None


# ---------------------------------------------------------------------------------------------
# A study called by the machine its own view names.

def test_no_cross_section_is_reported_in_a_plain_films_view(cohorts):
    """A view says which machine took the picture, and the two cannot disagree."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for image in encounter.get("imaging_results") or ():
                    assert not it_was_a_plain_film(image), \
                        (f"{mrn} E{encounter['metadata']['event_index']}: "
                         f"{image.get('anatomical_site')} {image.get('view')!r}")


def test_no_note_calls_a_plain_film_a_cross_section(cohorts):
    """The prose follows the picture, including where a genuine CT sits in the same sentence.

    Read only where a plain film used to be mislabelled, because the same words can be right
    somewhere else: an encounter holding an axial chest CT is entitled to say "CT chest".
    """
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                if not any("Radiograph" in (image.get("modality") or "")
                           for image in encounter.get("imaging_results") or ()):
                    continue
                for field, written in the_note_of(encounter).items():
                    if isinstance(written, str):
                        assert the_prose_renamed(written) == written, \
                            f"{mrn} E{encounter['metadata']['event_index']} {field}"


def test_a_cross_sections_own_view_keeps_its_modality():
    """An axial non-contrast study is a CT and is left alone."""
    assert not it_was_a_plain_film({"modality": A_CROSS_SECTION, "view": "Axial non-contrast"})
    assert not it_was_a_plain_film({"modality": A_CROSS_SECTION, "view": "Contrast-enhanced axial"})


def test_no_picture_is_filed_under_a_machine_its_own_report_denies(cohorts):
    """The view decides where it can, and the report's opening words where it cannot."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for image in encounter.get("imaging_results") or ():
                    assert not it_is_filed_as_the_wrong_machine(image), \
                        (f"{mrn} E{encounter['metadata']['event_index']}: "
                         f"{image.get('modality')} / {image.get('view')!r} / "
                         f"{(image.get('description') or '')[:60]!r}")


def test_a_plane_names_neither_cross_section_nor_resonance():
    """Axial, coronal and sagittal are how both machines report, so a plane decides nothing.

    A first draft moved on a plane and would have relabelled twenty-two magnetic resonance scans
    as computed tomography, one of them described as "low-signal serpiginous lines on T1-weighted
    images".
    """
    for view in ("Axial non-contrast", "Axial FLAIR", "Axial and sagittal T2", "Coronal and axial"):
        assert the_machine_the_view_names(view) is None, view


def test_a_resonance_scan_reporting_itself_keeps_its_machine():
    """Its report names magnetic resonance, which is the one thing that could move it."""
    scan = {"modality": "Magnetic Resonance Imaging (MRI)", "view": "Axial FLAIR",
            "description": "Non-contrast MRI of the brain demonstrating normal basal ganglia"}
    assert not it_is_filed_as_the_wrong_machine(scan)


def test_a_report_names_its_machine_only_at_the_front():
    """A comparison with another day's picture, mentioned late, settles nothing."""
    assert the_machine_a_report_names("Gray-scale ultrasound of both kidneys shows an enlarged "
                                      "right kidney") == AN_ULTRASOUND
    far_in = ("Enlarged right kidney with increased cortical echogenicity and loss of "
              "corticomedullary differentiation, unchanged from the ultrasound last month")
    assert the_machine_a_report_names(far_in) is None


def test_an_echocardiogram_is_an_ultrasound_here():
    """The corpus files its correctly labelled echocardiograms as ultrasonography."""
    echo = {"modality": A_CROSS_SECTION, "view": "Transthoracic",
            "description": "Dilated left ventricle, ejection fraction 34%"}
    assert the_machine_the_view_names(echo["view"]) == AN_ULTRASOUND
    assert it_is_filed_as_the_wrong_machine(echo)


def test_a_periapical_film_is_not_an_apical_cardiac_window():
    """"Periapical" is a dental radiograph; matching the apex loosely sent fifteen to ultrasound."""
    assert the_machine_the_view_names("Periapical") == A_PLAIN_FILM
    assert not A_SONOGRAPHERS_WINDOW.search("Periapical")
    assert A_BEAMS_DIRECTION.search("Periapical")


def test_a_plain_films_view_on_a_cross_section_is_caught():
    """AP, PA, lateral and oblique are projections, not planes."""
    for view in ("AP and lateral", "PA", "AP and oblique", "PA & Lateral", "AP/Lat"):
        assert it_was_a_plain_film({"modality": A_CROSS_SECTION, "view": view}), view


def test_a_radiograph_is_not_second_guessed():
    """The rule reads a mislabelled CT, not every picture in the corpus."""
    assert not it_was_a_plain_film({"modality": "Digital Radiography (X-Ray)", "view": "PA"})
    assert not it_was_a_plain_film({"modality": "Ultrasonography (US)",
                                    "view": "Transverse and longitudinal"})


def test_a_genuine_scan_beside_a_mislabelled_film_is_left_standing():
    """"CT head ... and CT left wrist" loses the wrist and keeps the head."""
    written = ("Imaging to date: CT head (no intracranial haemorrhage or skull fracture) and "
               "CT left wrist (distal radius fracture).")
    renamed = the_prose_renamed(written)
    assert "CT head" in renamed
    assert "CT left wrist" not in renamed


def test_a_view_naming_two_machines_names_neither():
    """"Sagittal and transverse" is a cross-section's plane and a probe's sweep at once.

    A view in two vocabularies is left alone, which misses a mislabelled picture rather than
    renaming a correct one. "Standard" and "N/A" name none and fall through to the report.
    """
    assert the_machine_the_view_names("Standard") is None
    assert the_machine_the_view_names("N/A") is None
    assert the_machine_the_view_names("AP and transverse") is None


# ---------------------------------------------------------------------------------------------
# A diagnosis that does not precede itself.

def test_no_visit_carries_a_condition_the_chart_diagnoses_later(cohorts):
    """A note written before the diagnosis cannot describe the disease as established.

    The claim has to govern the condition rather than sit near it: a loose reading counted
    "chronic peptic ulcer disease, newly diagnosed HIV infection" as a claim about the ulcer, and
    "a new onset of mucopurulent discharge" as one about the atrial fibrillation named earlier in
    the same sentence.
    """
    left_whole = {mrn: condition for mrn, condition in THE_LEAK_LEFT_WHOLE}
    for patients, emr, _ in cohorts:
        for patient in patients:
            mrn = patient["mrn_no"]
            too_early = [(condition, index) for condition, index
                         in the_visits_that_name_it_too_early(patient, emr.get(mrn) or [])
                         if left_whole.get(mrn) != condition]
            assert not too_early, f"{mrn}: {too_early}"


def test_a_claim_of_novelty_must_govern_the_condition():
    """"newly diagnosed HIV" beside an ulcer says nothing about the ulcer."""
    among = ["Chronic Peptic Ulcer Disease", "HIV/AIDS (on Antiretroviral Therapy)"]
    beside = "Co-existing conditions: chronic peptic ulcer disease, newly diagnosed HIV infection."
    assert not the_claim_that_it_is_new(beside, among[0], among)
    assert the_claim_that_it_is_new(beside, among[1], among)


def test_an_acronym_can_win_a_claim_from_a_spelled_out_neighbour():
    """HIV, TB and COPD are under four letters, so the condition words have to include them."""
    assert "hiv" in the_words_of("HIV/AIDS (on Antiretroviral Therapy)")
    assert "copd" in the_words_of("Chronic Obstructive Pulmonary Disease (COPD)")


def test_a_claim_of_novelty_reads_either_way_round():
    """The corpus writes it before the condition and after it."""
    one = ["Type 2 Diabetes Mellitus"]
    assert the_claim_that_it_is_new("confirms a new diagnosis of type 2 diabetes mellitus",
                                    one[0], one)
    assert the_claim_that_it_is_new("Type 2 Diabetes Mellitus - newly diagnosed on screening",
                                    one[0], one)


def test_the_one_leak_left_whole_is_still_the_only_one(cohorts):
    """PT000428's anticoagulation wants unwinding with its INR panels, so it is pinned here."""
    found = set()
    for patients, emr, _ in cohorts:
        for patient in patients:
            for condition, _ in the_visits_that_name_it_too_early(
                    patient, emr.get(patient["mrn_no"]) or []):
                found.add((patient["mrn_no"], condition))
    assert found == set(THE_LEAK_LEFT_WHOLE), found


def test_a_word_that_joins_a_name_together_names_no_disease():
    """"Lower-limb amputation after diabetic foot sepsis" was matched on the word "after"."""
    assert "after" not in the_words_of("Lower-limb amputation after diabetic foot sepsis")
    assert "diabetic" in the_words_of("Lower-limb amputation after diabetic foot sepsis")


def test_an_organ_alone_names_no_disease():
    """"liver" turns up in a normal ultrasound report and is not a claim of cirrhosis."""
    assert "liver" not in the_words_of("Chronic Liver Disease / Cirrhosis")
    assert "cirrhosis" in the_words_of("Chronic Liver Disease / Cirrhosis")


def test_a_mention_a_marker_empties_is_not_an_assertion():
    """A test for a disease, a risk of it, and a denial of it all name it and give nobody it."""
    among = ["Chronic Liver Disease / Cirrhosis"]
    for emptied in ("Risk of progression to cirrhosis from hepatitis B",
                    "No laboratory evidence of progression to cirrhosis",
                    "Screening for cirrhosis arranged"):
        assert not the_visits_that_name_it_too_early(
            {"mrn_no": "X", "medical_conditions": among},
            [{"metadata": {"event_index": 1, "date_offset": "-2 years"},
              "note": {"note": {"assessment": emptied}}},
             {"metadata": {"event_index": 2, "date_offset": "-1 years"},
              "note": {"note": {"assessment": "New diagnosis of cirrhosis today."}}}]), emptied


def test_every_anchored_replacement_still_names_a_field():
    """A row pointing at a field that does not exist is a mistake in the table."""
    emr = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for mrn, event_index, field, _, _ in (A_DIAGNOSIS_THAT_LEAKED_BACKWARDS
                                          + AS_THE_PROGRESSION_READS):
        note = the_note_of(the_visit_of(emr.get(mrn) or [], event_index))
        assert isinstance(note.get(field), str), f"{mrn} E{event_index} {field}"


def test_no_leaked_order_survives():
    """The four insulin orders written before the diabetes diagnosis are gone."""
    emr = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for mrn, event_index, drug in AN_ORDER_THAT_LEAKED_BACKWARDS:
        orders = the_visit_of(emr.get(mrn) or [], event_index).get("medications") or []
        assert not any(drug in str(order.get("drug_name") or "").lower() for order in orders), \
            f"{mrn} E{event_index}"


# ---------------------------------------------------------------------------------------------
# A second visit that says it is the second.

def test_no_visit_tells_a_first_presentation_the_chart_already_told(cohorts):
    """A condition the corpus says cannot recur gets one first presentation, not two.

    `integrity_rules.repeated_one_off_events` already catches two episodes further apart than the
    condition's own `episode_days`. This catches the other case: two first presentations inside
    one episode, which that rule passes over because a visit inside an episode is normally a
    follow-up and it reads the note for a word that says so.
    """
    for patients, emr, _ in cohorts:
        for patient in patients:
            repeats = the_repeats_that_read_as_a_first_visit(patient, emr.get(patient["mrn_no"]) or [])
            assert not repeats, f"{patient['mrn_no']}: {repeats}"


def test_the_corpus_own_repeat_rule_still_finds_nothing(cohorts):
    """The rule for episodes further apart than one episode stays satisfied."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            assert not repeated_one_off_events(encounters), mrn


def test_a_second_episode_is_recognised_by_the_words_the_corpus_uses():
    """The words these visits were given have to be ones the corpus's own predicate knows."""
    for said in ("a second attack of shingles", "a second accidental contact with a power line",
                 "after a second immersion in a river", "a second abrupt choking episode",
                 "after a further fall", "a further generalised seizure",
                 "two months after a previous pedestrian injury", "on re-exposure to the drug",
                 "a perforated appendiceal stump", "a relapse of brucellosis",
                 "a month after his head injury", "a second time"):
        assert NAMED_AS_A_SECOND_EPISODE.search(said), said


def test_a_plain_first_presentation_is_not_read_as_a_second_episode():
    """The widened words must not call every visit a repeat."""
    for said in ("a three-week history of productive cough", "struck by a car this morning",
                 "sudden weakness of the right side of the face for one day"):
        assert not NAMED_AS_A_SECOND_EPISODE.search(said), said


def test_a_visit_naming_itself_a_review_is_left_alone():
    """A follow-up inside an episode is what an episode is made of."""
    review = {"metadata": {"event_index": 2, "acuity": "Acute / New Presentation",
                           "linked_condition": "Cholera", "date_offset": "-1 month"},
              "note": {"note": {"subjective": "Seen for review; the stools have settled."}}}
    assert not it_tells_itself_as_a_first_visit(review, "")


# ---------------------------------------------------------------------------------------------
# One course of treatment, started once.

def test_no_visit_starts_a_course_the_patient_is_already_on(cohorts):
    """Tuberculosis is treated for six months, and the chart may begin that once per course."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            inside = set(the_visits_inside_a_running_course(encounters))
            summaries = {entry.get("event_index"): str(entry.get("encounter_summary") or "")
                         for entry in patient.get("expected_event_timeline") or ()}
            for index in inside:
                assert AS_THE_SUMMARY_STARTS_A_COURSE not in summaries.get(index, ""), \
                    f"{patient['mrn_no']} E{index}"


def test_no_review_on_treatment_is_filed_as_a_new_presentation(cohorts):
    """A visit inside a running course is a review, and its acuity has to say so."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            inside = set(the_visits_inside_a_running_course(encounters))
            for encounter in encounters:
                if encounter["metadata"].get("event_index") not in inside:
                    continue
                assert encounter["metadata"].get("acuity") != "Acute / New Presentation", \
                    f"{patient['mrn_no']} E{encounter['metadata']['event_index']}"


def test_a_course_is_grouped_by_its_own_spacing():
    """Six months with two months' grace: further apart than that begins a new course."""
    visits = [{"metadata": {"event_index": 1, "date_offset": "-3 years",
                            "linked_condition": "Pulmonary Tuberculosis"}},
              {"metadata": {"event_index": 2, "date_offset": "-35 months",
                            "linked_condition": "Pulmonary Tuberculosis"}},
              {"metadata": {"event_index": 3, "date_offset": "-1 year",
                            "linked_condition": "Pulmonary Tuberculosis"}}]
    assert the_courses_of(visits) == [[1, 2], [3]]


def test_a_note_saying_the_treatment_is_running_marks_the_visit_inside_a_course():
    """One episode begins at a visit the chart does not hold, and its own note dates the therapy."""
    visits = [{"metadata": {"event_index": 4, "date_offset": "-1 month",
                            "linked_condition": "Pulmonary Tuberculosis"},
               "note": {"note": {"assessment": "in the intensive phase of treatment"}}}]
    assert the_visits_inside_a_running_course(visits) == [4]


def test_no_tuberculosis_note_denies_a_treatment_it_is_taking(cohorts):
    """"never received anti-tuberculous medication" cannot sit inside a running course."""
    denies = re.compile(r"never received anti.tuberculous|no prior anti.TB medication|"
                        r"denies (?:any )?(?:prior|previous) (?:anti.TB|TB|tuberculosis)",
                        re.IGNORECASE)
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            inside = set(the_visits_inside_a_running_course(encounters))
            for encounter in encounters:
                if encounter["metadata"].get("event_index") not in inside:
                    continue
                written = " ".join(value for value in the_note_of(encounter).values()
                                   if isinstance(value, str))
                assert not denies.search(written), \
                    f"{patient['mrn_no']} E{encounter['metadata']['event_index']}"


# ---------------------------------------------------------------------------------------------
# An order that obeys the record it sits in.

A_FLUOROQUINOLONE = re.compile(r"ciprofloxacin|levofloxacin|ofloxacin|moxifloxacin|norfloxacin",
                               re.IGNORECASE)
A_SEIZURE_ILLNESS = re.compile(r"epilep|seizure", re.IGNORECASE)
A_SULFONYLUREA = re.compile(r"glibenclamide|glyburide|glimepiride|glipizide|tolbutamide",
                            re.IGNORECASE)
AN_ORAL_ANTI_INFLAMMATORY = re.compile(
    r"ibuprofen|diclofenac|naproxen|indomethacin|ketorolac|meloxicam|piroxicam", re.IGNORECASE)
AN_ANTICOAGULANT = re.compile(r"warfarin|rivaroxaban|apixaban|dabigatran|edoxaban", re.IGNORECASE)
A_BETA_BLOCKER = re.compile(r"bisoprolol|metoprolol|atenolol|carvedilol|propranolol|nebivolol",
                            re.IGNORECASE)
# Reached only by what is swallowed or injected: a drop in the ear or the eye does not raise a
# blood level, which is why five records with epilepsy keep their ciprofloxacin ear drops.
A_SYSTEMIC_ROUTE = frozenset({"oral", "intravenous", "intramuscular", "iv", "im",
                              "subcutaneous", "rectal", ""})
# Gliclazide is the one sulfonylurea a failing kidney tolerates, and the guidance for it is
# caution rather than prohibition.
THE_SULFONYLUREA_A_KIDNEY_TOLERATES = re.compile(r"gliclazide", re.IGNORECASE)
A_FAILING_FILTRATION = 30.0


def _the_route_of(order):
    """One order's route, lower-cased, as the chart spells it."""
    return str(order.get("route") or "").strip().lower()


def _the_latest_filtration_by(encounters, day):
    """The most recent eGFR at or before a visit, in mL/min/1.73m2, or `None`."""
    found = None
    for encounter in encounters:
        when = days_ago(encounter["metadata"].get("date_offset") or "")
        if when is None or when < day:
            continue
        for panel in encounter.get("lab_results") or ():
            for metric in panel.get("metrics") or ():
                if not re.search(r"eGFR|Glomerular", str(metric.get("name") or ""), re.I):
                    continue
                reading = re.search(r"([\d.]+)", str(metric.get("observed_value") or ""))
                if reading and (found is None or when < found[0]):
                    found = (when, float(reading.group(1)))
    return found[1] if found else None


def test_no_systemic_fluoroquinolone_reaches_a_patient_with_epilepsy(cohorts):
    """A fluoroquinolone lowers the seizure threshold, which these patients cannot afford."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            if not A_SEIZURE_ILLNESS.search(" ".join(patient.get("medical_conditions") or [])):
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                for order in encounter.get("medications") or ():
                    if not A_FLUOROQUINOLONE.search(str(order.get("drug_name") or "")):
                        continue
                    assert _the_route_of(order) not in A_SYSTEMIC_ROUTE, \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')} {order.get('route')}")


def test_no_sulfonylurea_a_kidney_cannot_clear_survives(cohorts):
    """Glibenclamide at a filtration of twelve causes hypoglycaemia that lasts for days."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            for encounter in encounters:
                names = " ".join(str(order.get("drug_name") or "")
                                 for order in encounter.get("medications") or ())
                if not A_SULFONYLUREA.search(names):
                    continue
                when = days_ago(encounter["metadata"].get("date_offset") or "") or 0.0
                filtration = _the_latest_filtration_by(encounters, when)
                assert filtration is None or filtration >= A_FAILING_FILTRATION, \
                    f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: {filtration}"


def test_gliclazide_is_left_to_the_kidney_that_tolerates_it(cohorts):
    """The one sulfonylurea a failing kidney takes is not swept up with the others."""
    assert not A_SULFONYLUREA.search("gliclazide")
    assert THE_SULFONYLUREA_A_KIDNEY_TOLERATES.search("gliclazide")


def test_no_oral_anti_inflammatory_sits_beside_an_anticoagulant(cohorts):
    """An NSAID on a direct oral anticoagulant or warfarin is a bleed waiting to happen."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            encounters = emr.get(patient["mrn_no"]) or []
            started = [days_ago(encounter["metadata"].get("date_offset") or "") or 0.0
                       for encounter in encounters
                       for order in encounter.get("medications") or ()
                       if AN_ANTICOAGULANT.search(str(order.get("drug_name") or ""))]
            if not started:
                continue
            from_then = max(started)
            for encounter in encounters:
                when = days_ago(encounter["metadata"].get("date_offset") or "") or 0.0
                if when > from_then:
                    continue
                for order in encounter.get("medications") or ():
                    if not AN_ORAL_ANTI_INFLAMMATORY.search(str(order.get("drug_name") or "")):
                        continue
                    assert _the_route_of(order) not in A_SYSTEMIC_ROUTE, \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')}")


def test_no_visit_orders_two_standing_beta_blockers(cohorts):
    """Two oral beta-blockers taken indefinitely is one too many.

    An intravenous dose beside a standing oral one is rate control for today beside the long-term
    drug, and a bolus beside its own infusion is one regimen written as two lines; both stay.
    """
    for patients, emr, _ in cohorts:
        for patient in patients:
            for encounter in emr.get(patient["mrn_no"]) or []:
                standing = [order for order in encounter.get("medications") or ()
                            if A_BETA_BLOCKER.search(str(order.get("drug_name") or ""))
                            and _the_route_of(order) == "oral"
                            and "indefinite" in str(order.get("duration") or "").lower()]
                assert len(standing) <= 1, \
                    (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                     f"{[order.get('drug_name') for order in standing]}")


def test_no_hormone_survives_in_the_record_whose_plan_refuses_it():
    """"hormone replacement is not offered" and an order for it cannot both stand."""
    emr = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for encounter in emr.get("PT000197") or []:
        names = " ".join(str(order.get("drug_name") or "")
                         for order in encounter.get("medications") or ())
        assert not re.search(r"progesterone|oestrogen|estrogen|estradiol", names, re.I), \
            f"E{encounter['metadata']['event_index']}: {names}"


def test_a_replacement_order_keeps_what_the_original_recorded():
    """An adherence flag or an indication must not be lost with the drug it sat beside."""
    encounter = {"medications": [{"drug_name": "ciprofloxacin", "dosage": 500.0,
                                  "dosage_unit": "mg", "route": "oral",
                                  "frequency": "twice daily", "duration": "7 days",
                                  "adherence_status_verified": True}]}
    assert the_order_replaced(encounter, "ciprofloxacin",
                              {"drug_name": "cefixime", "dosage": 400.0, "dosage_unit": "mg",
                               "route": "oral", "frequency": "once daily", "duration": "10 days"})
    kept = encounter["medications"][0]
    assert kept["drug_name"] == "cefixime"
    assert kept["adherence_status_verified"] is True


def test_withdrawing_an_order_leaves_the_rest_of_the_list():
    """A withdrawal takes one line out and nothing else."""
    encounter = {"medications": [{"drug_name": "insulin glargine"},
                                 {"drug_name": "Glibenclamide"}]}
    assert the_order_replaced(encounter, "glibenclamide", None)
    assert [order["drug_name"] for order in encounter["medications"]] == ["insulin glargine"]


# ---------------------------------------------------------------------------------------------
# An infusion charted at its rate.

def test_every_infusion_is_charted_at_a_rate(cohorts):
    """`schema.EMR.DosageUnit` says it: a plain dose leaves "over what period?" unanswered."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    assert not it_is_charted_without_a_rate(order), \
                        (f"{mrn} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')} {order.get('dosage')}"
                         f"{order.get('dosage_unit')}")


def test_a_millilitre_volume_is_not_read_as_a_missing_rate():
    """A bag is charted as the bag, so its volume is left alone."""
    assert not it_is_charted_without_a_rate(
        {"drug_name": "0.9% Sodium Chloride", "dosage": 1000.0, "dosage_unit": "mL",
         "frequency": "continuous infusion"})


def test_a_unit_that_is_already_a_rate_is_left_alone():
    """units/hour and mcg/kg/min answer the question and are not touched."""
    for unit in ("units/hour", "mcg/kg/min", "mg/hour", "mcg/min", "mmol/hour"):
        assert not it_is_charted_without_a_rate(
            {"drug_name": "x", "dosage": 1.0, "dosage_unit": unit,
             "frequency": "continuous infusion"})


def test_every_rate_unit_is_one_the_schema_allows(cohorts):
    """A rate invented for this pass would not survive validation."""
    from schema.EMR import DosageUnit
    allowed = {unit.value for unit in DosageUnit}
    for _, unit, _ in AS_THE_INFUSION_RUNS.values():
        assert unit in allowed, unit
    for _, emr, _ in cohorts:
        for encounters in emr.values():
            for encounter in encounters:
                for order in encounter.get("medications") or ():
                    assert str(order.get("dosage_unit") or "") in allowed | {""}, order


def test_the_prose_follows_the_rate_whatever_the_micro_sign(cohorts):
    """A note writing "octreotide 50 µg" has to move with the order that now says an hour."""
    order = {"drug_name": "octreotide", "dosage": 50.0, "dosage_unit": "mcg",
             "frequency": "continuous infusion"}
    for written in ("octreotide 50 µg IV continuous infusion for 5 days",
                    "Octreotide 50 mcg intravenous infusion",
                    "octreotide 50 micrograms"):
        assert "mcg/hour" in the_rate_restated(written, "octreotide", order,
                                               (50.0, "mcg/hour", None)), written


def test_a_bolus_keeps_its_dose_and_loses_the_word_infusion():
    """Hydralazine has no infusion, so what changes is the schedule and not the figure."""
    assert AS_THE_INFUSION_RUNS[("hydralazine", 10.0, "mg")] == (10.0, "mg", "as needed")
    assert AS_THE_INFUSION_RUNS[("heparin", 5000.0, "units")] == (5000.0, "units", "once only")


# ---------------------------------------------------------------------------------------------
# Every figure one the chart holds.

def test_no_blood_pressure_carries_its_unit_inside_the_value(cohorts):
    """Anything reading `vitals.BP` as a number breaks on "150/85 mmHg"."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for vitals in [encounter.get("vitals") or {}] + [
                        row.get("vitals") or {}
                        for row in encounter.get("observation_chart") or ()]:
                    held = vitals.get("BP")
                    if not isinstance(held, str) or not held:
                        continue
                    assert "mmHg" not in held, \
                        f"{mrn} E{encounter['metadata']['event_index']}: {held}"


def test_every_recorded_blood_pressure_is_one_a_cuff_reports(cohorts):
    """A systolic below the diastolic is not a reading, wherever it is written."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for vitals in [encounter.get("vitals") or {}] + [
                        row.get("vitals") or {}
                        for row in encounter.get("observation_chart") or ()]:
                    held = str(vitals.get("BP") or "")
                    if not held:
                        continue
                    halves = re.match(r"^(\d{2,3})/(\d{2,3})$", held)
                    assert halves, f"{mrn} E{encounter['metadata']['event_index']}: {held}"
                    assert it_is_a_reading_a_cuff_reports(int(halves.group(1)),
                                                          int(halves.group(2))), \
                        f"{mrn} E{encounter['metadata']['event_index']}: {held}"


def test_no_prose_figure_is_one_no_machine_reports(cohorts):
    """A blood pressure or a pulse with two numbers run together cannot survive."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    rebuilt, moved = _the_field_corrected(encounter, written, Counter())
                    assert not moved, \
                        f"{mrn} E{encounter['metadata']['event_index']} {field}"


def test_a_shock_reading_is_left_as_recorded():
    """49 over 29 in a newborn in shock is low, not impossible."""
    assert it_is_a_reading_a_cuff_reports(49, 29)
    assert it_is_a_reading_a_cuff_reports(49, 38)
    assert not it_is_a_reading_a_cuff_reports(61, 64)
    assert not it_is_a_reading_a_cuff_reports(13870, 68)


def test_an_eye_pressure_is_not_read_as_a_cuff_reading():
    """"Intra-ocular pressure (16/15 mmHg)" is the two eyes and is left alone."""
    encounter = {"metadata": {"event_index": 1}, "vitals": {"BP": "132/82"},
                 "note": {"note": {"assessment":
                                   "Intra-ocular pressure remains within target (16/15 mmHg)."}}}
    _, moved = _the_field_corrected(
        encounter, the_note_of(encounter)["assessment"], Counter())
    assert not moved


def test_a_body_mass_class_matches_its_own_figure(cohorts):
    """Thirty is where obesity begins, and 18.5 is where underweight ends.

    Only an adult's figure is read: a child's is read against a percentile, and the three notes
    that say "within normal range for age" are right to.
    """
    classes = ((0, 18.5, "underweight"), (18.5, 25, "normal"), (25, 30, "overweight"),
               (30, 99, "obese"))
    labelled = re.compile(r"BMI[^.;\n]{0,10}?(?:≈\s*)?(\d{2}\.\d)\s*kg/m[²2]"
                          r"[^.;\n]{0,4}?[(,–-]\s*(underweight|normal|overweight|obese)",
                          re.IGNORECASE)
    for patients, emr, _ in cohorts:
        for patient in patients:
            if (patient.get("age") or 0) < 18:
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    for found in labelled.finditer(written):
                        figure = float(found.group(1))
                        wanted = next(name for low, high, name in classes
                                      if low <= figure < high)
                        assert found.group(2).lower().startswith(wanted[:5]), \
                            (f"{patient['mrn_no']} E{encounter['metadata']['event_index']} "
                             f"{field}: {found.group(0)}")


def test_every_chronic_illness_the_record_carries_is_on_the_list(cohorts):
    """A congenital defect and a developmental delay are background, so the list names them."""
    carried = re.compile(r"congenital heart|developmental delay", re.IGNORECASE)
    # A listed Down syndrome accounts for a delay the chart follows: the delay is part of it.
    accounted_for = re.compile(r"congenital heart|developmental delay|down syndrome", re.IGNORECASE)
    for patients, emr, _ in cohorts:
        for patient in patients:
            listed = " | ".join(patient.get("medical_conditions") or ())
            for encounter in emr.get(patient["mrn_no"]) or []:
                subject = str(encounter["metadata"].get("linked_condition") or "")
                if carried.search(subject):
                    assert accounted_for.search(listed), \
                        f"{patient['mrn_no']}: {subject} not in {listed!r}"


def test_no_problem_list_names_a_diabetes_without_its_type(cohorts):
    """A diabetes on a problem list says which one, because the record does."""
    for patients, _, _ in cohorts:
        for patient in patients:
            for condition in patient.get("medical_conditions") or ():
                assert not re.fullmatch(r"diabetes mellitus", str(condition), re.IGNORECASE), \
                    patient["mrn_no"]


def test_a_problem_list_already_carrying_the_illness_is_left_alone():
    """The table appends, so running it twice cannot list a condition twice."""
    once = the_chart_held("PT000064", ["Dyslipidemia"])
    assert once == ["Dyslipidemia", "Congenital heart disease"]
    assert the_chart_held("PT000064", once) == once


def test_a_vague_entry_is_renamed_without_disturbing_the_rest():
    """Naming an entry precisely leaves the list's other entries and its length alone."""
    assert the_chart_held("PT000546", ["Obesity", "Diabetes mellitus"]) == \
        ["Obesity", "Type 1 Diabetes Mellitus"]


def test_no_note_continues_a_standing_treatment_the_record_has_no_sign_of(cohorts):
    """A note saying the patient is already on a treatment is a claim the record must support.

    A line that says what would be done -- "consider antihypertensive therapy if readings remain
    high", "review antihypertensive regimen (none currently)" -- claims nothing, so it is not read.
    Nor is a ward log's day-by-day "continued", which continues what an earlier day started.
    """
    for patients, emr, _ in cohorts:
        for patient in patients:
            held = " | ".join(patient.get("medical_conditions") or ())
            encounters = emr.get(patient["mrn_no"]) or []
            held += " | ".join(str(e["metadata"].get("linked_condition") or "") for e in encounters)
            ordered = " ".join(str(order.get("drug_name") or "")
                               for e in encounters for order in (e.get("medications") or ()))
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if field in A_LOG_OF_EACH_DAY or not isinstance(written, str):
                        continue
                    for treatment, condition, drugs in A_STANDING_TREATMENT:
                        for found in it_is_already_taken(treatment).finditer(written):
                            opens = max(0, found.start() - HOW_FAR_BACK_A_CONDITION_REACHES)
                            if IT_IS_NOT_YET_TAKEN.search(written[opens:found.end() + 40]):
                                continue
                            assert re.search(condition, held, re.I) or re.search(drugs, ordered, re.I), \
                                (f"{patient['mrn_no']} E{encounter['metadata']['event_index']} "
                                 f"{field}: {found.group(0)!r}")


# A cause a note raises and then dismisses is not one it claims, and the dismissal can stand either
# side of the name: "argue against diabetic nephropathy", "diabetic nephropathy -- less likely as
# fasting glucose is normal".
IT_IS_RULED_OUT = re.compile(r"unlikely|argue against|absence of|less likely|against", re.IGNORECASE)


def test_no_kidney_failure_is_blamed_on_a_disease_the_patient_lacks(cohorts):
    """A cause named for a kidney failure is one the patient's own list carries."""
    blamed = re.compile(r"hypertensive[‐-―-]diabetic (?:renal|nephropathy|kidney)"
                        r"|hypertensive and diabetic kidney"
                        r"|\bdiabetic (?:nephropathy|kidney disease)\b", re.IGNORECASE)
    for patients, emr, _ in cohorts:
        for patient in patients:
            held = " | ".join(patient.get("medical_conditions") or ())
            for encounter in emr.get(patient["mrn_no"]) or []:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    for found in blamed.finditer(written):
                        opens = max(0, found.start() - HOW_FAR_BACK_A_DENIAL_REACHES)
                        clause = written[opens:found.end() + HOW_FAR_BACK_A_DENIAL_REACHES]
                        if IT_IS_A_DENIAL.search(clause) or IT_IS_RULED_OUT.search(clause):
                            continue
                        assert re.search(r"diabet", held, re.I), \
                            (f"{patient['mrn_no']} E{encounter['metadata']['event_index']} "
                             f"{field}: {found.group(0)!r}")


def test_no_amoxicillin_is_dosed_at_a_gram_when_the_kidney_has_failed(cohorts):
    """A gram of amoxicillin three times a day needs a kidney that can clear it."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            for encounter in emr.get(patient["mrn_no"]) or []:
                rate = the_filtration_rate_now([encounter])
                if rate is None or rate >= A_KIDNEY_CANNOT_CLEAR_A_GRAM_UNDER:
                    continue
                for order in encounter.get("medications") or ():
                    if "amoxicillin" not in str(order.get("drug_name") or "").lower():
                        continue
                    assert (order.get("dosage") or 0) < A_GRAM_IN_MILLIGRAMS, \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('dosage')} mg at eGFR {rate}")


def test_a_dose_restatement_leaves_another_drug_at_the_same_dose_alone():
    """Only the figure standing behind the drug's own name comes down."""
    written = ("He will receive amoxicillin 1000 mg orally three times daily and paracetamol "
               "1000 mg orally four times daily.")
    assert the_dose_restated(written, "amoxicillin", 1000.0, 500.0) == (
        "He will receive amoxicillin 500 mg orally three times daily and paracetamol "
        "1000 mg orally four times daily.")


def test_a_dose_restatement_finds_the_figure_however_the_space_is_written():
    """A note writes the space before a unit narrow as often as plain."""
    assert the_dose_restated("amoxicillin 1000 mg", "amoxicillin", 1000.0, 500.0) == \
        "amoxicillin 500 mg"


def test_a_settled_passage_is_not_reported_as_wanting_a_reading():
    """A row already applied is silent; only a passage holding neither wording is reported."""
    wanting = "a passage whose wording has since changed, left for a reading by hand"
    _, mrn, index, field, _, instead = next(
        row for row in A_NOTE_THAT_NAMES_AN_ILLNESS_THE_RECORD_LACKS if row[0] == "main")
    nothing_found = the_illnesses_named({}, "main")[wanting]
    as_applied = {mrn: [{"metadata": {"event_index": index}, "note": {"note": {field: instead}}}]}
    assert the_illnesses_named(as_applied, "main")[wanting] == nothing_found - 1
    rewritten = {mrn: [{"metadata": {"event_index": index},
                        "note": {"note": {field: "a wording the table does not know"}}}]}
    assert the_illnesses_named(rewritten, "main")[wanting] == nothing_found


def test_a_listed_condition_the_notes_discuss_is_not_called_unseen():
    """A condition the notes treat is one the record holds, even with no visit filed under it."""
    written = SimpleNamespace(note="Continue current antiretroviral therapy; adherence confirmed.",
                              labs=())
    assert checks._named_in_the_record("HIV/AIDS (on Antiretroviral Therapy)",
                                       SimpleNamespace(encounters=(written,)))


def test_a_listed_condition_nothing_in_the_record_names_is_still_unseen():
    """The guard reads the record, so a condition no note and no panel names does not pass it."""
    written = SimpleNamespace(note="He reports two days of a dry cough.", labs=())
    assert not checks._named_in_the_record("Chronic Kidney Disease",
                                           SimpleNamespace(encounters=(written,)))


def test_every_urea_is_one_the_creatinine_beside_it_allows(cohorts):
    """A urea in its own normal range beside a failed kidney's creatinine is not a measurement."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for creatinine, urea in the_pairs_in(encounter):
                    micromoles = the_creatinine_in_micromoles(creatinine)
                    assert micromoles is None or not it_is_too_low_for(urea, micromoles), \
                        (f"{mrn} E{encounter['metadata']['event_index']}: "
                         f"urea {urea.get('observed_value')} at creatinine {micromoles}")


def test_no_note_calls_a_failed_kidney_normal(cohorts):
    """A renal function called normal needs a creatinine the kidney is still clearing."""
    # The claim has to be about the kidney: a comma means another analyte has taken over the
    # sentence ("blood urea nitrogen 45 mg/dL, electrolytes within normal limits"), "with" means
    # the same ("stage 5 renal function with normal electrolytes"), and "normalises" is a process
    # somebody is waiting for rather than a state they are reporting.
    called_normal = re.compile(r"(?:renal function|urea)[^.;,\n]{0,40}?(?<!with )\bnormal\b"
                               r"|normal (?:renal function|urea)", re.IGNORECASE)
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                reported = [the_creatinine_in_micromoles(creatinine)
                            for creatinine, _ in the_pairs_in(encounter)]
                measured = [figure for figure in reported if figure is not None]
                if not measured or min(measured) < A_KIDNEY_HAS_FAILED_ABOVE:
                    continue
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    found = called_normal.search(written)
                    assert not found, (f"{mrn} E{encounter['metadata']['event_index']} {field}: "
                                       f"{found.group(0)!r} at creatinine {min(measured)}")


def test_a_urea_is_read_in_whatever_unit_the_report_wrote_it():
    """Millimoles of urea, milligrams of urea and milligrams of its nitrogen are three scales."""
    assert the_urea_in_millimoles("Urea", "3.2 mmol/L") == pytest.approx(3.2)
    assert the_urea_in_millimoles("Urea", "20 mg/dL") == pytest.approx(3.33, abs=0.01)
    assert the_urea_in_millimoles("Blood Urea Nitrogen (BUN)", "20 mg/dL") == pytest.approx(7.14, abs=0.01)


def test_a_urea_is_written_back_in_the_unit_the_report_used():
    """The figure changes and the unit does not."""
    assert as_the_report_writes_it("Urea", "3.2 mmol/L", 18.1) == "18.1 mmol/L"
    assert as_the_report_writes_it("Blood Urea Nitrogen", "21 mg/dL", 21.4) == "60 mg/dL"


def test_a_reading_keeps_its_place_in_the_band_it_moves_to():
    """A figure at the bottom of its own range comes back at the bottom of the implied one."""
    assert where_it_sits_in_its_own_range("2.5 mmol/L", "2.5-7.8 mmol/L") == 0.0
    assert where_it_sits_in_its_own_range("7.8 mmol/L", "2.5-7.8 mmol/L") == 1.0
    assert where_it_sits_in_its_own_range("9 mg/dL", "7-20 mg/dL") == pytest.approx(0.154, abs=0.01)


def test_a_range_that_does_not_parse_takes_the_bottom_of_the_band():
    """"Not stated" places nothing, so the smallest correction possible is made."""
    assert where_it_sits_in_its_own_range("3.2 mmol/L", "Not stated") == 0.0


def test_no_urea_is_written_past_what_a_ward_sees():
    """The ratio alone puts a dialysis creatinine past any figure anybody is dialysed with."""
    assert the_urea_the_creatinine_allows(1305.0, 1.0) == A_UREA_RARELY_EXCEEDS
    assert the_urea_the_creatinine_allows(656.0, 0.0) == pytest.approx(16.4, abs=0.1)


def test_a_urea_already_in_its_band_is_left_alone():
    """A figure written back at the floor must not read as too low on the next run."""
    at_the_floor = {"name": "Urea", "observed_value": "16.4 mmol/L",
                    "reference_range": "2.5-7.8 mmol/L"}
    assert not it_is_too_low_for(at_the_floor, 656.0)


def test_restating_a_urea_leaves_another_result_reading_the_same_figure_alone():
    """Only the figure the passage calls a urea moves."""
    written = ("renal function (creatinine 684 µmol/L, urea 4.1 mmol/L, K⁺ 4.2 mmol/L, "
               "Na⁺ 136 mmol/L)")
    assert the_urea_restated(written, "4.1", "26.4") == (
        "renal function (creatinine 684 µmol/L, urea 26.4 mmol/L, K⁺ 4.2 mmol/L, Na⁺ 136 mmol/L)")


def test_a_clause_stating_a_working_kidney_keeps_its_own_urea():
    """A sentence naming a creatinine of 82 is quoting a panel this correction is not about."""
    written = "stable baseline renal function (creatinine 82 µmol/L, urea 2.9 mmol/L)"
    assert the_urea_restated(written, "2.9", "11.7") == written


def test_no_child_under_two_is_given_the_albendazole_dose_for_an_older_child(cohorts):
    """Four hundred milligrams is the dose from the second birthday; under two it is two hundred."""
    for patients, emr, _ in cohorts:
        for patient in patients:
            for encounter in emr.get(patient["mrn_no"]) or []:
                age = the_age_at(patient, encounter)
                if age is None or age >= A_FULL_ALBENDAZOLE_DOSE_FROM_YEARS:
                    continue
                for order in encounter.get("medications") or ():
                    if "albendazole" not in str(order.get("drug_name") or "").lower():
                        continue
                    assert (order.get("dosage") or 0) <= A_HALF_ALBENDAZOLE_DOSE_MG, \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('dosage')} mg at {age:.1f} years")


def test_no_antimuscarinic_bladder_drug_reaches_a_record_that_forbids_it(cohorts):
    """Glaucoma, a dementia and the cholinesterase inhibitor treating it each refuse an antimuscarinic.

    Nothing takes its place: mirabegron is what the pharmacology wants, and
    `let_the_drug_be_one_the_pharmacy_stocks` has already ruled that no pharmacy in these countries
    sells it. Each of these plans already carries the bladder retraining instead.
    """
    antimuscarinic = re.compile(r"oxybutynin|tolterodine|solifenacin|darifenacin|trospium", re.I)
    forbids_it = re.compile(r"glaucoma|dementia|alzheimer", re.I)
    for patients, emr, _ in cohorts:
        for patient in patients:
            held = " | ".join(patient.get("medical_conditions") or ())
            if not forbids_it.search(held):
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                for order in encounter.get("medications") or ():
                    assert not antimuscarinic.search(str(order.get("drug_name") or "")), \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')} with {held}")


def test_every_multibacillary_leprosy_is_given_all_three_drugs(cohorts):
    """Twelve months of multidrug therapy is rifampicin, clofazimine and dapsone."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                named = " ".join(str(written) for written in the_note_of(encounter).values()
                                 if isinstance(written, str))
                if not re.search(r"multibacillary", named, re.I):
                    continue
                ordered = " ".join(str(order.get("drug_name") or "")
                                   for order in encounter.get("medications") or ())
                if not re.search(r"dapsone|rifampicin", ordered, re.I):
                    continue
                assert re.search(r"clofazimine", ordered, re.I), \
                    f"{mrn} E{encounter['metadata']['event_index']}: {ordered}"


def test_an_order_whose_dose_alone_changes_settles_on_its_own_result():
    """A row that rewrites only the dose must not report the same change every run."""
    visit = {"medications": [{"drug_name": "albendazole", "dosage": 200.0, "dosage_unit": "mg"}]}
    assert not the_order_replaced(visit, "albendazole", {"dosage": 200.0})
    assert the_order_replaced(visit, "albendazole", {"dosage": 400.0})


def test_an_order_the_regimen_needs_is_added_once():
    """The adder is idempotent, so running the pass twice does not double a drug."""
    visit = {"medications": []}
    order = {"drug_name": "clofazimine", "dosage": 50.0, "dosage_unit": "mg"}
    assert the_order_added(visit, order)
    assert not the_order_added(visit, order)
    assert len(visit["medications"]) == 1


def test_no_record_denies_a_disability_its_problem_list_names(cohorts):
    """An amputation, a cerebral palsy, a spinal cord injury, a Down syndrome and a post-stroke
    disability each settle the flag by themselves; the judgement calls are left to the sampler."""
    for patients, _, _ in cohorts:
        for patient in patients:
            if is_disabling(patient.get("medical_conditions")):
                assert patient.get("has_disability") is True, \
                    f"{patient['mrn_no']}: {patient.get('medical_conditions')}"


def test_no_passage_names_a_gram_stain_its_own_organism_contradicts(cohorts):
    """E. coli is a Gram-negative bacillus, so a sepsis note cannot call it Gram-positive."""
    stains = ((A_GRAM_POSITIVE, AN_ORGANISM_THAT_STAINS_NEGATIVE),
              (A_GRAM_NEGATIVE, AN_ORGANISM_THAT_STAINS_POSITIVE))
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for field, written in the_note_of(encounter).items():
                    if not isinstance(written, str):
                        continue
                    for stain, of_the_other_stain in stains:
                        for found in stain.finditer(written):
                            opens = max(0, found.start() - A_STAIN_AND_ITS_ORGANISM_WITHIN)
                            clause = written[opens:found.end() + A_STAIN_AND_ITS_ORGANISM_WITHIN]
                            assert not of_the_other_stain.search(clause), \
                                (f"{mrn} E{encounter['metadata']['event_index']} {field}: "
                                 f"{found.group(0)!r} beside "
                                 f"{of_the_other_stain.search(clause).group(0)!r}")


def test_no_problem_list_names_an_obesity_the_measurements_deny(cohorts):
    """An obesity on an adult's list needs a weight and a height that reach the overweight band."""
    for patients, _, _ in cohorts:
        for patient in patients:
            weight, height = patient.get("weight_kg"), patient.get("height_cm")
            if (patient.get("age") or 0) < AN_ADULT_IS_OVER or not weight or not height:
                continue
            if not any(re.search(r"obesity|obese", str(condition), re.I)
                       for condition in patient.get("medical_conditions") or ()):
                continue
            index = weight / (height / 100.0) ** 2
            assert index >= OVERWEIGHT_BEGINS_AT, \
                f"{patient['mrn_no']}: BMI {index:.1f} at {weight} kg and {height} cm"


def test_every_chart_opens_on_the_arrival_its_visit_recorded(cohorts):
    """A visit states its arrival observations once in `vitals` and again as the chart's first row."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                row = the_arrival_row(encounter.get("observation_chart") or [])
                charted = (row or {}).get("vitals")
                recorded = encounter.get("vitals") or {}
                if not isinstance(charted, dict) or not recorded:
                    continue
                for measured in AS_THE_ARRIVAL_IS_MEASURED:
                    arrival, stated = charted.get(measured), recorded.get(measured)
                    if arrival is None or stated is None:
                        continue
                    assert str(arrival).strip() == str(stated).strip(), \
                        (f"{mrn} E{encounter['metadata']['event_index']} {measured}: "
                         f"chart {arrival!r} against vitals {stated!r}")


def test_every_chart_is_stored_in_the_order_it_was_taken(cohorts):
    """A chart read in order is what makes its first row the arrival."""
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                chart = encounter.get("observation_chart") or []
                assert chart == sorted(chart, key=when_a_row_was_taken), \
                    f"{mrn} E{encounter['metadata']['event_index']}"


def test_no_opioid_agonist_is_ordered_beside_the_agonist_that_replaces_it(cohorts):
    """Buprenorphine is a partial agonist: a full one beside it precipitates withdrawal."""
    a_full_agonist = re.compile(r"\btramadol\b|\bmorphine\b|\bcodeine\b|\bpethidine\b", re.I)
    the_replacement = re.compile(r"buprenorphine", re.I)
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                ordered = [str(order.get("drug_name") or "")
                           for order in encounter.get("medications") or ()]
                if not any(the_replacement.search(name) for name in ordered):
                    continue
                for name in ordered:
                    assert not a_full_agonist.search(name), \
                        f"{mrn} E{encounter['metadata']['event_index']}: {name} beside buprenorphine"


def test_no_antipsychotic_a_movement_disorder_forbids_is_ordered(cohorts):
    """Risperidone and haloperidol worsen Parkinson's disease; quetiapine is the one that is given."""
    forbidden = re.compile(r"risperidone|haloperidol|olanzapine|chlorpromazine|fluphenazine", re.I)
    refuses_it = re.compile(r"parkinson", re.I)
    for patients, emr, _ in cohorts:
        for patient in patients:
            if not refuses_it.search(" | ".join(patient.get("medical_conditions") or ())):
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                for order in encounter.get("medications") or ():
                    assert not forbidden.search(str(order.get("drug_name") or "")), \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')} in Parkinson's disease")


def test_no_aminoglycoside_is_ordered_for_a_kidney_that_has_failed(cohorts):
    """Streptomycin, gentamicin and amikacin are cleared by the kidney and poison it and the ear."""
    aminoglycoside = re.compile(r"streptomycin|gentamicin|amikacin|tobramycin", re.I)
    has_failed = re.compile(r"stage 5|kidney failure|\bESRD\b|\bESKD\b|dialysis", re.I)
    for patients, emr, _ in cohorts:
        for patient in patients:
            if not has_failed.search(" | ".join(patient.get("medical_conditions") or ())):
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                for order in encounter.get("medications") or ():
                    assert not aminoglycoside.search(str(order.get("drug_name") or "")), \
                        (f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                         f"{order.get('drug_name')} at stage 5")


def test_no_visit_orders_one_drug_twice_under_two_names(cohorts):
    """A combination tablet carries its parts, so a standalone part beside it is a double dose."""
    inside_a_combination = re.compile(r"/")
    for _, emr, _ in cohorts:
        for mrn, encounters in emr.items():
            for encounter in encounters:
                ordered = [str(order.get("drug_name") or "").lower()
                           for order in encounter.get("medications") or ()]
                parts = {part.strip() for name in ordered if inside_a_combination.search(name)
                         for part in name.split("/") if len(part.strip()) > 5}
                alone = {name for name in ordered if not inside_a_combination.search(name)}
                shared = parts & alone
                assert not shared, \
                    f"{mrn} E{encounter['metadata']['event_index']}: {sorted(shared)} ordered twice"


def test_no_hand_table_names_one_record_twice():
    """A repeated key in a dict literal silently discards every row under the first copy.

    Four of these had accumulated, three of them pre-existing: `AS_THE_RECORD_ALLOWS` held
    PT000446, PT000689 and PT000203 twice each, so one correction for each was written down and
    never applied. Nothing in the pass or the suite noticed, because a shadowed row simply never
    matches anything.
    """
    import ast
    from collections import Counter

    for module in sorted(Path("src/sampling").glob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            named = [key.value for key in node.keys
                     if isinstance(key, ast.Constant) and isinstance(key.value, str)]
            repeated = {name: count for name, count in Counter(named).items() if count > 1}
            assert not repeated, f"{module.name}:{node.lineno} {repeated}"


def test_a_recovering_injury_is_staged_on_the_rate_it_goes_home_on():
    """A chronic stage is not read off the worst figure of an acute injury.

    `hold_the_kidney_label_to_its_rate` reads a visit's stage off the rate beside it, and uses the
    chronic baseline instead where the visit is an injury on top of one. An injury at the first
    visit in a record has no earlier baseline, and reading the first figure of the stay then called
    PT001264's single admission a chronic stage 5 on a filtration of 10 that the patient left at 30.
    """
    from sampling.hold_the_kidney_label_to_its_rate import _the_chronic_rate_at, the_stage_for

    recovering = {"metadata": {"diagnoses": [{"name": "Acute kidney injury on chronic kidney "
                                                      "disease, stage 3"}]},
                  "lab_results": [{"metrics": [{"name": "eGFR", "observed_value": f"{rate} mL/min"}]}
                                  for rate in (10, 14, 19, 25, 30)]}
    assert _the_chronic_rate_at(recovering, None) == 30.0
    assert the_stage_for(30.0) == "3b"
    # With a baseline on file, that is still what the chronic label follows.
    assert _the_chronic_rate_at(recovering, 42.0) == 42.0
    # A visit that is not an injury keeps reading the figure it reports.
    settled = {"metadata": {"diagnoses": [{"name": "Chronic kidney disease, stage 3a"}]},
               "lab_results": [{"metrics": [{"name": "eGFR", "observed_value": "11 mL/min"}]}]}
    assert _the_chronic_rate_at(settled, None) == 11.0
    assert the_stage_for(11.0) == "5"


def test_a_recurrence_is_named_on_the_stroke_and_not_on_the_diagnosis_beside_it():
    """Naming a second stroke does not overwrite the illness recorded next to it.

    `let_a_second_episode_say_it_is_one` renamed the first diagnosis that did not already read the
    recurrence, which is the stroke on a record it has never touched and the diagnosis *after* the
    stroke on one it has. PT000118's second run would have written the thalamic haemorrhage over
    the cirrhosis of liver beside it.
    """
    from sampling.let_a_second_episode_say_it_is_one import the_recurrence_renamed

    named = "Recurrent intracerebral haemorrhage, left thalamus"
    first_run = {"metadata": {"diagnoses": [{"name": "Intracerebral haemorrhage, left thalamus"},
                                            {"name": "Cirrhosis of liver"}]}}
    assert the_recurrence_renamed(first_run, named) == 1
    assert [item["name"] for item in first_run["metadata"]["diagnoses"]] == [
        named, "Cirrhosis of liver"]
    # Having said it once, the visit has nothing left to say.
    assert the_recurrence_renamed(first_run, named) == 0
    assert first_run["metadata"]["diagnoses"][1]["name"] == "Cirrhosis of liver"
    # A visit holding no cerebrovascular event is left alone rather than renamed at its first slot.
    elsewhere = {"metadata": {"diagnoses": [{"name": "Cirrhosis of liver"}]}}
    assert the_recurrence_renamed(elsewhere, named) == 0
    assert elsewhere["metadata"]["diagnoses"][0]["name"] == "Cirrhosis of liver"


def test_a_late_effect_is_read_as_one_however_its_hyphen_is_written():
    """The guard that keeps a late effect from being coded as an acute stroke reads every hyphen.

    The corpus writes "post-stroke" with a plain hyphen and with a non-breaking one, and a pattern
    matching only the plain hyphen let PT000159's "Exacerbation of chronic post‑stroke
    hemiparesis" pass for an acute stroke and be renamed a recurrence of itself.
    """
    from sampling.let_the_stroke_precede_its_late_effect import (
        A_LATE_EFFECT,
        NOT_AN_ACUTE_STROKE,
    )

    for hyphen in ("-", "‐", "‑", "–"):
        weakness = f"Exacerbation of chronic post{hyphen}stroke hemiparesis"
        assert NOT_AN_ACUTE_STROKE.search(weakness), weakness
        assert A_LATE_EFFECT.search(weakness), weakness
    # A stroke that only hyphenates its territory is still an acute stroke.
    assert not NOT_AN_ACUTE_STROKE.search(
        "Acute large‑territory ischemic stroke, left middle cerebral artery distribution")


def test_the_urea_written_back_is_one_its_own_check_accepts():
    """What the urea write-back produces is never what the same module calls too low.

    The write-back draws from a band capped at the figure a ward stops seeing, while the check
    asked for the ratio alone. Past a creatinine of about 1600 the two disagreed, so PT001314's
    urea was held at the cap and then read as below the floor on every run after.
    """
    from sampling.let_the_urea_follow_the_creatinine_beside_it import (
        it_is_too_low_for,
        the_urea_the_creatinine_allows,
    )

    for micromoles in (260.0, 500.0, 656.0, 1176.0, 1600.0, 1713.0, 2500.0):
        for position in (0.0, 0.5, 1.0):
            allowed = the_urea_the_creatinine_allows(micromoles, position)
            written = {"name": "Urea", "observed_value": f"{allowed} mmol/L"}
            assert not it_is_too_low_for(written, micromoles), (micromoles, position, allowed)


def test_no_sickle_cell_record_reports_a_haemoglobin_the_disease_does_not_leave(cohorts):
    """Homozygous sickle cell disease is a chronic haemolytic anaemia, on every day of every visit.

    The pass that holds these readings used to anchor on the first haemoglobin of a visit, so a
    transfused admission opening at 3.8 g/dL and going on to report 16.0 was invisible to it.
    """
    from sampling.hold_sickle_cell_haemoglobin import (
        _band_for,
        _haemoglobins_in,
        _in_grams_per_decilitre,
        _value_of,
        has_sickle_cell_disease,
    )

    for patients, emr, _ in cohorts:
        for patient in patients:
            if not has_sickle_cell_disease(patient):
                continue
            for encounter in emr.get(patient["mrn_no"]) or []:
                _, ceiling = _band_for(encounter)
                for metric in _haemoglobins_in(encounter):
                    held = _in_grams_per_decilitre(_value_of(metric))
                    assert held < ceiling, (
                        f"{patient['mrn_no']} E{encounter['metadata']['event_index']}: "
                        f"{metric['observed_value']} against a ceiling of {ceiling}")
