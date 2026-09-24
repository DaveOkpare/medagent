"""Fitting an encounter's clinical content to the patient who owns it."""

import pytest

from sampling.clinical_sex_age_fit import (
    Subject,
    applies_to,
    fitted_diagnosis_name,
    fitted_icd10_code,
    fitted_imaging_text,
    fitted_prose,
)
from sampling.paediatric_prescribing import Order, rewritten_plan, substitute

WOMAN = Subject(sex="F", age=42.0)
MAN = Subject(sex="M", age=49.0)
BOY = Subject(sex="M", age=8.0)
BABY = Subject(sex="M", age=0.1)


# ==========================================================================
# DIAGNOSIS NAMES
# ==========================================================================

@pytest.mark.parametrize("name, subject, expected", [
    ("Postmenopausal or age-related osteoporosis", MAN, "Age-related osteoporosis"),
    ("Postmenopausal or age-related osteoporosis", WOMAN, "Postmenopausal or age-related osteoporosis"),
    ("Uncomplicated gonococcal urethritis or cervicitis", MAN, "Uncomplicated gonococcal urethritis"),
    ("Uncomplicated gonococcal urethritis or cervicitis", WOMAN, "Uncomplicated gonococcal cervicitis"),
    ("Contraceptive counselling", MAN, "Family planning counselling for a male partner"),
    ("Contraceptive counselling", WOMAN, "Contraceptive counselling"),
    ("Acute pyelonephritis", MAN, "Acute pyelonephritis"),
])
def test_a_diagnosis_takes_the_name_that_fits_the_patients_sex(name, subject, expected):
    assert fitted_diagnosis_name(name, subject) == expected


INFANT_PNEUMONIA = "Pneumonia in a young infant (possible serious bacterial infection)"


@pytest.mark.parametrize("subject, expected", [
    (BABY, INFANT_PNEUMONIA),
    (BOY, "Pneumonia in a child"),
    (Subject(sex="M", age=82.0), "Community-acquired pneumonia"),
])
def test_an_infant_diagnosis_becomes_its_age_correspondent(subject, expected):
    assert fitted_diagnosis_name(INFANT_PNEUMONIA, subject) == expected


def test_the_icd10_code_follows_the_renamed_diagnosis():
    assert fitted_icd10_code(INFANT_PNEUMONIA, "P23.9", Subject(sex="M", age=82.0)) == "J18.9"
    assert fitted_icd10_code(INFANT_PNEUMONIA, "P23.9", BOY) == "J18.0"


def test_an_infants_own_diagnosis_keeps_its_perinatal_code():
    assert fitted_icd10_code(INFANT_PNEUMONIA, "P23.9", BABY) == "P23.9"


# ==========================================================================
# NOTE PROSE
# ==========================================================================

@pytest.mark.parametrize("text, subject, expected", [
    ("No head injury, not pregnant.", MAN, "No head injury."),
    ("No head injury, not pregnant.", WOMAN, "No head injury, not pregnant."),
    ("Purulent discharge at the urethral meatus or cervical os, no adnexal or testicular tenderness.", MAN,
     "Purulent discharge at the urethral meatus, no testicular tenderness."),
    ("Purulent discharge at the urethral meatus or cervical os, no adnexal or testicular tenderness.", WOMAN,
     "Purulent discharge at the cervical os, no adnexal tenderness."),
    ("Tender palpable bladder, enlarged prostate or urethral narrowing on assessment.", WOMAN,
     "Tender palpable bladder, urethral narrowing or a pelvic mass on assessment."),
    ("no features of pelvic inflammatory disease or epididymitis.", WOMAN,
     "no features of pelvic inflammatory disease."),
    ("urinalysis, pregnancy test and ultrasound guide the differential.", MAN,
     "urinalysis and ultrasound guide the differential."),
])
def test_prose_examines_only_anatomy_the_patient_has(text, subject, expected):
    assert fitted_prose(text, subject) == expected


def test_infant_wording_is_rewritten_for_an_older_patient():
    subjective = "reports fast breathing, poor feeding and a cough for 2 days. No convulsions, no apnoea, no jaundice."
    assert fitted_prose(subjective, Subject(sex="M", age=82.0)) == (
        "reports fast breathing, poor appetite and a cough for 2 days. "
        "No confusion, no chest pain, no haemoptysis.")


def test_an_infants_own_note_keeps_its_infant_wording():
    subjective = "reports fast breathing, poor feeding and a cough for 2 days."
    assert fitted_prose(subjective, BABY) == subjective


def test_prose_that_needs_no_repair_is_returned_untouched():
    note = "Assessment line one.\n\nLine two  with its own spacing."
    assert fitted_prose(note, MAN) is note


# ==========================================================================
# INVESTIGATIONS
# ==========================================================================

@pytest.mark.parametrize("panel, subject, expected", [
    ("Urine Pregnancy Test", MAN, False),
    ("Urine Pregnancy Test", WOMAN, True),
    ("Full Blood Count", MAN, True),
])
def test_a_pregnancy_test_is_only_orderable_for_a_woman(panel, subject, expected):
    assert applies_to(panel, subject) is expected


def test_imaging_reports_only_organs_the_patient_has():
    finding = "No free fluid, normal appendix not visualised, kidneys and ovaries normal"
    assert fitted_imaging_text(finding, BOY) == (
        "No free fluid, normal appendix not visualised, kidneys and bladder normal")
    assert fitted_imaging_text(finding, WOMAN) == finding


# ==========================================================================
# PRESCRIBING
# ==========================================================================

def _order(drug, dose, route="oral", frequency="twice daily", duration="7 days"):
    return Order(drug_name=drug, dosage=dose, dosage_unit="mg", route=route, frequency=frequency, duration=duration)


def test_a_tetracycline_for_a_young_child_becomes_the_indicated_alternative():
    replacement = substitute(_order("doxycycline", 75.0), "Cholera with severe dehydration", age=5.5, weight_kg=18.4)
    assert replacement.drug_name == "azithromycin"
    assert replacement.dosage == 370.0
    assert replacement.duration == "single dose"


def test_brucellosis_in_a_young_child_moves_to_co_trimoxazole():
    replacement = substitute(_order("doxycycline", 40.0), "Brucellar spondylodiscitis", age=5.7, weight_kg=20.0)
    assert (replacement.drug_name, replacement.dosage, replacement.duration) == ("co-trimoxazole", 100.0, "6 weeks")


def test_a_fluoroquinolone_for_childhood_pyelonephritis_moves_to_a_cephalosporin():
    replacement = substitute(_order("ciprofloxacin", 450.0), "Acute pyelonephritis", age=9.9, weight_kg=30.0)
    assert (replacement.drug_name, replacement.dosage, replacement.route) == ("cefixime", 240.0, "oral")


def test_ciprofloxacin_for_dysentery_is_left_alone_as_the_paediatric_first_line():
    assert substitute(_order("ciprofloxacin", 250.0), "Acute bacillary dysentery", age=2.8, weight_kg=17.2) is None


def test_an_adult_keeps_the_drug_a_child_could_not_have():
    assert substitute(_order("doxycycline", 100.0), "Cholera with severe dehydration", age=34.0, weight_kg=60.0) is None


def test_a_topical_order_is_never_substituted():
    order = _order("ciprofloxacin ear drops", 0.3, route="topical")
    assert substitute(order, "Acute otitis externa", age=4.3, weight_kg=16.0) is None


def test_the_plan_prose_follows_the_substituted_drug():
    withdrawn = _order("ciprofloxacin", 450.0)
    replacement = _order("cefixime", 240.0, frequency="once daily", duration="10 days")
    plan = ("2. ciprofloxacin 450 mg oral twice daily for 7 days. "
            "4. Oral ciprofloxacin for 7 days adjusted to urine culture.")
    assert rewritten_plan(plan, withdrawn, replacement) == (
        "2. cefixime 240 mg oral once daily for 10 days. "
        "4. Oral cefixime for 7 days adjusted to urine culture.")
