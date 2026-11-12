"""A named illness, a described finding and an order each answer to the record they sit in.

Four classes of claim went unmeasured because no pass looked for them, and each is decidable from
one visit without leaving it. A diagnosis called severe obesity was written over whatever body the
sampler had drawn, down to a body mass index of 30.8. A physical-examination finding of short
stature was written into four Down syndrome records, twice in the same sentence as a height of
over 174 cm. Five chronic kidney disease diagnoses named a stage while carrying the code for an
unspecified one. And a non-steroidal anti-inflammatory with no end on it was ordered for patients
whose own problem list carries peptic ulcer disease.

The thresholds here are the ones the corpus's own correct records sit on either side of, not
round numbers: the severe-obesity boundary keeps the two records whose bodies support the name,
and the short-stature boundary keeps the one record whose height is below the third centile.

A short defined course is not in this test's scope, because it is not a fault. Four of the seven
anti-inflammatory orders found were five- or ten-day courses, two of them written with the ulcer
named in the plan, and `let_the_drug_be_one_the_patient_can_take` already treats a defined course
as what the guidance allows and an open-ended order as what it does not.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}

# Class III obesity, which is what "severe" names. Below it the corpus writes "Obesity" and
# "class II", and the two records whose bodies reach this keep the name.
A_BODY_SEVERE_OBESITY_NEEDS = 35.0
# Grams per decilitre: the line below which an adult's anaemia is severe.
A_COUNT_SEVERE_ANAEMIA_NEEDS = 7.0
# Roughly the third centile for an adult, by sex, which is what a finding of short stature claims.
A_HEIGHT_SHORT_STATURE_NEEDS = {"F": 160.0, "M": 170.0}

A_SEVERE_OBESITY = re.compile(r"\b(?:severe|morbid)\w*\s+obesity", re.I)
A_SEVERE_ANAEMIA = re.compile(r"severe\s+an[ae]+mia|an[ae]+mia,?\s+severe", re.I)
# "Mean Cell Haemoglobin" is a different measurement, so the name is matched whole.
A_HAEMOGLOBIN = re.compile(r"^h[ae]moglobin$", re.I)
A_FIGURE = re.compile(r"[\d.]+")
SHORT_STATURE = re.compile(r"short stature", re.I)
A_CHRONIC_KIDNEY_DISEASE = re.compile(r"^(?:chronic kidney disease|ckd)", re.I)
A_NAMED_STAGE = re.compile(r"stage\s*([1-5])\b", re.I)
A_PEPTIC_ULCER = re.compile(r"peptic ulcer|gastric ulcer|duodenal ulcer", re.I)
A_SYSTEMIC_ANTI_INFLAMMATORY = re.compile(
    r"ibuprofen|diclofenac|naproxen|mefenamic|indomethacin|ketorolac|piroxicam|meloxicam"
    r"|celecoxib", re.I)
# A gel, a cream or an eye drop does not reach the stomach lining.
APPLIED_TO_THE_SURFACE = re.compile(r"gel|cream|ointment|patch|topical|eye|ophthalm", re.I)
# A course with an end on it: so many days or weeks, or a single dose.
A_DEFINED_COURSE = re.compile(r"\d+\s*(?:day|week)|single dose|once only", re.I)
# Seventy-five milligrams of aspirin is an antiplatelet, which a failing stomach is covered for
# rather than denied, so it is not read here as an analgesic with no end on it.
AN_ANTIPLATELET_DOSE_OF_ASPIRIN = 150.0


@pytest.fixture(scope="module")
def cohorts():
    """Every cohort's charts, and its profiles keyed by the patient they belong to."""
    loaded = {}
    for cohort, (chart_file, profile_file) in COHORTS.items():
        charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        profiles = {one["mrn_no"]: one
                    for one in json.loads((DATA_DIR / profile_file).read_text(encoding="utf-8"))}
        loaded[cohort] = (charts, profiles)
    return loaded


def the_body_mass_index_of(visit):
    """The index the visit's own vitals give, or `None` where it did not weigh or measure."""
    vitals = visit.get("vitals") or {}
    kilograms, centimetres = vitals.get("weight_kg"), vitals.get("height_cm")
    if not kilograms or not centimetres:
        return None
    return kilograms / (centimetres / 100) ** 2


def the_haemoglobin_of(visit):
    """The first haemoglobin the visit's panels report, in g/dL, or `None` where none was run."""
    for panel in visit.get("lab_results") or ():
        for metric in panel.get("metrics") or ():
            if A_HAEMOGLOBIN.match(str(metric.get("name") or "")):
                found = A_FIGURE.search(str(metric.get("observed_value") or ""))
                if found:
                    return float(found.group())
    return None


def every_visit_of(charts):
    """Each visit in a cohort, with the record it belongs to and where it sits in it."""
    for mrn, visits in charts.items():
        for position, visit in enumerate(visits):
            yield mrn, position, visit


def the_illnesses_named_in(visit):
    """Every diagnosis of one visit, with its name and its code."""
    return tuple((str(one.get("name") or ""), str(one.get("icd10_code") or ""))
                 for one in visit["metadata"].get("diagnoses") or ())


def carries_a_peptic_ulcer(profile):
    """Whether the patient's own problem list names an ulcer."""
    return bool(A_PEPTIC_ULCER.search(json.dumps(profile.get("medical_conditions") or [])))


def is_open_ended(order):
    """Whether an order was written without an end on it."""
    return not A_DEFINED_COURSE.search(str(order.get("duration") or ""))


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_obesity_is_called_severe_on_a_body_below_class_three(cohort, cohorts):
    """Three records called it severe at an index of 30.8, 31.5 and 33.4."""
    charts, _profiles = cohorts[cohort]
    unsupported = [f"{mrn}[{position}] {name!r} at BMI {index:.1f}"
                   for mrn, position, visit in every_visit_of(charts)
                   for name, _code in the_illnesses_named_in(visit)
                   if A_SEVERE_OBESITY.search(name)
                   and (index := the_body_mass_index_of(visit)) is not None
                   and index < A_BODY_SEVERE_OBESITY_NEEDS]
    assert unsupported == []


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_anaemia_is_called_severe_on_a_count_above_the_line(cohort, cohorts):
    """Two of the ten records carrying this template were admitted at 7.6 g/dL."""
    charts, _profiles = cohorts[cohort]
    unsupported = [f"{mrn}[{position}] {name!r} at Hb {grams}"
                   for mrn, position, visit in every_visit_of(charts)
                   for name, _code in the_illnesses_named_in(visit)
                   if A_SEVERE_ANAEMIA.search(name)
                   and (grams := the_haemoglobin_of(visit)) is not None
                   and grams > A_COUNT_SEVERE_ANAEMIA_NEEDS]
    assert unsupported == []


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_finding_of_short_stature_sits_beside_an_ordinary_height(cohort, cohorts):
    """Two of these wrote the finding and the height into one sentence."""
    charts, profiles = cohorts[cohort]
    unsupported = []
    for mrn, position, visit in every_visit_of(charts):
        written = json.dumps((visit.get("note") or {}).get("note") or {}, ensure_ascii=False)
        if not SHORT_STATURE.search(written):
            continue
        centimetres = (visit.get("vitals") or {}).get("height_cm")
        sex = str(profiles[mrn].get("sex") or "")
        tallest = A_HEIGHT_SHORT_STATURE_NEEDS.get(sex)
        if centimetres and tallest and centimetres > tallest:
            unsupported.append(f"{mrn}[{position}] short stature at {centimetres} cm ({sex})")
    assert unsupported == []


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_every_kidney_stage_named_is_the_stage_its_code_gives(cohort, cohorts):
    """Five diagnoses named a stage and carried N18.9, the code for an unspecified one."""
    charts, _profiles = cohorts[cohort]
    adrift = [f"{mrn}[{position}] {name!r} coded {code}"
              for mrn, position, visit in every_visit_of(charts)
              for name, code in the_illnesses_named_in(visit)
              if A_CHRONIC_KIDNEY_DISEASE.match(name)
              and (stage := A_NAMED_STAGE.search(name)) and code
              and code != f"N18.{stage.group(1)}"]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_anti_inflammatory_runs_without_end_in_a_patient_with_an_ulcer(cohort, cohorts):
    """EV000148 took one every cycle and bled from the ulcer eighty-five days later."""
    charts, profiles = cohorts[cohort]
    unsafe = []
    for mrn, position, visit in every_visit_of(charts):
        if not carries_a_peptic_ulcer(profiles[mrn]):
            continue
        for order in visit.get("medications") or ():
            named, route = str(order.get("drug_name") or ""), str(order.get("route") or "")
            if not A_SYSTEMIC_ANTI_INFLAMMATORY.search(named):
                continue
            if APPLIED_TO_THE_SURFACE.search(f"{named} {route}") or not is_open_ended(order):
                continue
            unsafe.append(f"{mrn}[{position}] {named} {order.get('frequency')} "
                          f"for {order.get('duration')!r}")
    assert unsafe == []


def test_a_single_dose_is_read_as_a_course_with_an_end_on_it():
    """The ketorolac that stays is one dose in an emergency department."""
    assert not is_open_ended({"duration": "single dose"})
    assert not is_open_ended({"duration": "5 days"})
    assert is_open_ended({"duration": "at onset of episodes"})
    assert is_open_ended({"duration": "during menses"})
    assert is_open_ended({"duration": None})


def test_a_visit_that_did_not_weigh_the_patient_has_no_index_to_read():
    assert the_body_mass_index_of({"vitals": {"weight_kg": None, "height_cm": 170.0}}) is None
    assert the_body_mass_index_of({}) is None
    weighed = {"vitals": {"weight_kg": 81.0, "height_cm": 180.0}}
    assert the_body_mass_index_of(weighed) == pytest.approx(25.0)
