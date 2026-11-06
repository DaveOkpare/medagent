"""A severe dehydration is resuscitated.

Covers `let_a_severe_dehydration_be_resuscitated`. The checks read the orders, the notes and the
timeline of every cholera visit in the corpus, not the roster, because the rule is a rule and not
a list: severe dehydration takes a hundred millilitres per kilogram inside three hours.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_severe_dehydration_be_resuscitated import (
    AN_ADULT_DOSE_FROM,
    A_CRYSTALLOID,
    A_SINGLE_ADULT_DOSE,
    THE_ADULT_SINGLE_DOSE,
    THE_FIRST_HALF_HOUR,
    THE_FLUID_PHRASE_RESTATED,
    THE_NEXT_TWO_AND_A_HALF,
    severely_dehydrated_cholera,
    settled,
    A_CHOLERA_ONLY_WONDERED_AT,
    the_adult_dose_for,
    the_antibiotic_added,
    the_antibiotic_set,
    the_single_dose_a_cholera_takes,
    the_dose_restated,
    the_resuscitation_set,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# A hundred and five visits pair a diarrhoeal cause with a grave severity: 55 cholera and 50
# whose diarrhoea the corpus never called that. One of the hundred and five was already dosed per
# kilogram and a hundred and four were not. Six further visits carry a "severe dehydration" phrase
# beside a ketoacidosis, a burn, a perforation or a polytrauma, and are deliberately out: a
# hundred millilitres per kilogram of crystalloid is the wrong treatment for every one of them.
A_SEVERE_CHOLERA_ADMISSION = 105
A_CRYSTALLOID_PHRASE = re.compile(
    r"(?:Ringer|Hartmann|normal saline)\S{0,3}(?:s)? ?(?:lactate|saline)?[^.;]{0,90}", re.I)
A_VOLUME = re.compile(r"\d[\d\s\u202f,]*\s*m[lL]\b")
# A per-kilogram dose, written either way the corpus writes it.
PER_KILOGRAM = ("mL/kg", "ml/kg", "mL per kilogram", "ml per kilogram",
                "mL kg", "mL kg")
# Day six of EV000010's stay tapers the maintenance drip, and PT001011 runs one at 125 mL an
# hour once the bolus is in. Neither is the resuscitation.
A_MAINTENANCE_TAPER = ("tapered", "reduced to", "mL/hr", "mL/h)",
                       "mL per hour", "oral fluids", "urine output")


def a_flat_crystalloid_volume(written):
    """Every phrase naming a crystalloid by a flat millilitre volume rather than per kilogram."""
    for found in A_CRYSTALLOID_PHRASE.finditer(written):
        said = found.group(0)
        if any(word in said for word in PER_KILOGRAM):
            continue
        if any(word in said for word in A_MAINTENANCE_TAPER):
            continue
        if A_VOLUME.search(said):
            yield said


@pytest.fixture(scope="module")
def corpus():
    patients = {one["mrn_no"]: one
                for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    patients.update({one["mrn_no"]: one for one in
                     json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    charts.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return patients, charts


def the_severe_visits(corpus):
    patients, charts = corpus
    return [(mrn, visit) for mrn, chart in charts.items() for visit in chart
            if severely_dehydrated_cholera(visit)]


def the_crystalloid_of(visit):
    return [one for one in visit.get("medications") or ()
            if any(word in str(one.get("drug_name", "")).lower() for word in A_CRYSTALLOID)
            and one.get("route") == "intravenous"]


# ---- the resuscitation ---------------------------------------------------------------------------

def test_the_corpus_holds_the_admissions_the_docstring_counts(corpus):
    assert len(the_severe_visits(corpus)) == A_SEVERE_CHOLERA_ADMISSION


def test_every_severe_admission_is_dosed_per_kilogram(corpus):
    off = [f"{mrn} ev{visit['metadata']['event_index']}"
           for mrn, visit in the_severe_visits(corpus)
           if [one["dosage_unit"] for one in the_crystalloid_of(visit)] != ["mL/kg", "mL/kg"]]
    assert off == [], off


def test_every_severe_admission_runs_a_hundred_millilitres_a_kilogram(corpus):
    for mrn, visit in the_severe_visits(corpus):
        given = sorted(one["dosage"] for one in the_crystalloid_of(visit))
        assert given == [30.0, 70.0], (mrn, given)
        assert sum(given) == 100.0


def test_the_first_order_runs_over_the_first_half_hour(corpus):
    for mrn, visit in the_severe_visits(corpus):
        first = next(one for one in the_crystalloid_of(visit) if one["dosage"] == 30.0)
        assert first["frequency"] == "once only"
        assert "30 minutes" in first["duration"]


def test_the_second_order_runs_over_the_next_two_and_a_half_hours(corpus):
    for mrn, visit in the_severe_visits(corpus):
        second = next(one for one in the_crystalloid_of(visit) if one["dosage"] == 70.0)
        assert second["frequency"] == "continuous infusion"
        assert "2.5 hours" in second["duration"]


def test_no_severe_admission_still_carries_a_flat_volume_of_crystalloid(corpus):
    off = []
    for mrn, visit in the_severe_visits(corpus):
        for one in visit.get("medications") or ():
            if any(w in str(one.get("drug_name", "")).lower() for w in A_CRYSTALLOID) \
                    and one.get("dosage_unit") == "mL":
                off.append(f"{mrn} ev{visit['metadata']['event_index']}")
    assert off == [], off


def test_the_oral_rehydration_salts_are_kept(corpus):
    """The bolus is added beside the salts, not in place of them."""
    kept = [one for mrn, visit in the_severe_visits(corpus)
            for one in visit.get("medications") or ()
            if "rehydration salts" in str(one.get("drug_name", "")).lower()]
    assert len(kept) > 30


# ---- the notes ----------------------------------------------------------------------------------

def test_no_severe_admissions_note_quotes_a_flat_volume_of_crystalloid(corpus):
    """The one exception is a volume belonging to the oral salts, which the regex cannot see."""
    off = []
    for mrn, visit in the_severe_visits(corpus):
        for field, written in visit["note"]["note"].items():
            if not isinstance(written, str):
                continue
            for said in a_flat_crystalloid_volume(written):
                if "rehydration s" in said or "ORS" in said:
                    continue
                off.append(f"{mrn} ev{visit['metadata']['event_index']} [{field}] {said[:70]}")
    assert off == [], off


@pytest.mark.parametrize("row", THE_FLUID_PHRASE_RESTATED,
                         ids=lambda row: f"{row[0]}-{row[1]}")
def test_every_phrase_row_has_been_applied(corpus, row):
    mrn, index, was, instead = row
    _, charts = corpus
    visit = next(one for one in charts[mrn] if one["metadata"]["event_index"] == index)
    written = " ".join(str(one) for one in visit["note"]["note"].values()
                       if isinstance(one, str))
    assert was not in written
    assert instead in written


def test_no_replacement_contains_the_phrase_it_replaces():
    for _, _, was, instead in THE_FLUID_PHRASE_RESTATED:
        assert was not in instead


# ---- the antibiotic -----------------------------------------------------------------------------

def test_every_adults_single_dose_antibiotic_is_the_adult_dose(corpus):
    """Doxycycline at three hundred milligrams and azithromycin at a gram, from twelve years up."""
    patients, _ = corpus
    off = []
    for mrn, visit in the_severe_visits(corpus):
        age = patients[mrn].get("age")
        if not isinstance(age, (int, float)) or age < AN_ADULT_DOSE_FROM:
            continue
        for one in visit.get("medications") or ():
            wanted = the_adult_dose_for(one)
            if wanted is not None and one["dosage"] != wanted:
                off.append(f"{mrn} ev{visit['metadata']['event_index']} "
                           f"{one['drug_name']} {one['dosage']}")
    assert off == [], off


def test_a_childs_single_dose_antibiotic_is_left_to_its_own_weight(corpus):
    """Below twelve the dose is milligrams per kilogram, and the pass does not touch it."""
    patients, _ = corpus
    for mrn, visit in the_severe_visits(corpus):
        age = patients[mrn].get("age")
        if isinstance(age, (int, float)) and age < AN_ADULT_DOSE_FROM:
            for one in visit.get("medications") or ():
                wanted = the_adult_dose_for(one)
                if wanted is not None:
                    assert one["dosage"] <= wanted, (mrn, one["drug_name"], one["dosage"])


def test_no_prose_in_the_cohort_states_an_antibiotic_per_kilogram(corpus):
    """An adult's dose is flat, so a per-kilogram statement beside it is the rule that was wrong."""
    said = []
    for mrn, visit in the_severe_visits(corpus):
        for field, value in ((visit.get("note") or {}).get("note") or {}).items():
            if not isinstance(value, str):
                continue
            for stem in THE_ADULT_SINGLE_DOSE:
                if re.search(rf"{stem}\w*\s+\d+(?:\.\d+)?\s*mg\s*/\s*kg", value, re.I):
                    said.append(f"{mrn} ev{visit['metadata']['event_index']} {field}")
    assert said == [], said


# ---- the timeline -------------------------------------------------------------------------------

def test_the_timeline_reads_the_orders_back(corpus):
    patients, _ = corpus
    for mrn, visit in the_severe_visits(corpus):
        entry = next((one for one in patients[mrn].get("expected_event_timeline") or ()
                      if one["event_index"] == visit["metadata"]["event_index"]), None)
        if entry is None:
            continue
        said = entry["key_highlights"]["medication_highlights"]
        assert "Ringer's lactate 30 mL/kg once only" in said, (mrn, said)
        assert "Ringer's lactate 70 mL/kg continuous infusion" in said, (mrn, said)
        assert not any(re.search(r"\d[\d\s,]*\s*mL\b(?!/kg)", one) for one in said
                       if "ringer" in one.lower()), (mrn, said)


# ---- what the pass leaves alone -----------------------------------------------------------------

def test_a_cholera_its_severity_does_not_grade_as_grave_is_left_alone(corpus):
    """Nineteen visits are graded Moderate or below; the pass writes them no bolus of its own.

    Ten of them do carry an intravenous crystalloid, which a patient who cannot drink may need,
    and the point is that none of them carries the pass's per-kilogram pair.
    """
    _, charts = corpus
    for mrn, chart in charts.items():
        for visit in chart:
            named = " ".join(one["name"].lower() for one in visit["metadata"]["diagnoses"])
            if "cholera" not in named or severely_dehydrated_cholera(visit):
                continue
            given = sorted(one["dosage"] for one in the_crystalloid_of(visit)
                           if one.get("dosage_unit") == "mL/kg")
            assert given != [30.0, 70.0], (mrn, visit["metadata"]["event_index"])


def test_a_visit_that_is_not_cholera_is_not_touched():
    visit = {"metadata": {"event_index": 1, "diagnoses": [{"name": "Severe dehydration"}]}}
    assert severely_dehydrated_cholera(visit) is False


def test_a_cholera_without_severe_dehydration_is_not_touched():
    visit = {"metadata": {"event_index": 1,
                          "diagnoses": [{"name": "Cholera with some dehydration"}]}}
    assert severely_dehydrated_cholera(visit) is False


# ---- the helpers --------------------------------------------------------------------------------

def a_severe_visit(orders):
    return {"metadata": {"event_index": 1,
                         "diagnoses": [{"name": "Cholera with severe dehydration"}]},
            "medications": list(orders), "note": {"note": {}}}


def test_the_resuscitation_replaces_a_flat_order():
    visit = a_severe_visit([{"drug_name": "Ringer's lactate", "dosage": 1000.0,
                             "dosage_unit": "mL", "route": "intravenous"}])
    assert the_resuscitation_set(visit) is True
    assert [one["dosage"] for one in visit["medications"]] == [30.0, 70.0]


def test_the_resuscitation_reports_nothing_the_second_time():
    visit = a_severe_visit([{"drug_name": "Ringer's lactate", "dosage": 1000.0,
                             "dosage_unit": "mL", "route": "intravenous"}])
    assert the_resuscitation_set(visit) is True
    assert the_resuscitation_set(visit) is False


def test_the_resuscitation_is_added_where_there_was_no_fluid():
    visit = a_severe_visit([])
    assert the_resuscitation_set(visit) is True
    assert len(visit["medications"]) == 2


def test_an_oral_crystalloid_is_not_mistaken_for_a_bolus():
    visit = a_severe_visit([{"drug_name": "oral rehydration salts", "dosage": 200.0,
                             "dosage_unit": "mL", "route": "oral"}])
    the_resuscitation_set(visit)
    assert visit["medications"][0]["drug_name"] == "oral rehydration salts"


def test_the_two_orders_the_pass_writes_are_the_guideline():
    assert (THE_FIRST_HALF_HOUR["dosage"], THE_NEXT_TWO_AND_A_HALF["dosage"]) == (30.0, 70.0)
    assert THE_FIRST_HALF_HOUR["route"] == THE_NEXT_TWO_AND_A_HALF["route"] == "intravenous"


def test_a_childs_antibiotic_is_not_raised():
    visit = a_severe_visit([{"drug_name": "doxycycline", "dosage": 60.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, 4) == ()
    assert visit["medications"][0]["dosage"] == 60.0


def test_an_adults_antibiotic_is_raised_once():
    visit = a_severe_visit([{"drug_name": "doxycycline", "dosage": 125.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, 31) == (("doxycycline", 125.0, 300.0),)
    assert the_antibiotic_set(visit, 31) == ()


def test_an_adults_azithromycin_is_raised_to_the_gram():
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 450.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, 62) == (("azithromycin", 450.0, 1000.0),)
    assert visit["medications"][0]["dosage"] == 1000.0


def test_an_antibiotic_already_at_the_adult_dose_is_left_alone():
    visit = a_severe_visit([{"drug_name": "doxycycline", "dosage": 300.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, 31) == ()


def test_an_antibiotic_above_the_adult_dose_is_not_lowered():
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 1500.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, 31) == ()


def test_a_dose_written_per_kilogram_is_not_read_as_milligrams():
    """Raising 2 mg/kg to 300 would leave the unit saying something the figure no longer means."""
    order = {"drug_name": "doxycycline", "dosage": 2.0, "dosage_unit": "mg/kg"}
    assert the_adult_dose_for(order) is None
    assert the_antibiotic_set(a_severe_visit([order]), 31) == ()


def test_another_drug_entirely_has_no_adult_single_dose():
    assert the_adult_dose_for({"drug_name": "paracetamol", "dosage": 500.0,
                               "dosage_unit": "mg"}) is None


def test_an_age_the_record_does_not_give_raises_nothing():
    visit = a_severe_visit([{"drug_name": "doxycycline", "dosage": 125.0, "dosage_unit": "mg"}])
    assert the_antibiotic_set(visit, None) == ()


def test_the_prose_follows_the_dose_that_moved():
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 450.0, "dosage_unit": "mg"}])
    visit["note"] = {"note": {"daily_notes": "Azithromycin 450 mg given orally once, then fluids."}}
    moved = the_antibiotic_set(visit, 62)
    assert the_dose_restated(visit, moved) == 1
    assert visit["note"]["note"]["daily_notes"].startswith("Azithromycin 1000 mg given orally once")


def test_the_prose_follows_a_dose_stated_per_kilogram():
    """PT000030's note states the paediatric rule itself, which an adult's flat dose replaces."""
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 900.0, "dosage_unit": "mg"}])
    visit["note"] = {"note": {"reason": "azithromycin 20 mg/kg given on arrival"}}
    moved = the_antibiotic_set(visit, 13)
    assert the_dose_restated(visit, moved) == 1
    assert visit["note"]["note"]["reason"] == "azithromycin 1000 mg given on arrival"


def test_prose_naming_the_drug_without_a_dose_is_left_alone():
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 450.0, "dosage_unit": "mg"}])
    visit["note"] = {"note": {"reason": "azithromycin given, and potassium chloride 600 mg PO"}}
    assert the_dose_restated(visit, the_antibiotic_set(visit, 62)) == 0


def test_a_dose_that_did_not_move_restates_nothing():
    visit = a_severe_visit([{"drug_name": "azithromycin", "dosage": 1000.0, "dosage_unit": "mg"}])
    visit["note"] = {"note": {"daily_notes": "azithromycin 1000 mg once"}}
    assert the_dose_restated(visit, the_antibiotic_set(visit, 62)) == 0


def test_a_patient_with_no_cholera_is_left_alone():
    assert settled({"mrn_no": "PT000001"},
                   [{"metadata": {"event_index": 1, "diagnoses": [{"name": "Malaria"}]}}]) == {}


def test_the_pass_reports_nothing_against_the_corpus_as_it_stands(corpus):
    patients, charts = corpus
    for mrn, _ in the_severe_visits(corpus):
        assert settled(patients[mrn], charts[mrn]) == {}


# ---- a cholera ordering no antibiotic at all ----------------------------------------------------

def a_cholera(diagnosis: str = "Cholera with severe dehydration", meds=None) -> dict:
    """One cholera graded gravely enough for the pass to read it, with the orders given."""
    visit = a_severe_visit(meds if meds is not None else [])
    visit["metadata"]["diagnoses"] = [{"name": diagnosis}]
    visit["metadata"]["severity"] = "Severe"
    return visit


def test_an_adult_cholera_takes_the_single_adult_doxycycline() -> None:
    order = the_single_dose_a_cholera_takes(73, 52.7)
    assert (order["drug_name"], order["dosage"], order["frequency"]) == (
        "doxycycline", A_SINGLE_ADULT_DOSE, "once only")


def test_a_childs_cholera_takes_azithromycin_by_weight() -> None:
    """GTFCC puts a child under twelve at 20 mg/kg: PT000740 is seven and 21.4 kg."""
    order = the_single_dose_a_cholera_takes(7, 21.4)
    assert (order["drug_name"], order["dosage"]) == ("azithromycin", 428.0)


def test_a_child_with_no_weight_recorded_is_given_no_per_kilogram_dose() -> None:
    assert the_single_dose_a_cholera_takes(7, None) is None


def test_an_age_the_record_does_not_give_settles_no_dose() -> None:
    assert the_single_dose_a_cholera_takes(None, 52.7) is None


def test_a_cholera_ordering_nothing_is_given_its_dose() -> None:
    visit = a_cholera()
    assert the_antibiotic_added(visit, 73, 52.7) is True
    assert visit["medications"][-1]["drug_name"] == "doxycycline"


def test_a_cholera_already_carrying_an_antibiotic_is_left_alone() -> None:
    visit = a_cholera(meds=[{"drug_name": "doxycycline", "dosage": 300.0, "dosage_unit": "mg"}])
    assert the_antibiotic_added(visit, 73, 52.7) is False


def test_a_cholera_carrying_another_antibiotic_entirely_is_left_alone() -> None:
    """Ciprofloxacin is a cholera antibiotic too, so a visit on one is already treated."""
    visit = a_cholera(meds=[{"drug_name": "ciprofloxacin", "dosage": 1000.0, "dosage_unit": "mg"}])
    assert the_antibiotic_added(visit, 73, 52.7) is False


def test_a_gastroenteritis_is_rehydrated_and_not_treated() -> None:
    """Thirty-two antibiotic-free severe diarrhoeas are gastroenteritis, and they stay that way."""
    visit = a_cholera(diagnosis="Acute gastroenteritis with severe dehydration")
    assert the_antibiotic_added(visit, 73, 52.7) is False


def test_a_cholera_the_diagnosis_only_wonders_about_earns_no_antibiotic() -> None:
    """EV000456 is coded gastroenteritis with "(possible cholera)" beside it and no outbreak."""
    visit = a_cholera(diagnosis="Acute gastroenteritis, unspecified (possible cholera)")
    assert the_antibiotic_added(visit, 81, 63.2) is False
    assert any(word in A_CHOLERA_ONLY_WONDERED_AT for word in ("possible cholera",))


def test_the_antibiotic_goes_in_before_the_crystalloids_so_the_pass_settles() -> None:
    """The resuscitation keeps its two phases last, so an order appended after them never rests."""
    patient = {"mrn_no": "PT000740", "age": 7,
               "expected_event_timeline": [{"event_index": 1, "key_highlights": {}}]}
    visit = a_cholera()
    visit["vitals"] = {"weight_kg": 21.4}
    assert settled(patient, [visit])
    assert settled(patient, [visit]) == {}
    names = [one["drug_name"] for one in visit["medications"]]
    assert names.index("azithromycin") < names.index(THE_FIRST_HALF_HOUR["drug_name"])
