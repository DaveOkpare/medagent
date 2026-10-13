"""
Gives an advanced-HIV consultation to somebody who has advanced HIV.

PT000376's record held two HIV diagnoses thirty months apart and they cannot both be hers. At minus
thirty-six months a visit codes advanced HIV disease receiving palliative care; at minus six months
another codes HIV infection, newly diagnosed. Nobody is newly diagnosed two and a half years after
being put on palliative care for the same virus.

The rest of her record decides which one is hers. She is diagnosed at minus six months, and the
three years before it read as the years before a diagnosis rather than after one: herpes zoster at
thirty-six, scabies, mumps meningitis -- the clues that get missed -- and a pregnancy carried to
term at minus twenty-four months with no mention anywhere of preventing transmission to the baby,
which is not how a pregnancy in a woman known to have HIV is conducted. So the late diagnosis is
hers and the palliative visit is not.

That visit cannot simply be renamed, because it does not describe a coherent patient at all. It
reports marked muscle wasting and progressive weight loss in somebody weighing eighty-five
kilograms whose own assessment lists obesity at a body mass index of thirty-three. It calls the
disease advanced and failing several antiretroviral regimens, and then reports a CD4 count of 486
with an undetectable viral load, which is treatment working. Three claims, no two of which can hold
together.

So it goes to a new patient built for it, and the contradictions go with the move rather than
surviving it. Nnamdi Eze is forty-four, diagnosed nine years ago, twice lost to follow-up and
restarted on a third regimen that is no longer holding: a CD4 of 41 and a viral load of 164,000,
which is what advanced disease measures, and thirty-nine kilograms, which is what wasting weighs.
The symptom burden the visit describes -- the diarrhoea, the oral candidiasis, the pain needing
morphine, the pressure-area risk -- is his, and so are the two conversations that cited it.

Usage:
    python src/sampling/let_the_virus_belong_to_a_life_it_fits.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_one_life_carry_one_illness_at_a_time import (
    the_new_record_kept_inside_the_window,
)
from sampling.share_out_the_catastrophes import (
    COHORTS,
    MRN,
    Corpus,
    Episode,
    Recipient,
    given_away,
    loaded,
    saved,
    the_next_record_number,
    what_the_corpus_knows,
)

WHOSE_RECORD = "PT000376"
THE_VISIT_THAT_IS_NOT_HERS = 4
WHAT_IT_CODES = "Advanced HIV disease receiving palliative care"

# Who the visit actually describes. Everything here is chosen to agree with what the note reports:
# the wasting, the pain, the diarrhoea and the candidiasis are a man whose treatment has stopped
# working, not a woman with a body mass index of thirty-three.
# He keeps her country and her town, which is what the mover is built to do: an address, a
# telephone number and a pair of coordinates are a place, and moving a visit across a border
# without moving those leaves a Kenyan on a Nigerian number at a Nigerian address. What is his
# own is who he is -- the name, the people, the body and the years.
WHO_IT_BELONGS_TO = {
    "name": "Nnamdi Eze",
    "age": 44,
    "sex": "M",
    "weight_kg": 39.0,
    "height_cm": 171.0,
    "occupation": "Was a long-distance lorry driver; no longer able to work",
    "marital_status": "Widowed",
    "language": ["Igbo", "English"],
    "medical_conditions": ["Advanced HIV disease", "HIV-related wasting syndrome"],
    "pregnancy_status": "Not applicable",
    "has_insurance": False,
    "health_literacy": "Medium Health Literacy",
}
THE_HOUSE_HE_LIVES_IN = {
    "ethnicity": "Igbo",
    "religion": "Anglican Christianity",
    "education_level": "Primary Education",
    "socioeconomic_status": "Low Income / Subsistence",
    "residence_type": "Rural",
    "distance_to_nearest_facility_km": 14.0,
    "household_structure": "Cared for by his sister and her two children",
    "health_decision_maker": "Self",
    "traditional_medicine_use": "Uses traditional/herbal remedies alongside formal care",
    "stigma_sensitivity": "Conceals the diagnosis from all but his sister",
    "displacement_status": "Not displaced",
    "digital_access": {"device_type": "Basic Phone (Voice/SMS only)",
                       "connectivity_quality": "Poor", "data_cost_sensitivity": True},
}
# What the note has to stop claiming. A count of 486 with nothing detectable is treatment working,
# and a man described as wasted does not weigh eighty-five kilograms or carry a body mass index of
# thirty-three. The opening sentence belonged to her intensive-care admission, which stays with her.
AS_THE_NOTE_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    ("2 weeks ago Chidinma was in intensive care with Hypertensive emergency, and that admission "
     "is the background to this consultation. ", ""),
    ("despite having been on several antiretroviral regimens",
     "nine years after diagnosis and nine weeks after restarting a third antiretroviral regimen, "
     "having twice been lost to follow-up"),
    ("weight 85.0 kg", "weight 39.0 kg"),
    ("Overall picture is advanced HIV with treatment success (CD4 486, VL <50) but high symptom "
     "burden requiring ongoing palliative management.",
     "Overall picture is advanced HIV with treatment failure (CD4 41 cells/mm3, viral load 164,000 "
     "copies/mL) and a high symptom burden; resistance testing is not available here, so the "
     "regimen is continued while the symptoms are treated and the goals of care are discussed with "
     "him and his sister."),
    # Her hypertension, her diabetes, her dyslipidaemia and her obesity were four of the eight
    # problems this assessment listed, and they stay with her. The list is replaced whole rather
    # than having four lines cut out of it, which would leave it numbered 1, 6, 7, 8.
    ("2. Hypertension – controlled on current regimen.\n"
     "3. Type 2 Diabetes Mellitus – stable.\n"
     "4. Dyslipidaemia – stable.\n"
     "5. Obesity – BMI ≈ 33 kg/m².\n"
     "6. Chronic diarrhoea secondary to HIV\u2011related enteropathy.\n"
     "7. Oral candidiasis.\n"
     "8. Sacral pressure\u2011area risk.",
     "2. Chronic diarrhoea secondary to HIV\u2011related enteropathy.\n"
     "3. Oral candidiasis.\n"
     "4. Sacral pressure\u2011area risk.\n"
     "5. HIV\u2011related wasting syndrome."),
)


def the_episode_that_leaves(encounters: Any) -> Any:
    """The visit that is not this patient's, as the mover expects it.

    Args:
        encounters: The patient's visits.

    Returns:
        The episode, or `None` where the visit is no longer there.
    """
    for encounter in encounters or []:
        metadata = encounter.get("metadata") or {}
        if int(metadata.get("event_index") or 0) != THE_VISIT_THAT_IS_NOT_HERS:
            continue
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if days is None:
            return None
        return Episode(abs(float(days)), THE_VISIT_THAT_IS_NOT_HERS, WHAT_IT_CODES,
                       float(WHO_IT_BELONGS_TO["weight_kg"]))
    return None


def as_he_should_read(patient: Dict[str, Any]) -> None:
    """Writes the life the visit describes over the one the mover guessed at.

    Args:
        patient: The new patient, changed in place.
    """
    patient.update(WHO_IT_BELONGS_TO)
    patient["sociocultural"] = dict(THE_HOUSE_HE_LIVES_IN)
    patient["consultation_type"] = "Patient querying for self"
    patient["proxy_details"] = None
    patient["has_disability"] = True
    patient["height_cm"] = WHO_IT_BELONGS_TO["height_cm"]


def the_body_that_was_weighed(encounters: Any) -> int:
    """Puts his own body on the visit, not the body of the patient it came from.

    The mover takes a new patient's weight from the visit that weighed them, which is right when
    the visit really did weigh them. Here the visit weighed her, and what it says about wasting is
    the evidence of whose body it is -- so the figures follow the description rather than the other
    way about.

    Args:
        encounters: The new patient's visits, changed in place.

    Returns:
        How many readings changed.
    """
    changed = 0
    for encounter in encounters or []:
        vitals = encounter.get("vitals")
        if not isinstance(vitals, dict):
            continue
        for field, figure in (("weight_kg", WHO_IT_BELONGS_TO["weight_kg"]),
                              ("height_cm", WHO_IT_BELONGS_TO["height_cm"])):
            if field in vitals and vitals[field] != figure:
                vitals[field] = figure
                changed += 1
    return changed


def the_note_that_fits_him(encounters: Any) -> int:
    """Stops the moved note claiming three things that cannot all be true.

    Args:
        encounters: The new patient's visits, changed in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for encounter in encounters or []:
        holder = ((encounter.get("note") or {}).get("note")) or {}
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            corrected = written
            for was, instead in AS_THE_NOTE_SHOULD_READ:
                corrected = corrected.replace(was, instead)
            if corrected != written:
                holder[field] = corrected
                changed += 1
    return changed


def moved_to_a_life_it_fits(corpus: Corpus, known: Any, taken: set) -> Counter:
    """Moves the advanced-HIV visit to a patient built for it.

    Args:
        corpus: The cohort, changed in place.
        known: What the corpus shows about ages, work and names.
        taken: The names already in use.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    source = next((one for one in corpus.patients if one.get("mrn_no") == WHOSE_RECORD), None)
    if source is None:
        return changed
    episode = the_episode_that_leaves(corpus.emr.get(WHOSE_RECORD))
    if episode is None:
        return changed
    carrying = next((one["mrn_no"] for one in corpus.patients
                     if str(one.get("name") or "") == WHO_IT_BELONGS_TO["name"]), None)
    if carrying is not None:
        # He already exists. His record is settled again rather than left alone, because the passes
        # that keep two patients from sharing one body will have redrawn the weight and height this
        # visit's own description of wasting fixes, and this pass is the authority on them.
        return the_record_settled(corpus, carrying)
    prefix, number = the_next_record_number(corpus.patients)
    mrn = MRN.format(prefix=prefix, number=number)
    recipient = Recipient(mrn, str(WHO_IT_BELONGS_TO["name"]), int(WHO_IT_BELONGS_TO["age"]),
                          str(WHO_IT_BELONGS_TO["sex"]),
                          str(WHO_IT_BELONGS_TO["occupation"]),
                          str(THE_HOUSE_HE_LIVES_IN["ethnicity"]),
                          str(THE_HOUSE_HE_LIVES_IN["household_structure"]))
    if str(WHO_IT_BELONGS_TO["name"]) in taken:
        return changed
    if not given_away(source, (episode,), recipient, corpus, known):
        return changed
    if not any(one.get("mrn_no") == mrn for one in corpus.patients):
        return changed
    changed["a visit moved to the life it describes"] += 1
    changed.update(the_record_settled(corpus, mrn))
    changed.update(the_new_record_kept_inside_the_window(mrn, corpus))
    return changed


def the_record_settled(corpus: Corpus, mrn: str) -> Counter:
    """Writes the life the visit describes over whatever another pass has since guessed at.

    Args:
        corpus: The cohort, changed in place.
        mrn: His record number.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    his = next((one for one in corpus.patients if one.get("mrn_no") == mrn), None)
    if his is None:
        return changed
    was = (his.get("weight_kg"), his.get("height_cm"), his.get("age"))
    as_he_should_read(his)
    if was != (his.get("weight_kg"), his.get("height_cm"), his.get("age")):
        changed["a body put back on the person it belongs to"] += 1
    changed["a passage that stopped contradicting itself"] += the_note_that_fits_him(
        corpus.emr.get(mrn))
    changed["a reading put back on the body it belongs to"] += the_body_that_was_weighed(
        corpus.emr.get(mrn))
    return changed


def main() -> None:
    """Let the virus belong to a life it fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    both = {cohort: loaded(cohort) for cohort in sorted(COHORTS)}
    everyone = [one for corpus in both.values() for one in corpus.patients]
    visits = {mrn: events for corpus in both.values() for mrn, events in corpus.emr.items()}
    known = what_the_corpus_knows(everyone, visits)
    taken = {str(one.get("name") or "") for one in everyone}
    changed = moved_to_a_life_it_fits(both["train"], known, taken)
    if changed and not arguments.dry_run:
        saved("train", both["train"])
    print(json.dumps({"changed": dict(changed)}, indent=1))


if __name__ == "__main__":
    main()
