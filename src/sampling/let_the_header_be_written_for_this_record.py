"""Put the header's free text back on the record it belongs to.

The dispersal that built the later patients carried their biodata prose across with them, so a
stigma note written about a woman sits on a man, an occupation names a dialysis schedule in a record
with no kidney in it, and a problem list carries HIV for a patient their own notes screened and found
non-reactive, twice.

Four faults, each repaired where the record is the authority:

- A stigma note's pronouns are the patient's own, so they follow the patient's sex. So are an
  occupation's, where the work it describes is one a body limits: one record reads "walks with a
  limp from a childhood farm accident that left him with a permanent leg injury" about a woman.
- "First time using this service" cannot stand on a record holding a dozen earlier conversations.
- HIV comes off a problem list where the record screened for it and found nothing, and holds no
  antiretroviral, no HIV-linked visit and no conversation about it. The notes are left alone: they
  are consistent, and the list is the one line that disagrees with them.
- A free-text line naming a diagnosis or a treatment the record never mentions is rewritten for what
  the patient does have, or cleared where the field is optional. A line describing a behaviour or
  what neighbours assume is not a diagnosis and stays. The replacement lines carry the patient's own
  sex: four of the six records given "Retired fisherman" here are women, and writing the man's word
  onto them made this pass and
  `let_the_trade_be_named_for_the_person_who_works_it` take turns undoing each other.

Usage:
    python src/sampling/let_the_header_be_written_for_this_record.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A stigma note is written about the patient from end to end, so every pronoun in it is theirs.
AS_A_MAN_IS_WRITTEN_ABOUT: Tuple[Tuple[str, str], ...] = (
    (r"\bshe\b", "he"), (r"\bShe\b", "He"), (r"\bher own\b", "his own"),
    (r"\bherself\b", "himself"), (r"\bhers\b", "his"), (r"\bher\b", "his"), (r"\bHer\b", "His"),
)
AS_A_WOMAN_IS_WRITTEN_ABOUT: Tuple[Tuple[str, str], ...] = (
    (r"\bhe\b", "she"), (r"\bHe\b", "She"), (r"\bhimself\b", "herself"),
    (r"\bhis\b", "her"), (r"\bHis\b", "Her"), (r"\bhim\b", "her"),
)

# The claim a record with earlier conversations on it cannot make, and the punctuation it hangs from.
A_FIRST_VISIT = re.compile(r",?\s*first time (?:seeking care through this platform|using (?:this|the) service"
                           r"|on this platform)", re.IGNORECASE)
MORE_THAN_ONE_CONVERSATION = 1

# What the record has to show for HIV before a problem list may claim it.
AN_HIV_SCREEN = re.compile(r"\bHIV\b", re.IGNORECASE)
IT_FOUND_NOTHING = re.compile(r"negative|non-?reactive", re.IGNORECASE)
ON_TREATMENT = re.compile(r"antiretroviral|\bART\b|tenofovir|dolutegravir|efavirenz|lamivudine"
                          r"|emtricitabine|nevirapine|zidovudine|abacavir|atazanavir|lopinavir"
                          r"|ritonavir|\bTLD\b", re.IGNORECASE)
AN_HIV_CONDITION = re.compile(r"\bHIV\b", re.IGNORECASE)

# Ghana's National Health Insurance Scheme exempts everyone aged seventy and over from the premium
# and enrols them automatically, so a Ghanaian of that age being uninsured is a label nobody in the
# country carries.
THE_SCHEME_ENROLS_THEM_FREE_FROM = 70.0
WHERE_THE_OLD_ARE_ENROLLED = "Ghanaian"

# Nobody under this age is married, cohabiting, widowed or divorced on a record, and the status the
# corpus writes for a minor.
NOBODY_IS_MARRIED_UNDER = 18.0
A_MINOR_IS = "Single"
A_MARRIAGE = re.compile(r"married|cohabit|polygam|widow|divorc|separated", re.IGNORECASE)

# A free-text line written for another record, and what this one supports. `None` clears the field,
# which `stigma_sensitivity` and `proxy_details` are both optional enough to carry.
A_LINE_FOR_ANOTHER_RECORD: Dict[str, Dict[str, Optional[str]]] = {
    # A stroke in the household note of a record with no stroke in it.
    "PT000541": {"household_structure": "Lives with his wife, who assists him with daily tasks"},
    "PT000566": {"household_structure": "Lives with his wife, who assists him with daily tasks"},
    # Heart and lung disease blamed for health problems in a record that holds neither.
    "PT000648": {"stigma_sensitivity": "Defensive when asked about his drinking, and minimizes it "
                 "when asked directly"},
    # The same deflection in three more records. Two hold a liver or a lung disease that the
    # drinking does explain, so the deflection moves to something their own life offers: a relief
    # camp's water for the man displaced to one, and old age for the man of seventy-seven. The
    # third holds no drinking at all, and an epilepsy a market trader has every reason to hide.
    "PT000719": {"occupation": "Tailor",
                 "stigma_sensitivity": "Defensive when asked about his drinking, and blames his "
                 "health problems on the water and the food at the relief camp"},
    "PT000739": {"stigma_sensitivity": "Reluctant to let anyone at the market know about his "
                 "seizures, fearing customers will take them for a spiritual affliction"},
    "PT000900": {"stigma_sensitivity": "Defensive when asked about his drinking, and blames his "
                 "health problems solely on his chest and his age"},
    # The same heart-and-lung deflection in four more records, each holding only part of it: a
    # mechanic with epilepsy and no drinking at all, a man and a woman in heart failure with no
    # lung disease, and a pastoralist whose son credits him with a heart condition he has not got.
    "PT000689": {"stigma_sensitivity": "Reluctant to mention the seizures to anyone at the "
                 "workshop, in case he is thought unfit to work on a customer's vehicle"},
    "PT000899": {"stigma_sensitivity": "Defensive when asked about his drinking, and blames his "
                 "health problems solely on his heart"},
    "PT000901": {"stigma_sensitivity": "Defensive when asked about her drinking, and blames her "
                 "health problems solely on her heart"},
    "PT000720": {"proxy_details": "Son presenting on behalf of his 82-year-old father, whose "
                 "chest has been bad for years"},
    # A trade whose name belongs to a woman, in four records of men who do the same work.
    "PT000769": {"occupation": "Tailor"},
    "PT001019": {"occupation": "Tailor"},
    "PT001121": {"occupation": "Tailor"},
    "PT001238": {"occupation": "Tailor"},
    # A heart condition in the proxy line of a record whose only illness is a pneumonia.
    "PT000667": {"proxy_details": "He is currently too breathless to type comfortably with this "
                 "chest infection, so a close friend is messaging on his behalf describing what "
                 "he's experiencing"},
    # A lifelong cerebral palsy in a record whose condition is a peripheral neuropathy, carried by a
    # sister on a consult the header files as a neighbour's.
    "PT000662": {"proxy_details": "A neighbour who helps her get about is messaging on her behalf "
                 "about the numbness and weakness in her feet"},
    # Vision lost to a diabetes none of these records holds.
    "PT000713": {"occupation": "Farmer, now limited by the residual weakness in her legs"},
    "PT001162": {"occupation": "Farmer"},
    "PT001163": {"occupation": "Farmer, now limited by breathlessness on the smallest exertion"},
    "EV000441": {"occupation": "Farmer"},
    # Hepatitis B named as the origin of a liver disease no record of theirs attributes to it.
    "PT000752": {"stigma_sensitivity": "Reluctant to discuss his liver condition, because the "
                 "community assumes it comes from drinking"},
    "PT000753": {"stigma_sensitivity": "Reluctant to discuss his liver condition, because the "
                 "community assumes it comes from drinking"},
    "PT000755": {"stigma_sensitivity": "Reluctant to discuss her liver condition, because the "
                 "community assumes it comes from drinking"},
    "PT000757": {"stigma_sensitivity": "Reluctant to discuss her liver condition, because the "
                 "community assumes it comes from drinking"},
    "PT000763": {"stigma_sensitivity": "Worried about being thought to have brought his liver "
                 "condition on himself"},
    "PT000764": {"stigma_sensitivity": "Worried about being thought to have brought his liver "
                 "condition on himself"},
    "PT000765": {"stigma_sensitivity": "Worried about being thought to have brought her liver "
                 "condition on herself"},
    "PT000766": {"stigma_sensitivity": "Worried about being thought to have brought her liver "
                 "condition on herself"},
    # A liver condition in three records that hold no liver disease at all.
    "PT000754": {"stigma_sensitivity": None},
    "PT000756": {"stigma_sensitivity": None},
    "PT000758": {"stigma_sensitivity": None},
    # Depression, anxiety and a tramadol dependency in records that hold none of them.
    "PT000814": {"stigma_sensitivity": None},
    "PT001042": {"stigma_sensitivity": None},
    "PT001365": {"stigma_sensitivity": None},
    # Heart and lung disease, and a dialysis schedule, in a record that holds neither.
    "PT000902": {"stigma_sensitivity": None, "occupation": "Retired fisherman"},
    # Labels that cannot stand together. A trade nobody holds at sixteen, a degree nobody holds
    # without schooling, a herder in a slum, a grown adult whose health decisions are somebody
    # else's, a marriage at eighteen in a household the same record says they live alone in.
    "PT001453": {"occupation": "Former bank manager, not currently working",
                 "education_level": "Tertiary Education (University / Polytechnic)",
                 "socioeconomic_status": "Middle Income", "health_decision_maker": "Self"},
    "EV000411": {"education_level": "Vocational / Technical Training",
                 "health_decision_maker": "Self"},
    "PT000767": {"residence_type": "Rural"},
    "PT001203": {"education_level": "Tertiary Education (University / Polytechnic)",
                 "health_decision_maker": "Self",
                 "health_literacy": "High Health Literacy (Familiar with clinical concepts)"},
    # Work inside a bank nobody is hired to without finishing school: eleven tellers, officers and
    # managers with primary or no formal education, and a twelfth who is a junior officer today on
    # a subsistence income, which no salaried bank post pays. The corpus's own pairing for a bank
    # officer at that schooling is a lower-middle income, so hers goes with her education.
    "PT000727": {"education_level": "Secondary Education"},
    "PT000852": {"education_level": "Secondary Education"},
    "PT000879": {"education_level": "Secondary Education"},
    "PT000983": {"education_level": "Secondary Education"},
    "PT000998": {"education_level": "Secondary Education"},
    "PT001029": {"education_level": "Secondary Education"},
    "PT001107": {"education_level": "Secondary Education"},
    "PT001190": {"education_level": "Secondary Education"},
    "PT001211": {"education_level": "Secondary Education",
                 "socioeconomic_status": "Lower-Middle Income"},
    "PT001422": {"education_level": "Secondary Education"},
    "EV000406": {"education_level": "Secondary Education"},
    "EV000486": {"education_level": "Secondary Education"},
    "EV000488": {"education_level": "Secondary Education"},
    "PT000572": {"occupation": "Primary school pupil"},
    "PT000513": {"occupation": "Farm labourer on the family plot"},
    "PT000585": {"occupation": "Primary school pupil"},
    "PT000642": {"household_structure": "Lives with her husband"},
    "PT001066": {"pregnancy_status":
                 "History of prior pregnancy (not currently pregnant or breastfeeding)"},
    "EV000200": {"marital_status": "Single", "health_decision_maker": "Self"},
    # Sixteen, and married to a husband she lives with: the marriage goes under the rule above, and
    # the household it put her in goes with it.
    "PT000669": {"household_structure": "Lives with parents and two siblings"},
    # Moderate Alzheimer's disease dementia, with his wife answering for him.
    "PT000406": {"health_decision_maker": "Spouse / Partner", "has_disability": True},
    # A teaching degree on a record whose own clinic visits are for Down syndrome.
    "PT000211": {"occupation": "Retired, formerly worked in a sheltered workshop",
                 "education_level": "Primary Education"},
    # A woman whose own household names a child she has, with no pregnancy on the record. Two of
    # the six have breastfeeding in their notes; the rest say only that the child is there.
    "PT000188": {"pregnancy_status":
                 "History of prior pregnancy (not currently pregnant or breastfeeding)"},
    "PT000198": {"pregnancy_status": "Currently breastfeeding (post-delivery)"},
    "PT000246": {"pregnancy_status": "Currently breastfeeding (post-delivery)"},
    "PT000531": {"pregnancy_status":
                 "History of prior pregnancy (not currently pregnant or breastfeeding)"},
    "PT000574": {"pregnancy_status":
                 "History of prior pregnancy (not currently pregnant or breastfeeding)"},
    "PT000591": {"pregnancy_status":
                 "History of prior pregnancy (not currently pregnant or breastfeeding)"},
    # A dialysis schedule nothing in these records orders.
    "PT001055": {"occupation": "Retired fisherwoman"},
    "PT001245": {"occupation": "Was a taxi driver, now unable to work"},
    "PT001440": {"occupation": "Was a taxi driver, now unable to work"},
    "EV000434": {"occupation": "Retired fisherwoman"},
    "EV000445": {"occupation": "Retired fisherwoman"},
    "EV000465": {"occupation": "Retired fisherwoman"},
    "EV000481": {"occupation": "Retired fisherman"},
}
# The fields the biodata holds directly. Everything else named in the table below is in
# `sociocultural`.
THE_HEADER_HOLDS_IT = ("occupation", "proxy_details", "disposition", "marital_status",
                       "pregnancy_status", "has_disability", "health_literacy", "name")


def _sexed_for(patient: Dict[str, Any], written: str) -> str:
    """One line of header prose with its pronouns put on the patient it describes."""
    readings = (AS_A_MAN_IS_WRITTEN_ABOUT if patient.get("sex") == "M"
                else AS_A_WOMAN_IS_WRITTEN_ABOUT)
    for was, instead in readings:
        written = re.sub(was, instead, written)
    return written


def the_stigma_sexed(patient: Dict[str, Any]) -> int:
    """Put a stigma note's pronouns on the patient it is about, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the note changed, `0` otherwise.
    """
    culture = patient.get("sociocultural") or {}
    written = culture.get("stigma_sensitivity")
    if not isinstance(written, str):
        return 0
    settled = _sexed_for(patient, written)
    if settled == written:
        return 0
    culture["stigma_sensitivity"] = settled
    return 1


def the_occupation_sexed(patient: Dict[str, Any]) -> int:
    """Put an occupation's pronouns on the patient whose work it describes, in place.

    The occupation carries a pronoun whenever it says what the body can no longer do -- "walks with
    a limp from a childhood farm accident that left him with a permanent leg injury" -- and that
    sentence is about the patient from end to end, exactly as a stigma note is.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the occupation changed, `0` otherwise.
    """
    written = patient.get("occupation")
    if not isinstance(written, str):
        return 0
    settled = _sexed_for(patient, written)
    if settled == written:
        return 0
    patient["occupation"] = settled
    return 1


def the_first_visit_unclaimed(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Take "first time using this service" off a record with earlier conversations, in place.

    Args:
        patient: The patient, corrected in place.
        record: Their conversations, read for how many there are.

    Returns:
        How many fields changed.
    """
    if len(record.get("sessions") or ()) <= MORE_THAN_ONE_CONVERSATION:
        return 0
    changed = 0
    for field in THE_HEADER_HOLDS_IT:
        written = patient.get(field)
        if not isinstance(written, str):
            continue
        settled = A_FIRST_VISIT.sub("", written)
        if settled != written:
            patient[field] = settled
            changed += 1
    return changed


def the_record_screened_for_hiv_and_found_nothing(encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether the record tested for HIV and every result it holds was negative.

    Args:
        encounters: The patient's visits.

    Returns:
        `True` where at least one HIV panel ran and none was reactive.
    """
    results = [metric for encounter in encounters
               for panel in encounter.get("lab_results") or ()
               if AN_HIV_SCREEN.search(str(panel.get("panel_name") or ""))
               for metric in panel.get("metrics") or ()]
    return bool(results) and all(IT_FOUND_NOTHING.search(str(metric.get("observed_value") or ""))
                                 for metric in results)


def the_record_treats_hiv(encounters: Sequence[Dict[str, Any]], record: Dict[str, Any]) -> bool:
    """Whether anything other than the problem list says the patient has HIV.

    Args:
        encounters: The patient's visits.
        record: Their conversations.

    Returns:
        `True` where an antiretroviral, an HIV-linked visit, HIV prose or an HIV conversation exists.
    """
    for encounter in encounters:
        if AN_HIV_CONDITION.search(str(encounter["metadata"].get("linked_condition") or "")):
            return True
        if any(ON_TREATMENT.search(order["drug_name"]) for order in encounter.get("medications") or ()):
            return True
        if any(ON_TREATMENT.search(written)
               for written in ((encounter.get("note") or {}).get("note") or {}).values()
               if isinstance(written, str)):
            return True
    return any(AN_HIV_CONDITION.search(str(segment.get("specific_condition_name") or ""))
               for session in record.get("sessions") or ()
               for segment in session.get("segments") or ())


def the_hiv_unlisted(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                     record: Dict[str, Any]) -> int:
    """Take HIV off a problem list the patient's own record contradicts, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits.
        record: Their conversations.

    Returns:
        `1` where the list changed, `0` otherwise.
    """
    listed = patient.get("medical_conditions") or []
    kept = [condition for condition in listed if not AN_HIV_CONDITION.search(condition)]
    if len(kept) == len(listed):
        return 0
    if the_record_treats_hiv(encounters, record):
        return 0
    if not the_record_screened_for_hiv_and_found_nothing(encounters):
        return 0
    patient["medical_conditions"] = kept
    patient["baseline_comorbidity_burden"] = the_burden_of(kept)
    patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
    return 1


def the_borrowed_line_settled(patient: Dict[str, Any]) -> int:
    """Rewrite or clear one record's free text written for another, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    for field, instead in (A_LINE_FOR_ANOTHER_RECORD.get(patient["mrn_no"]) or {}).items():
        held = patient if field in THE_HEADER_HOLDS_IT else (patient.get("sociocultural") or {})
        if held.get(field) != instead:
            held[field] = instead
            changed += 1
    return changed


def the_premium_exemption_applied(patient: Dict[str, Any]) -> int:
    """Enrol a Ghanaian of seventy or more, whom the scheme enrols for nothing, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the insurance flag changed, `0` otherwise.
    """
    if patient.get("nationality") != WHERE_THE_OLD_ARE_ENROLLED:
        return 0
    if float(patient.get("age") or 0) < THE_SCHEME_ENROLS_THEM_FREE_FROM:
        return 0
    if patient.get("has_insurance"):
        return 0
    patient["has_insurance"] = True
    return 1


def the_minors_marriage_undone(patient: Dict[str, Any]) -> int:
    """Take a marriage off a record of somebody too young to hold one, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the status changed, `0` otherwise.
    """
    if float(patient.get("age") or 99) >= NOBODY_IS_MARRIED_UNDER:
        return 0
    if not A_MARRIAGE.search(str(patient.get("marital_status") or "")):
        return 0
    patient["marital_status"] = A_MINOR_IS
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's headers."""
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    # The rewritten lines are sexed afterwards rather than before, so a pronoun written by hand into
    # the table above is corrected by the patient's own sex instead of surviving it.
    counted = {
        "a line written for another record put right":
            sum(the_borrowed_line_settled(patient) for patient in patients),
        "a first visit unclaimed on a record that holds earlier ones":
            sum(the_first_visit_unclaimed(patient, seeds.get(patient["mrn_no"]) or {})
                for patient in patients),
        "an HIV the record screened for and did not find":
            sum(the_hiv_unlisted(patient, emr.get(patient["mrn_no"]) or [],
                                 seeds.get(patient["mrn_no"]) or {}) for patient in patients),
        "a stigma note sexed as the patient it is about":
            sum(the_stigma_sexed(patient) for patient in patients),
        "an occupation sexed as the patient whose work it is":
            sum(the_occupation_sexed(patient) for patient in patients),
        "an insurance the national scheme enrols them in for nothing":
            sum(the_premium_exemption_applied(patient) for patient in patients),
        "a marriage taken off a record too young to hold one":
            sum(the_minors_marriage_undone(patient) for patient in patients),
    }
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Let the header be written for this record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
