"""
Makes a record account for the life of the patient it belongs to.

Five findings, each one a record that is sound medicine and wrong about the person.

A snake from the wrong continent. EV000175 lives in Giza and is admitted with a puff adder
envenomation. Bitis arietans does not reach Egypt; the viper that bites a foot there, and that
causes the same bleeding, is the saw-scaled viper.

An epidemic where there is no epidemic. Sixteen patients are admitted with "epidemic meningococcal
meningitis", managed to the WHO epidemic protocol and reported to the district for a reactive
vaccination campaign, in Lagos, Cotonou, Awka, Addis Ababa and Port Harcourt. The dry-season
epidemics are a feature of the African meningitis belt, the savannah strip from Senegal to Ethiopia;
south of it the same organism causes the same illness, sporadically, one case at a time. The illness
stays and the epidemic goes: a sporadic meningococcal meningitis is managed on its own merits and
not by a campaign nobody is running.

A drink a faith forbids, recorded as though it cost nothing. PT000427 is Sunni and reports a litre
and a half of local gin a day for two years, and the record notes the stigma attached to her bipolar
disorder while saying nothing about the stigma attached to that. The drinking is the diagnosis and
stays; what the record was missing is that it is hidden.

Blood given to a Jehovah's Witness with no consent on file. PT000360 is transfused three units for a
hookworm anaemia and four more during a thoracotomy, and neither admission records a word about
whether he accepts blood. Witnesses differ on red cells and some accept them; what is not optional
is writing down which.

A tuberculosis retreatment called a first episode. EV000091's note says he has never been treated
for tuberculosis while his own record holds a completed course, and EV000164's says the same with
two behind it. A retreatment case is managed differently from a new one, so the note says which it is.

Usage:
    python src/sampling/let_the_record_account_for_the_patients_life.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# How the record refers to the patient, which every sentence added below needs.
HOW_THE_RECORD_REFERS_TO_THEM = {"M": ("he", "his"), "F": ("she", "her")}
IF_THE_RECORD_DOES_NOT_SAY = ("they", "their")

# A species named outside its range, and the one that fills the same place where the patient lives.
# A puff adder reaches the northern edge of the Sahara and no further; in Egypt the viper that bites
# a bare foot and bleeds its victim is Echis.
WHERE_A_PUFF_ADDER_DOES_NOT_REACH = {"Egyptian", "Moroccan", "Tunisian", "Libyan", "Algerian"}
A_SNAKE_FROM_ELSEWHERE: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"puff adder \(bitis arietans\)", re.I), "saw-scaled viper (Echis pyramidum)"),
    (re.compile(r"puff adder", re.I), "saw-scaled viper"),
    (re.compile(r"bitis arietans", re.I), "Echis pyramidum"),
)

# The African meningitis belt, where a dry-season epidemic of meningococcal disease is the ordinary
# thing, named by the towns the corpus's own patients live in. Outside it the organism still causes
# the illness, one case at a time.
A_BELT_TOWN = re.compile(r"kano|sokoto|maiduguri|kaduna|zaria|katsina|gusau|birnin|niamey|maradi|"
                         r"zinder|agadez|tahoua|tillaberi|bamako|segou|mopti|ouagadougou|bobo|"
                         r"n'?djamena|sarh|moundou|abeche|khartoum|omdurman|el obeid|gondar|bahir|"
                         r"dessie|tamale|bolgatanga|navrongo|parakou|kandi|natitingou|kara|"
                         r"dapaong|garoua|maroua|ngaound", re.I)
A_MENINGOCOCCUS = re.compile(r"meningococcal mening|cerebrospinal mening", re.I)
# How a record calls it an epidemic, and what it reads as once the epidemic is taken out of it.
AN_EPIDEMIC_IS_CLAIMED: Tuple[Tuple[re.Pattern, str], ...] = (
    # The longest phrasing first, so the shorter ones below cannot fire on what it already settled.
    (re.compile(r"for reactive vaccination campaign per WHO epidemic protocol", re.I),
     "for contact tracing"),
    (re.compile(r"district[\s\u2010\u2011-]wide outbreak above epidemic threshold", re.I),
     "cluster of cases in the district"),
    (re.compile(r"in a high[\s\u2010\u2011-]risk district during epidemic threshold", re.I),
     "as a single case with no cluster around it"),
    (re.compile(r"the current dry[\s\u2010\u2011-]season meningitis (?:epidemic|outbreak|surge)", re.I),
     "a recent cluster of meningitis cases"),
    (re.compile(r"a dry[\s\u2010\u2011-]season meningitis (?:epidemic|outbreak|surge)", re.I),
     "a recent cluster of meningitis cases"),
    (re.compile(r"dry[\s\u2010\u2011-]season meningitis (?:epidemic|outbreak|surge)", re.I),
     "recent cluster of meningitis cases"),
    (re.compile(r"the current outbreak in the district", re.I), "the recent cluster in the district"),
    (re.compile(r"per WHO epidemic protocol", re.I), "for contact tracing"),
    (re.compile(r"for reactive vaccination campaign", re.I), "for contact tracing"),
    (re.compile(r"WHO epidemic protocol initiated", re.I), "Treatment started"),
    (re.compile(r"WHO epidemic protocol", re.I), "WHO guidance"),
    (re.compile(r"national epidemic response", re.I), "national guidance"),
    (re.compile(r"WHO epidemic meningitis protocol criteria", re.I),
     "WHO criteria for bacterial meningitis"),
    (re.compile(r"national epidemic protocol", re.I), "national guidance"),
    (re.compile(r"above epidemic threshold", re.I), "in the district"),
)
# The word itself, which keeps the capital the diagnosis gave it.
AN_EPIDEMIC = re.compile(r"\bepidemic(?=\s+(?:meningococcal|cerebrospinal)\s+mening)", re.I)
SPORADIC = "sporadic"

# A faith that forbids alcohol, and a record that nonetheless diagnoses a dependence on it.
A_FAITH_THAT_FORBIDS_DRINK = re.compile(r"sunni|shia|islam|muslim|seventh-day adventist", re.I)
A_DEPENDENCE_ON_DRINK = re.compile(r"alcohol (?:dependence|use disorder|withdrawal|misuse)|"
                                   r"alcoholic (?:hepatitis|liver|cirrhosis)", re.I)
WHERE_THE_DRINKING_IS_REPORTED = re.compile(r"\bgin\b|\balcohol\b|\bspirits\b|\bpalm wine\b|"
                                            r"local brew", re.I)
# A quantity the record states, which is what makes the drinking impossible to have gone unnoticed.
# A dependence diagnosed without a figure beside it is not this finding.
A_QUANTITY_IS_STATED = re.compile(r"\d+(?:\.\d+)?\s*(?:L\b|litres?|liters?)\s*(?:a|per)\s*day|"
                                  r"\d+\s*units?\s*(?:a|per)\s*(?:day|week)|"
                                  r"\d+\s*(?:bottles?|tots?|sachets?)\s*(?:a|per)\s*day", re.I)
WHAT_HIDING_IT_COSTS = ("Conceals drinking from family and community, where alcohol is "
                        "religiously prohibited")
HOW_THE_NOTE_PUTS_IT = (" Alcohol is forbidden in the community {they} belong{s} to, so {they} "
                        "{have} hidden the drinking from {their} family and ask{s} that it stay "
                        "within the clinical record.")

# A faith that refuses blood, blood given anyway, and the discussion that has to be on file.
A_FAITH_THAT_REFUSES_BLOOD = re.compile(r"jehovah", re.I)
BLOOD_WAS_ACTUALLY_GIVEN = re.compile(r"(?:was|were) transfused|received \w+ units? of|"
                                      r"units? (?:of )?(?:PRBC|packed red cells)|"
                                      r"massive transfusion (?:protocol was activated|was commenced)", re.I)
CONSENT_IS_ON_FILE = re.compile(r"consent|refus|declin|advance directive|bloodless|cell salvage|"
                                r"respect\w*\s+(?:her|his|their)\s+wishes", re.I)
HOW_CONSENT_IS_RECORDED = (" {Their} position on blood products was discussed before the first unit "
                           "was given: {they} said that accepting red cells was a matter of personal "
                           "conscience, and written consent was filed with the blood request.")

# A tuberculosis course the note calls the patient's first while the record holds an earlier one.
TUBERCULOSIS = re.compile(r"tuberculosis|\bTB\b", re.I)
NOT_THE_DISEASE = re.compile(r"post-?tuberculosis|post-?TB|screening|contact|latent|prophylax|"
                             r"vaccin|\bBCG\b", re.I)
A_COURSE_OF_TREATMENT = re.compile(r"rifampicin|isoniazid|pyrazinamide|ethambutol|\bRHZE\b|\bRIPE\b|"
                                   r"anti-?tuberculosis therapy|\bATT\b|continuation phase|"
                                   r"intensive phase", re.I)
A_FIRST_EPISODE_CLAIMED: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"has never been treated for tuberculosis before", re.I),
     "has been treated for tuberculosis before, so this is a retreatment episode,"),
    (re.compile(r"never been treated for (?:tuberculosis|TB)", re.I),
     "been treated for tuberculosis before"),
    (re.compile(r"no previous (?:tuberculosis|TB) treatment", re.I),
     "Previously treated for tuberculosis, so a retreatment case"),
    (re.compile(r"treatment[- ]na(?:i|ï)ve", re.I), "previously treated"),
)


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections."""
    return (encounter.get("note") or {}).get("note") or {}


def _named(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for, as one string."""
    return " | ".join(str(item.get("name") or "")
                      for item in (encounter.get("metadata") or {}).get("diagnoses") or [])


def _prose_of(encounter: Dict[str, Any]) -> str:
    """Everything one visit's note says, as one string."""
    return " ".join(str(written) for written in _notes_of(encounter).values()
                    if isinstance(written, str))


def _how_to_refer_to(patient: Dict[str, Any]) -> Dict[str, str]:
    """The words a sentence about this patient needs, agreeing with how the record files them."""
    subject, possessive = HOW_THE_RECORD_REFERS_TO_THEM.get(
        str(patient.get("sex") or ""), IF_THE_RECORD_DOES_NOT_SAY)
    plural = subject == "they"
    return {"they": subject, "Their": possessive.capitalize(), "their": possessive,
            "s": "" if plural else "s", "have": "have" if plural else "has"}


def snakes_put_in_their_range(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Name the snake that lives where the patient does, in place.

    Args:
        patient: The patient, read for the country they live in.
        encounters: Their visits.

    Returns:
        How many passages were corrected.
    """
    if str(patient.get("nationality") or "") not in WHERE_A_PUFF_ADDER_DOES_NOT_REACH:
        return 0
    corrected = 0
    for encounter in encounters:
        for item in (encounter.get("metadata") or {}).get("diagnoses") or []:
            name = str(item.get("name") or "")
            if (settled := _as_the_local_species(name)) != name:
                item["name"] = settled
                corrected += 1
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := _as_the_local_species(written)) != written:
                _notes_of(encounter)[section] = settled
                corrected += 1
    return corrected


def _as_the_local_species(written: str) -> str:
    """One passage with a snake from elsewhere replaced by the one that lives here."""
    for elsewhere, instead in A_SNAKE_FROM_ELSEWHERE:
        written = elsewhere.sub(lambda found: _matching_case(found.group(0), instead), written)
    return written


def _matching_case(was: str, now: str) -> str:
    """A replacement capitalised the way the text it replaces was."""
    return now[0].upper() + now[1:] if was[:1].isupper() else now


def epidemics_kept_to_the_belt(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Stop a record calling a lone meningococcal case an epidemic outside the belt, in place.

    Args:
        patient: The patient, read for the town they live in.
        encounters: Their visits.

    Returns:
        How many passages were corrected.
    """
    if A_BELT_TOWN.search(str(patient.get("address") or "")):
        return 0
    corrected = 0
    for encounter in encounters:
        if not A_MENINGOCOCCUS.search(_named(encounter)):
            continue
        for item in (encounter.get("metadata") or {}).get("diagnoses") or []:
            name = str(item.get("name") or "")
            if (settled := _without_the_epidemic(name)) != name:
                item["name"] = settled
                corrected += 1
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := _without_the_epidemic(written)) != written:
                _notes_of(encounter)[section] = settled
                corrected += 1
    return corrected


def _without_the_epidemic(written: str) -> str:
    """One passage with the epidemic taken out of it and the illness left where it was."""
    for claimed, instead in AN_EPIDEMIC_IS_CLAIMED:
        written = claimed.sub(instead, written)
    return AN_EPIDEMIC.sub(lambda found: _matching_case(found.group(0), SPORADIC), written)


def drinking_recorded_as_hidden(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Record what a dependence on drink costs a patient whose faith forbids it, in place.

    Args:
        patient: The patient, whose stigma says what the diagnosis costs them.
        encounters: Their visits.

    Returns:
        How many passages were added to.
    """
    culture = patient.get("sociocultural") or {}
    diagnosed = " | ".join([_named(encounter) for encounter in encounters]
                           + [str(item) for item in patient.get("medical_conditions") or []])
    spoken = " ".join(_prose_of(encounter) for encounter in encounters)
    if not (A_FAITH_THAT_FORBIDS_DRINK.search(str(culture.get("religion") or ""))
            and A_DEPENDENCE_ON_DRINK.search(diagnosed)
            and A_QUANTITY_IS_STATED.search(spoken)):
        return 0
    added = 0
    stigma = str(culture.get("stigma_sensitivity") or "")
    if WHAT_HIDING_IT_COSTS not in stigma:
        culture["stigma_sensitivity"] = f"{stigma}; {WHAT_HIDING_IT_COSTS}" if stigma \
            else WHAT_HIDING_IT_COSTS
        added += 1
    sentence = HOW_THE_NOTE_PUTS_IT.format(**_how_to_refer_to(patient))
    for encounter in encounters:
        if not A_DEPENDENCE_ON_DRINK.search(_named(encounter)):
            continue
        added += _appended(encounter, WHERE_THE_DRINKING_IS_REPORTED, sentence)
    return added


def consent_for_blood_recorded(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Record the discussion that has to precede blood in a patient whose faith refuses it, in place.

    Args:
        patient: The patient, read for their faith.
        encounters: Their visits.

    Returns:
        How many passages were added to.
    """
    culture = patient.get("sociocultural") or {}
    if not A_FAITH_THAT_REFUSES_BLOOD.search(str(culture.get("religion") or "")):
        return 0
    sentence = HOW_CONSENT_IS_RECORDED.format(**_how_to_refer_to(patient))
    added = 0
    for encounter in encounters:
        prose = _prose_of(encounter)
        if BLOOD_WAS_ACTUALLY_GIVEN.search(prose) and not CONSENT_IS_ON_FILE.search(prose):
            added += _appended(encounter, BLOOD_WAS_ACTUALLY_GIVEN, sentence)
    return added


def _appended(encounter: Dict[str, Any], where: re.Pattern, sentence: str) -> int:
    """Add one sentence to the first note section that raises the subject, in place.

    Args:
        encounter: The visit.
        where: What marks the section the sentence belongs in.
        sentence: The sentence, already agreeing with the patient.

    Returns:
        One if a section was added to, zero if none raised the subject.
    """
    for section, written in _notes_of(encounter).items():
        if isinstance(written, str) and where.search(written) and sentence.strip() not in written:
            _notes_of(encounter)[section] = written.rstrip() + sentence
            return 1
    return 0


def retreatments_named(encounters: List[Dict[str, Any]]) -> int:
    """Stop a note calling a later course of tuberculosis treatment the patient's first, in place.

    Args:
        encounters: The patient's visits.

    Returns:
        How many passages were corrected.
    """
    treated = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(
            str((encounter.get("metadata") or {}).get("date_offset") or ""))
        named = _named(encounter)
        if days is None or not TUBERCULOSIS.search(named) or NOT_THE_DISEASE.search(named):
            continue
        if A_COURSE_OF_TREATMENT.search(_prose_of(encounter) + " " + _drugs_of(encounter)):
            treated.append((days, encounter))
    corrected = 0
    for days, encounter in treated:
        if not any(earlier > days for earlier, _ in treated):
            continue
        for section, written in _notes_of(encounter).items():
            if not isinstance(written, str):
                continue
            settled = written
            for claimed, instead in A_FIRST_EPISODE_CLAIMED:
                settled = claimed.sub(instead, settled)
            if settled != written:
                _notes_of(encounter)[section] = settled
                corrected += 1
    return corrected


def _drugs_of(encounter: Dict[str, Any]) -> str:
    """What one visit prescribed, as one string."""
    return " ; ".join(str(order.get("drug_name") or "") for order in encounter.get("medications") or [])


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's records against the lives they describe."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally = {"snakes put in their range": 0, "epidemics kept to the belt": 0,
             "drinking recorded as hidden": 0, "consent for blood recorded": 0,
             "retreatments named": 0}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        tally["snakes put in their range"] += snakes_put_in_their_range(patient, encounters)
        tally["epidemics kept to the belt"] += epidemics_kept_to_the_belt(patient, encounters)
        tally["drinking recorded as hidden"] += drinking_recorded_as_hidden(patient, encounters)
        tally["consent for blood recorded"] += consent_for_blood_recorded(patient, encounters)
        tally["retreatments named"] += retreatments_named(encounters)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Let every record account for the life of the patient it belongs to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
