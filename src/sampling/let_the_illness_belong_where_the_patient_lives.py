"""
Stops a record placing an outbreak where the illness does not break out.

An illness named is one thing; an outbreak named is a claim about the place. Twenty-two
conversations put a meningococcal cluster or a meningitis-belt epidemic on patients whose people
live nowhere near the belt -- Igbo and Yoruba in southern Nigeria, Fon on the Beninese coast, Beti
in the Cameroonian forest, Akan in the Ghanaian forest, Baganda in central Uganda. The belt is a
band of dry savannah running Senegal to Ethiopia, and what makes it a belt is the dust and the
crowding in the dry season. Meningococcal meningitis happens sporadically everywhere, so the
illness stays and the epidemic goes -- which is what the corpus already says elsewhere, eighteen
times, in the words "sporadic (non-epidemic) meningitis".

Seven of the same claims are on Hausa, Fulani, Tiv, Amhara and Oromo patients, and those are
right: northern Nigeria and the Ethiopian highlands are the belt's two ends.

Two of the twenty-two were wrong, and this pass is where that shows. Ousman and Ngarta are
Chadian, and Chad is one of the belt's worst-hit countries -- but the list of belt peoples above is
read against a patient's ethnicity, and both are Toubou, who were not on it. Their charts record
the epidemic in detail and consistently: the admission note says "during the dry-season meningitis
epidemic", one of them that several neighbours report the same symptoms, the assessment reads
"severe epidemic meningococcal meningitis", the plan is the WHO epidemic protocol with a reactive
vaccination campaign, the visit's own linked condition still names the belt epidemic, and the
segment carries `get_outbreak_alert` among its mandatory tools. Against nine assertions the renamed
topic was the only one, and theirs are the only two visits in either cohort whose diagnosis names
an epidemic meningitis -- so nothing in the corpus was asking for the illness to be moved. The
Toubou join the list, beside the Tuareg of the belt's western dust, and the two topics are restored.

One conversation has a Moroccan woman asking about a yellow fever outbreak. There is no yellow
fever in Morocco and never has been -- what a Moroccan actually asks about yellow fever is the
certificate she needs before flying somewhere that has it, so that is what she is asking.

Checked and left alone, because the facts do not support the complaint. Scombroid poisoning in
Kano reads as wrong for a city a thousand kilometres from the sea, but the vehicle is smoked and
dried marine fish traded inland across West Africa and histamine survives the smoking. Cassava
poisoning in a town reads as wrong for the same sort of reason and is not: bitter cassava is a
staple in Freetown and Moshi alike, and flour sold short of its soaking is how the poisoning
happens. And every mention of malaria in a North African record is a clinician excluding it --
"no evidence of malaria", "rapid diagnostic test to exclude co-infection" -- which is correct
practice in a febrile patient anywhere.

Usage:
    python src/sampling/let_the_illness_belong_where_the_patient_lives.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The peoples of the meningitis belt: the Sahel and the dry savannah below it, from the Senegalese
# coast to the Ethiopian highlands. Being on this list is what makes a seasonal epidemic ordinary.
THE_BELT_IS_HOME_TO = re.compile(
    r"hausa|fulani|peul|kanuri|nupe|tiv|\bidoma\b|amhara|oromo|tigray|tigrinya|somali|afar|nuer|"
    r"dinka|shilluk|beja|nubian|bambara|bamana|malinke|mandinka|mossi|songhai|tuareg|zarma|"
    r"djerma|wolof|serer|toucouleur|sarakole|soninke|gourmantche|bissa|senufo|lobi|dagomba|"
    r"mamprusi|kusasi|frafra|acholi|lango|karamojong|turkana|pokot|sara|kanembu|massa|gbaya|"
    # The Toubou of northern Chad and the Nigerien Sahara, pastoralists either side of the belt's
    # eastern dust the way the Tuareg are of its western. Chad is one of the belt's worst-hit
    # countries and every Chadian people in this corpus lives in it; leaving them off this list
    # took an epidemic off two charts that recorded one in detail.
    r"toubou|teda\b|\bdaza\b|"
    r"banda|zande", re.I)
A_MENINGITIS_THAT_CLUSTERS = re.compile(
    r"(?:meningococcal|cerebrospinal)\s+meningitis(?:\s+(?:outbreak|epidemic|cluster))?"
    r"(?:\s*\((?:meningitis[\s‐‑-]?belt\s+)?(?:outbreak|epidemic|cluster)\))?", re.I)
A_CLAIM_OF_SPREAD = re.compile(r"outbreak|epidemic|cluster|meningitis[\s‐‑-]?belt", re.I)
# What the corpus itself calls this illness where it does not come in waves.
AS_IT_HAPPENS_ELSEWHERE = "Sporadic (non-epidemic) meningitis"
# What it calls the illness where it does, which this pass took off two charts that record one.
AS_IT_HAPPENS_IN_THE_BELT = "Meningococcal meningitis (meningitis-belt epidemic)"
# The two conversations this pass renamed although their people live in the belt, as
# (patient, session, segment). Their charts are the evidence: the only two visits in either
# cohort whose diagnosis names an epidemic meningitis are theirs.
AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL = (("EV000281", "S-005", "SEG-01"),
                                         ("EV000374", "S-001", "SEG-01"))
ILLNESSES_RESTORED_TO_A_BELT_PEOPLE = 2

# A country with no transmission of a disease, and what its people actually ask about it.
NO_YELLOW_FEVER = {"Moroccan", "Egyptian", "Tunisian", "Algerian", "Libyan", "Tanzanian",
                   "Zambian", "Zimbabwean", "Malawian", "Mozambican", "Rwandan", "Burundian",
                   "Somali", "Eritrean", "Djiboutian", "Botswanan", "Namibian", "Basotho",
                   "South African", "Swazi", "Mauritian", "Seychellois"}
A_YELLOW_FEVER_OUTBREAK = re.compile(r"yellow fever\s*(?:outbreak|epidemic|cluster)", re.I)
BEFORE_THEY_TRAVEL = "Yellow fever vaccination certificate before travel"


def the_people_of(patient: Dict[str, Any]) -> str:
    """Which people a patient belongs to, as the record names them."""
    return str((patient.get("sociocultural") or {}).get("ethnicity") or "")


def lives_in_the_belt(patient: Dict[str, Any]) -> bool:
    """Whether a seasonal meningitis epidemic is an ordinary thing where this patient lives.

    Args:
        patient: The patient, read for their people.

    Returns:
        Whether their people live in the meningitis belt.
    """
    return bool(THE_BELT_IS_HOME_TO.search(the_people_of(patient)))


def as_it_belongs(named: str, patient: Dict[str, Any]) -> Optional[str]:
    """What a topic should be called where the illness does not break out as it claims.

    Args:
        named: The topic as the conversation names it.
        patient: The patient, read for where they live.

    Returns:
        The topic's own name, or `None` where it already belongs.
    """
    if (A_MENINGITIS_THAT_CLUSTERS.search(named) and A_CLAIM_OF_SPREAD.search(named)
            and not lives_in_the_belt(patient)):
        return AS_IT_HAPPENS_ELSEWHERE
    if (A_YELLOW_FEVER_OUTBREAK.search(named)
            and str(patient.get("nationality") or "") in NO_YELLOW_FEVER):
        return BEFORE_THEY_TRAVEL
    return None


def the_epidemic_this_pass_took_away(patient: Dict[str, Any], session: Dict[str, Any],
                                     segment: Dict[str, Any]) -> Optional[str]:
    """The epidemic to give one conversation back, where this pass took it off a belt people.

    Args:
        patient: The patient, read for the record they belong to.
        session: The sitting.
        segment: The conversation.

    Returns:
        The illness as it happens in the belt, or `None` where this is not one of them.
    """
    named = str(segment.get("specific_condition_name") or "")
    if named != AS_IT_HAPPENS_ELSEWHERE or not lives_in_the_belt(patient):
        return None
    reading = (patient["mrn_no"], session.get("session_id"), segment.get("segment_id"))
    return AS_IT_HAPPENS_IN_THE_BELT if reading in AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL else None


def renamed(segment: Dict[str, Any], instead: str) -> None:
    """Give one conversation another illness, in its fields and in its brief, in place.

    Args:
        segment: The conversation, corrected in place.
        instead: The illness it is about.
    """
    named = str(segment.get("specific_condition_name") or "")
    segment["specific_condition_name"] = instead
    if isinstance(segment.get("details"), str):
        segment["details"] = segment["details"].replace(named, instead)


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Put every conversation on one record to an illness that belongs there, in place.

    Args:
        patient: The patient, read for where they live.
        record: Their conversations, corrected in place.

    Returns:
        How many conversations were corrected.
    """
    corrected = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            named = str(segment.get("specific_condition_name") or "")
            instead = (as_it_belongs(named, patient) if named else None) or \
                the_epidemic_this_pass_took_away(patient, session, segment)
            if instead is None or instead == named:
                continue
            renamed(segment, instead)
            corrected += 1
    return corrected


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's illnesses belong where its patients live."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    corrected = sum(settled(patient, seeds.get(patient["mrn_no"]) or {})
                    for patient in patients)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"conversations put where they belong": corrected}


def main() -> None:
    """Let every illness belong where the patient it is written for lives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
