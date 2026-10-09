"""
Gives each patient a name that belongs to one people rather than two.

Forty-nine patients carry a given name from one people and a family name from another: Folake
Chukwu, a Yoruba first name on an Igbo surname; Wanjiru Kiptoo, Kikuyu on Kalenjin; Nafula Otieno,
Luhya on Luo. Nobody is named that way. The generator that drew them took the given name and the
family name from two independent pools keyed only by country, so a Nigerian patient could be given
either people's name for either half, and six of the forty-nine come from the catastrophe dispersal,
which draws names the same way.

The name follows the ethnicity the record already carries. Where the given name belongs to that
people the family name changes to match it, where the family name does, the given name changes, and
where neither does both do. Nothing else about the patient moves, and every mention of the name that
changed is rewritten with it -- in the patient, their visits, their conversations, their past session
summaries and the pilot export -- so no record is left half-renamed.

Only the peoples whose naming systems are distinct enough for a crossing to be a mistake are
checked: a Christian or Muslim given name like Grace or Ibrahim crosses every people in the region
and says nothing about whose family a patient married into.

Usage:
    python src/sampling/give_each_name_one_people.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
# The patient record, and every file that refers to a patient by name under their own number.
COHORT_FILES = {
    "train": ("patients.json", ("emr.json", "session_seeds.json")),
    "eval": ("patient_eval.json", ("emr_eval.json", "session_seeds_eval.json")),
}
SUMMARIES_FILE = "past_session_summaries.json"
PILOT_FILE = "eval_pilot_40_sessions.json"

# Given names, by people and by sex. Only peoples whose names do not cross are listed, because a
# name that crosses cannot say the patient's two names disagree.
THE_GIVEN_NAMES_OF: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "Igbo": {"M": ("Chukwuemeka", "Chidubem", "Nnamdi", "Uchenna", "Emeka", "Obinna", "Kelechi",
                   "Ikenna", "Ugochukwu", "Chinedu"),
             "F": ("Chiamaka", "Nkechi", "Adaeze", "Ifeoma", "Obiageli", "Ngozi", "Amara",
                   "Chinwe", "Nneka", "Chisom", "Oluchi", "Adanna")},
    "Yoruba": {"M": ("Ayodele", "Tunde", "Oladipo", "Adebayo", "Olumide", "Babatunde", "Olusegun",
                     "Segun", "Damilare", "Kehinde"),
               "F": ("Folake", "Temitope", "Yetunde", "Bukola", "Feyisayo", "Adeola", "Funmilayo",
                     "Omolara", "Bolanle", "Titilayo")},
    "Hausa": {"M": ("Usman", "Abubakar", "Sani", "Bashir", "Yakubu", "Shehu", "Idris", "Nasiru",
                    "Aliyu"),
              "F": ("Hadiza", "Maryam", "Aisha", "Zainab", "Fatima", "Amina", "Hauwa", "Binta",
                    "Halima", "Rukayya")},
    "Edo": {"M": ("Osaretin", "Efosa", "Nosa", "Ehis", "Osamuyi"),
            "F": ("Ivie", "Esosa", "Adesuwa", "Omorose", "Itohan")},
    "Ijaw": {"M": ("Tamunoemi", "Preye", "Doubra", "Perekeme", "Tombari"),
             "F": ("Ebiere", "Ayebatonye", "Tari", "Beke", "Oyinkepreye")},
    "Efik": {"M": ("Effiong", "Edet", "Nsikak", "Udo", "Ime"),
             "F": ("Arit", "Ekaette", "Affiong", "Iquo", "Nkoyo")},
    "Ibibio": {"M": ("Nsikak", "Udo", "Ime", "Okon", "Akpan"),
               "F": ("Arit", "Ekaette", "Nkoyo", "Enobong", "Idara")},
    "Urhobo": {"M": ("Oghenekaro", "Efe", "Omafume", "Oborevwori", "Edewor"),
               "F": ("Onome", "Oghenero", "Omoefe", "Ufuoma", "Erhuvwu")},
    "Tiv": {"M": ("Terungwa", "Aondona", "Kwaghkor", "Orseer", "Tersoo"),
            "F": ("Iveren", "Mbakaan", "Ngufan", "Doosuur", "Kwaghga")},
    "Kikuyu": {"M": ("Njoroge", "Kamau", "Kariuki", "Mwangi", "Githinji", "Macharia"),
               "F": ("Wanjiru", "Wambui", "Njeri", "Nyambura", "Muthoni", "Wairimu", "Wanjiku")},
    "Luo": {"M": ("Otieno", "Onyango", "Owino", "Odhiambo", "Ochieng", "Omondi"),
            "F": ("Achieng", "Akinyi", "Atieno", "Awino", "Adhiambo", "Anyango")},
    "Kalenjin": {"M": ("Kiptoo", "Kipchoge", "Kipkorir", "Kiprono", "Kibet", "Kipruto"),
                 "F": ("Chebet", "Cherono", "Jepkosgei", "Chelimo", "Jeptoo", "Chepkoech")},
    "Kamba": {"M": ("Mutuku", "Mutua", "Wambua", "Musyoka", "Kyalo", "Mbithi"),
              "F": ("Mueni", "Kavata", "Nduku", "Mwikali", "Syokau", "Mumbua")},
    "Luhya": {"M": ("Wafula", "Wanjala", "Wekesa", "Barasa", "Mukhwana", "Simiyu"),
              "F": ("Nafula", "Nasimiyu", "Namukuru", "Nanjala", "Nekesa", "Khamala")},
}
THE_FAMILY_NAMES_OF: Dict[str, Tuple[str, ...]] = {
    "Igbo": ("Chukwu", "Okonkwo", "Nwachukwu", "Eze", "Obiora", "Ibekwe", "Onyekwere", "Okafor",
             "Nwosu", "Okeke", "Anyanwu", "Nnaji", "Udeh", "Madu", "Onwuka"),
    "Yoruba": ("Adeyemi", "Balogun", "Afolabi", "Ogunleye", "Adewale", "Oyelaran", "Fashola",
               "Ogunbiyi", "Ajayi", "Adesina", "Olatunji", "Akintola", "Oyewole"),
    "Hausa": ("Abdullahi", "Garba", "Danjuma", "Lawal", "Bala", "Maikudi", "Sule", "Dikko", "Tanko"),
    "Edo": ("Osayande", "Igbinedion", "Edosomwan", "Oriakhi", "Ogbemudia", "Eweka", "Imasuen"),
    "Ijaw": ("Sokari", "Pepple", "Jumbo", "Diri", "Ebiwari", "Agbegha", "Opuogulaya"),
    "Efik": ("Ekpo", "Bassey", "Etim", "Ekanem", "Udoh", "Asuquo", "Effiong", "Eyo"),
    "Ibibio": ("Ekanem", "Etim", "Udoh", "Akpan", "Essien", "Umoh", "Nkanga"),
    "Urhobo": ("Okpako", "Mukoro", "Erhabor", "Ogodo", "Ubiebi", "Avwerosuo"),
    "Tiv": ("Akpenpuun", "Tyoakosu", "Gbakighir", "Iorhee", "Ahile", "Agbe", "Ityav"),
    "Kikuyu": ("Kamau", "Mwangi", "Kariuki", "Njuguna", "Gitau", "Maina", "Githinji", "Karanja",
               "Muriuki", "Wanjiku"),
    "Luo": ("Otieno", "Onyango", "Owino", "Odhiambo", "Ochieng", "Omondi", "Ouma", "Oloo", "Opiyo",
            "Okoth"),
    "Kalenjin": ("Kiptoo", "Kipchoge", "Kipkorir", "Kiprono", "Mutai", "Rotich", "Cheruiyot",
                 "Sang", "Koech"),
    "Kamba": ("Mutuku", "Mutua", "Wambua", "Musyoka", "Kyalo", "Muthama", "Mbithi", "Ndeti"),
    "Luhya": ("Wafula", "Wanjala", "Wekesa", "Barasa", "Mukhwana", "Simiyu", "Khaemba", "Were"),
}
IF_THE_RECORD_DOES_NOT_SAY_THE_SEX = "F"
A_WHOLE_WORD = r"\b{name}\b"


def _peoples_with_the_given_name(name: str, sex: str) -> Set[str]:
    """Every people whose men or women are given this name."""
    return set(people for people, by_sex in THE_GIVEN_NAMES_OF.items()
                     if name in by_sex.get(sex, ()) or name in by_sex.get("M" if sex == "F" else "F", ()))


def _peoples_with_the_family_name(name: str) -> Set[str]:
    """Every people whose families carry this name."""
    return set(people for people, names in THE_FAMILY_NAMES_OF.items() if name in names)


def _sex_of(patient: Dict[str, Any]) -> str:
    """Which pool a given name for this patient comes from."""
    sex = str(patient.get("sex") or "")
    return sex if sex in ("M", "F") else IF_THE_RECORD_DOES_NOT_SAY_THE_SEX


def the_name_that_belongs_to_one_people(patient: Dict[str, Any],
                                        taken: Set[str]) -> Optional[Tuple[str, str]]:
    """The given and family name this patient should carry, where the two they have disagree.

    Args:
        patient: The patient, read for their name, sex and ethnicity.
        taken: Every full name the corpus already uses, so a rename does not collide.

    Returns:
        The name, as given and family, or `None` where the two already agree.
    """
    parts = str(patient.get("name") or "").split()
    if len(parts) < 2:
        return None
    given, family = parts[0], parts[-1]
    sex = _sex_of(patient)
    of_given = _peoples_with_the_given_name(given, sex)
    of_family = _peoples_with_the_family_name(family)
    if not of_given or not of_family or of_given & of_family:
        return None
    ethnicity = str((patient.get("sociocultural") or {}).get("ethnicity") or "")
    if ethnicity in of_given:
        return given, _drawn(THE_FAMILY_NAMES_OF[ethnicity], patient, taken, given, family)
    if ethnicity in of_family:
        return _drawn(THE_GIVEN_NAMES_OF[ethnicity][sex], patient, taken, family, given), family
    if ethnicity in THE_GIVEN_NAMES_OF:
        wanted_given = _drawn(THE_GIVEN_NAMES_OF[ethnicity][sex], patient, taken, family, given)
        return wanted_given, _drawn(THE_FAMILY_NAMES_OF[ethnicity], patient, taken, wanted_given, family)
    return given, _drawn(THE_FAMILY_NAMES_OF[sorted(of_given)[0]], patient, taken, given, family)


def _drawn(pool: Tuple[str, ...], patient: Dict[str, Any], taken: Set[str],
           beside: str, instead_of: str) -> str:
    """One name from a people's pool, chosen by the patient's own number so it never varies.

    Args:
        pool: The names of that people.
        patient: The patient, whose record number chooses which.
        taken: Every full name the corpus already uses.
        beside: The other half of the name, which decides whether the pair is already taken.
        instead_of: The name being replaced, which the pool must not hand back.

    Returns:
        The name drawn.
    """
    start = int(re.sub(r"\D", "", str(patient.get("mrn_no") or "0")) or 0)
    for step in range(len(pool)):
        candidate = pool[(start + step) % len(pool)]
        if candidate == instead_of:
            continue
        if f"{beside} {candidate}" not in taken and f"{candidate} {beside}" not in taken:
            return candidate
    return pool[start % len(pool)]


def with_these_words_changed(payload: Any, changes: Dict[str, str]) -> Any:
    """One record with every mention of a changed word or phrase rewritten, everywhere inside it.

    A name is the usual case, and a street line is another: both identify the patient and both are
    repeated in the prose, so both have to move together with the field they came from.

    Args:
        payload: Any part of a record -- a string, a list or a mapping.
        changes: Each old word or phrase and what replaces it.

    Returns:
        The same shape, with the words rewritten.
    """
    if isinstance(payload, str):
        for was, now in changes.items():
            payload = re.sub(A_WHOLE_WORD.format(name=re.escape(was)), now, payload)
        return payload
    if isinstance(payload, list):
        return [with_these_words_changed(item, changes) for item in payload]
    if isinstance(payload, dict):
        return {key: with_these_words_changed(value, changes) for key, value in payload.items()}
    return payload


def renames_for(patient: Dict[str, Any], taken: Set[str]) -> Dict[str, str]:
    """Which halves of a patient's name have to change, and to what.

    The name chosen is added to `taken`, so two patients renamed in one sweep cannot be given the
    same name as each other.

    Args:
        patient: The patient.
        taken: Every full name the corpus already uses.

    Returns:
        Each old name and its replacement, empty where the name already belongs to one people.
    """
    wanted = the_name_that_belongs_to_one_people(patient, taken)
    if wanted is None:
        return {}
    taken.add(" ".join(wanted))
    parts = str(patient.get("name") or "").split()
    return {was: now for was, now in zip((parts[0], parts[-1]), wanted) if was != now}


def every_name_in_the_corpus() -> Set[str]:
    """Every full name the corpus uses, which a rename has to stay clear of."""
    return {str(person.get("name") or "")
            for patients_file, _ in COHORT_FILES.values()
            for person in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}


def _cohort(cohort: str, taken: Set[str], dry_run: bool) -> Dict[str, int]:
    """Give one cohort's crossed names a single people."""
    patients_file, record_files = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    records = {name: json.loads((DATA_DIR / name).read_text(encoding="utf-8")) for name in record_files}
    summaries = json.loads((DATA_DIR / SUMMARIES_FILE).read_text(encoding="utf-8"))
    pilot = json.loads((DATA_DIR / PILOT_FILE).read_text(encoding="utf-8"))
    renamed = 0
    for index, patient in enumerate(patients):
        renames = renames_for(patient, taken)
        if not renames:
            continue
        mrn = patient["mrn_no"]
        patients[index] = with_these_words_changed(patient, renames)
        for name, store in records.items():
            if mrn in store:
                store[mrn] = with_these_words_changed(store[mrn], renames)
        if mrn in summaries:
            summaries[mrn] = with_these_words_changed(summaries[mrn], renames)
        for position, session in enumerate(pilot):
            if session.get("mrn_no") == mrn:
                pilot[position] = with_these_words_changed(session, renames)
        renamed += 1
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        for name, store in records.items():
            write(DATA_DIR / name, store)
        write(DATA_DIR / SUMMARIES_FILE, summaries)
        write(DATA_DIR / PILOT_FILE, pilot)
    return {"patients renamed": renamed}


def main() -> None:
    """Let every patient's name belong to one people."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    taken = every_name_in_the_corpus()
    print(json.dumps({cohort: _cohort(cohort, taken, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
