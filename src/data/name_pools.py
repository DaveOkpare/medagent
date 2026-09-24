"""
Extra given names and family names, for cohorts that have run out of distinct ones.

Twenty-two evaluation patients carry a name that a training patient already has, and twenty of
those are Rwandan, because the Rwandan vocabulary the corpus was built from holds six given
names and six family names per sex -- thirty-six combinations for sixty patients. A benchmark
whose patients share names with the training set invites exactly the confusion it is meant to
measure, so the vocabulary is widened here rather than the collisions being tolerated.

Every name below is a real, commonly used one in the culture it is filed under.
"""

from typing import Dict, List, Tuple

GivenNames = Dict[Tuple[str, str], List[str]]

# (nationality, sex) -> given names
EXTRA_GIVEN_NAMES: GivenNames = {
    ("Rwandan", "M"): ["Fidele", "Anaclet", "Vedaste", "Celestin", "Aloys", "Gervais", "Straton",
                       "Ildephonse", "Pascal", "Damascene", "Faustin", "Jean Claude", "Emery", "Placide"],
    ("Rwandan", "F"): ["Beatrice", "Esperance", "Vestine", "Donatille", "Consolee", "Alphonsine",
                       "Solange", "Uwase", "Umutoni", "Ingabire", "Mukantwari", "Nyiraneza",
                       "Jeanne", "Marie Claire"],
    ("Congolese (DRC)", "F"): ["Lusala", "Nsimba", "Mbombo", "Makaya", "Kalala", "Tshala"],
    ("Congolese (DRC)", "M"): ["Ilunga", "Mbuyi", "Kabongo", "Nkulu", "Tshibanda"],
    ("Cameroonian", "M"): ["Oumarou", "Boubakar", "Saidou", "Njoya", "Bakari"],
    ("Cameroonian", "F"): ["Aissatou", "Hadja", "Ngo Bell", "Fadimatou"],
}

# nationality -> family names
EXTRA_FAMILY_NAMES: Dict[str, List[str]] = {
    "Rwandan": ["Hakizimana", "Nshimiyimana", "Ndayisaba", "Mugisha", "Munyaneza", "Gasana",
                "Karangwa", "Mutabazi", "Byiringiro", "Nkurunziza", "Tuyishime", "Iradukunda",
                "Rwigema", "Ntirenganya"],
    "Congolese (DRC)": ["Kabeya", "Mutombo", "Lubaki", "Nzuzi", "Bakala"],
    "Cameroonian": ["Mballa", "Ngassa", "Fomba", "Tchoupo", "Njike"],
}


def candidate_names(nationality: str, sex: str) -> List[str]:
    """Full names available for a patient of this nationality and sex.

    Args:
        nationality: `PatientBiodata.nationality`.
        sex: `PatientBiodata.sex`.

    Returns:
        Given-name and family-name combinations, in a stable order. Empty when the culture has
        no extra vocabulary here, so the caller can leave the name alone rather than invent one.
    """
    given = EXTRA_GIVEN_NAMES.get((nationality, str(sex).upper()[:1]), [])
    family = EXTRA_FAMILY_NAMES.get(nationality, [])
    return [f"{first} {last}" for first in given for last in family]
