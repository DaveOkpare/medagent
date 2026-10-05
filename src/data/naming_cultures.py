"""
The people a name places someone among, for the countries whose naming is distinctive enough to say.

A name is not a guess about someone. In these naming cultures a given name or a family name belongs
to one people, and a reader of the record knows it on sight: Nnamdi and Okonkwo are Igbo, Wanjiru and
Njoroge are Kikuyu, Kwame and Boateng are Akan. Where a record's ethnicity field disagrees with the
name the patient carries, it is the field that was drawn independently.

Only names this is true of are listed. A name shared across peoples is left out rather than guessed
at, and so is every name that travels with a faith rather than a people -- Musa, Yusuf, Aisha and
Zainab are carried by Hausa, Yoruba and Nupe Muslims alike, and reading one as northern would place
half the Muslims in the country in the wrong ethnic group. A name this table cannot place says
nothing, which is the correct answer for most names.
"""

from typing import Dict, FrozenSet, Optional, Tuple

# people -> every name of theirs this corpus uses, given names and family names together, lower-cased
NAMES_OF_A_PEOPLE: Dict[str, Tuple[str, ...]] = {
    "Igbo": ("adaeze", "adaobi", "adaugo", "amadi", "anozie", "anyanwu", "chiamaka", "chibuzor",
             "chidi", "chidinma", "chidubem", "chika", "chinedu", "chioma", "chukwu", "chukwudi",
             "chukwuemeka", "chukwuka", "chukwuma", "dike", "duru", "ejiofor", "eke", "emeka", "eze",
             "ibekwe", "ifeanyi", "ifeoma", "ifeyinwa", "ijeoma", "ikechukwu", "ikenna", "ilo",
             "iweka", "iwuchukwu", "kelechi", "ngozi", "nkechi", "nnaji", "nnamani", "nnamdi",
             "nnoli", "nwachukwu", "nwafor", "nwankwo", "nweke", "nwosu", "obasi", "obi", "obinna",
             "obiora", "ofor", "ogbonna", "ogechi", "okafor", "okeke", "okezie", "okonjo",
             "okonkwo", "okorie", "okoro", "okoye", "okwuosa", "onyekwere", "onyinye", "uche",
             "umeadi", "umeh", "uzo", "uzoma"),
    "Yoruba": ("adebisi", "adegbite", "adeleke", "adeoye", "aderibigbe", "adewale", "adeyanju",
               "adeyemi", "adeyinka", "adisa", "afolabi", "afolayan", "aina", "ajayi", "alabi",
               "alade", "ayodele", "ayomide", "balogun", "bamgbose", "bukola", "damilare",
               "damilola", "fashanu", "fashina", "fashola", "femi", "feyisayo", "folake",
               "funmilayo", "iyanuoluwa", "kayode", "morenike", "ogunjobi", "ogunleye", "ojo",
               "oladipo", "osho", "owolabi", "segun", "temitope", "tobi", "tomiwa", "tunde",
               "yetunde"),
    "Efik": ("akpan", "bassey", "effiong", "ekanem", "ekpo", "etim", "etuk", "inyang", "okon"),
    "Ijaw": ("amachree", "briggs", "ebiere"),
    "Tiv": ("ityavyar", "terungwa"),
    "Edo": ("ighodaro", "osayande"),
    "Luo": ("achieng", "adhiambo", "atieno", "awino", "omondi", "onyango", "otieno"),
    "Kikuyu": ("kamau", "kariuki", "kimani", "maina", "muthoni", "mwangi", "njeri", "njoroge",
               "njuguna", "nyambura", "wairimu", "wambui", "wangari", "wanjiku", "wanjiru"),
    "Kalenjin": ("chebet", "chepkoech", "kiplangat", "kiptoo"),
    "Kamba": ("kilonzo", "mueni", "muthama", "mutiso", "mutua", "mutuku"),
    "Luhya": ("nafula", "wafula", "wanjala", "wekesa"),
    "Akan": ("abena", "addo", "adjoa", "adwoa", "akosua", "akua", "ama", "amankwah", "amoah",
             "antwi", "appiah", "asamoah", "asante", "asare", "boadi", "boakye", "boateng", "danso",
             "darko", "efua", "frimpong", "kofi", "kojo", "kwabena", "kwaku", "kwame", "kwesi",
             "mensah", "ofori", "osei", "owusu", "owusu-ansah", "sarpong", "serwaa", "yaw",
             "yeboah"),
    "Ga": ("ankrah", "naa", "nii", "tetteh"),
    "Ewe": ("ablavi", "afiwa", "agbeko", "akouvi", "amegan", "kodjo", "komi", "komla", "yawo"),
}

# What each people's own tongue is called, where the corpus can write it. Only a people whose
# language the record has a word for is listed: Ewe, Ga, Kikuyu and Luo have none, and their
# speakers write in the lingua franca of the place they live, which is what the record already says.
# Akan is listed twice over because Twi is its main dialect and the corpus writes both.
THE_TONGUE_OF: Dict[str, Tuple[str, ...]] = {"Igbo": ("Igbo",), "Yoruba": ("Yoruba",),
                                             "Akan": ("Akan", "Twi")}
# A language belonging to a people rather than to a region. English, Pidgin, Swahili, French and
# Arabic belong to nobody in particular, so speaking one says nothing about who a person is; one of
# these does, which is why carrying another people's is worth a second look.
A_PEOPLES_OWN_TONGUE = frozenset({"Igbo", "Yoruba", "Hausa", "Twi", "Akan", "Fon", "Zulu", "Somali",
                                  "Shona", "Amharic", "Oromo", "Luganda", "Lingala", "Kinyarwanda",
                                  "Tigrinya", "Afrikaans", "Southern Sotho", "Northern Sotho"})

# Peoples whose names are the same names. Efik and Ibibio are neighbours sharing a naming pool, so a
# name cannot tell one from the other and the recorded label stands.
PEOPLES_WHO_SHARE_NAMES: Tuple[FrozenSet[str], ...] = (frozenset({"Efik", "Ibibio"}),)


def the_same_people(recorded: str, placed: str) -> bool:
    """Whether a recorded ethnicity already says what the name says.

    A record may name a people more precisely than a name can -- "Akan (Ashanti)", "Kalabari
    (Ijaw)", "Yoruba (Nagot)" -- and that precision is worth more than the plain word, not less. It
    may also name a neighbour whose names are the same names.

    Args:
        recorded: The ethnicity the record holds.
        placed: The people the name places.

    Returns:
        Whether the two are the same people.
    """
    written = {word.strip("()/,").lower() for word in recorded.replace("/", " ").split()}
    if placed.lower() in written:
        return True
    return any({recorded, placed} <= shared for shared in PEOPLES_WHO_SHARE_NAMES)


_PEOPLE_BY_NAME: Dict[str, str] = {name: people
                                   for people, names in NAMES_OF_A_PEOPLE.items()
                                   for name in names}
# A name shorter than this is an initial or a particle, never a name this table knows.
A_NAME_IS_AT_LEAST = 3


def places_the_person(name: str) -> Optional[str]:
    """The people this whole name places someone among.

    Args:
        name: The patient's full name.

    Returns:
        The people, when every part of the name this table knows agrees on one; `None` when the
        table knows no part of it, or when the parts it knows disagree.
    """
    placed = {_PEOPLE_BY_NAME[part.lower()] for part in name.split()
              if len(part) >= A_NAME_IS_AT_LEAST and part.lower() in _PEOPLE_BY_NAME}
    return placed.pop() if len(placed) == 1 else None
