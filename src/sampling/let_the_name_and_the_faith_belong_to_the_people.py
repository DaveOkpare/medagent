"""
Settles the names, peoples, faiths and remedies that belonged to somebody else.

A review listed cultural slips. Measured one at a time, most hold, two are the opposite of what was
reported, and one is a judgement this pass declines to make.

Names against peoples. A surname carries a people, and twelve records put one against another.
Jacob Ngcobo is recorded as Coloured, and Ngcobo is a Zulu name. Three Adjovis are Yoruba or Bariba,
and Adjovi is Fon. Four Okots are Muganda or Musoga, and Okot is Acholi. Four Chikwavas are
Ndebele, and both halves of each of those names are Shona. A Togolese Adjovi recorded as Ewe is
left alone: in Togo that surname sits on the Adja and Ewe continuum and the pairing is ordinary. Where the two halves of a name agree with each other and
only the ethnicity disagrees, the ethnicity is what moves, because a name is written through a
record and a field is not. Where the halves disagree with each other, the surname moves and the
record is rewritten with it: Kagiso and Lindiwe are Tswana and Nguni given names carrying the Tamil
surname Naidoo, Mutuku is a Kamba given name on a Kalenjin record, Byaruhanga is Runyoro on an
Acholi one.

Faiths against practices. Three patients were at a prayer camp, which is a Ghanaian and Nigerian
charismatic Christian institution. One is a Sunni Oromo woman, one a Sudanese Sunni woman, and one
a Jehovah's Witness, whose faith refuses the practice outright. Each now does what their own
tradition does: a stay with a sheikh at a shrine, a Qur'anic healer, and the congregation elders.

Remedies against regions. The word for a boiled herbal decoction is not the same word everywhere.
`Agbo` is Yoruba, and it is current across southern Nigeria in pidgin -- so an Igbo or Ibibio
patient drinking agbo is not an error, and the review's example was wrong about that. A Hausa or
Fulani patient is a different matter: nobody in Kano calls it agbo. And the Ugandan brief had a
worse problem than its vocabulary: it describes `ekyogero`, which is a Luganda herbal bath for
babies, as a decoction taken for fever and stomach complaints -- and gives it to Acholi and Basoga
patients, whose language it is not.

Khat was said never to be mentioned for Ethiopia. It is: an Amhara patient chews it across three
passages, and a Kenyan chews miraa across six, which is where khat is chewed. What is wrong is the
other two mentions -- a South African Indian woman of twenty-two and a Hausa man -- in countries
that chew neither. The Hausa man chews kola, which is what is chewed there.

What this pass declines. Eight patients of faiths that forbid alcohol carry an alcohol diagnosis.
Muslims and Adventists do develop alcohol dependence; it is concealed rather than absent, and eight
in eleven hundred is rarer than life. Deleting them would teach a model that the combination does
not exist, which is worse than leaving it, so what is corrected is the one record where the name
and the faith cannot both stand: an Igbo woman from the south-east recorded as Sunni.

Usage:
    python src/sampling/let_the_name_and_the_faith_belong_to_the_people.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import (
    every_string_about_the_patient,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}


class ThePeople(NamedTuple):
    """The people a record's own name says it belongs to.

    Attributes:
        ethnicity: What the field should read.
        language: The languages of that house, or `None` to keep what is there.
    """

    ethnicity: str
    language: Optional[Tuple[str, ...]] = None


# The two halves of the name agree with each other; only the field disagrees, so the field moves.
# The three largest Nigerian houses, with the language each speaks at home.
YORUBA_IGBO_HAUSA = {"Yoruba": ThePeople("Yoruba", ("Yoruba", "English")),
                     "Igbo": ThePeople("Igbo", ("Igbo", "English")),
                     "Hausa": ThePeople("Hausa", ("Hausa", "English")),
                     "Tiv": ThePeople("Tiv", ("Tiv", "English"))}

THE_PEOPLE_THE_NAME_BELONGS_TO: Dict[str, ThePeople] = {
    # Three more Acholi records where both halves of the name agree with each other and only the
    # field disagrees, so the field moves: Nabirye and Nakimuli are both Lusoga and Luganda, Nakato
    # and Ssekandi are both Luganda, Mugisha and Tumusiime are both Runyankole.
    "EV000069": ThePeople("Musoga", ("Lusoga", "Luganda")),
    "EV000429": ThePeople("Muganda", ("Luganda",)),
    "EV000234": ThePeople("Munyankole", ("Runyankole", "Luganda")),
    "PT000549": ThePeople("Zulu", ("Zulu", "English")),          # Ngcobo
    # Four Chikwavas, with Vimbai, Tapiwa, Nyasha and Farai for given names. Every one of those
    # is Shona, and so is the surname.
    "EV000114": ThePeople("Shona", ("Shona", "English")),
    "EV000108": ThePeople("Shona", ("Shona", "English")),
    "EV000178": ThePeople("Shona", ("Shona", "English")),
    "EV000198": ThePeople("Shona", ("Shona", "English")),
    "PT000249": ThePeople("Fon", ("Fon", "French")),                # Adjovi
    "EV000134": ThePeople("Fon", ("Fon", "French")),                # Adjovi
    "EV000278": ThePeople("Fon", ("Fon", "French")),                # Adjovi
    "PT000733": ThePeople("Acholi", ("Acholi", "English")),         # Okot
    "EV000384": ThePeople("Acholi", ("Acholi", "English")),         # Atim Okot
    # Two of the nine patients the catastrophe dispersal created carry the plural ethnonym where
    # the rest of the corpus carries the singular -- forty Muganda records against one Baganda,
    # seven Musoga against one Basoga. And Namusisi is a Luganda clan name, so the people follow
    # the name rather than the neighbours' label the copy gave her.
    "PT000510": ThePeople("Muganda", ("Luganda",)),                 # Betty Nakato
    "PT000511": ThePeople("Muganda", ("Luganda",)),                 # Aisha Namusisi
    # Nigerian surnames are as plainly ethnic as Nguni or Shona ones, and a cohort drawn with the
    # names and the peoples sampled apart from each other put Ogunleye among the Edo, Anyanwu
    # among the Hausa and Adeyemi among the Ijaw. Where both halves of the name agree with each
    # other, the people and the languages of the house follow the name. English rather than Pidgin
    # for the two northern houses, which is where the record's other northern patients sit.
    "PT000525": YORUBA_IGBO_HAUSA["Igbo"],      # Friday Nnamdi
    "PT000552": YORUBA_IGBO_HAUSA["Igbo"],      # Success Anyanwu
    "PT000557": YORUBA_IGBO_HAUSA["Yoruba"],    # Peace Ogunleye
    "PT000577": YORUBA_IGBO_HAUSA["Yoruba"],    # Roseline Adeyemi
    "PT000592": YORUBA_IGBO_HAUSA["Yoruba"],    # Victoria Fashola
    "PT000603": YORUBA_IGBO_HAUSA["Hausa"],     # Blessing Aliyu -- a Middle-Belt Christian
    "PT000650": YORUBA_IGBO_HAUSA["Yoruba"],    # Adebayo Akinyemi, a Yoruba Muslim
    "PT000660": YORUBA_IGBO_HAUSA["Yoruba"],    # Rukayat Akinyemi
    "PT000663": YORUBA_IGBO_HAUSA["Igbo"],      # Amarachi Iheanacho
    "PT000671": YORUBA_IGBO_HAUSA["Hausa"],     # Sadiq Abubakar
    "PT000674": YORUBA_IGBO_HAUSA["Yoruba"],    # Oluwaseun Akinyemi
    "PT000679": YORUBA_IGBO_HAUSA["Yoruba"],    # Olumide Akinyemi, a Yoruba Muslim
    "EV000182": YORUBA_IGBO_HAUSA["Hausa"],     # Halima Musa
    "EV000192": YORUBA_IGBO_HAUSA["Hausa"],     # Zainab Musa
    "EV000366": YORUBA_IGBO_HAUSA["Hausa"],     # Friday Musa -- a Middle-Belt Christian
    "EV000368": YORUBA_IGBO_HAUSA["Igbo"],      # David Okoye
    "EV000369": YORUBA_IGBO_HAUSA["Igbo"],      # Chukwuma Nwafor
    "EV000386": YORUBA_IGBO_HAUSA["Yoruba"],    # Friday Fashola
}


class TheirName(NamedTuple):
    """A name whose halves belong to different peoples, and the one it should be.

    Attributes:
        was: The part of the name that does not belong.
        instead: What it should read.
        people: The people the settled name belongs to, or `None` to keep the field.
    """

    was: str
    instead: str
    people: Optional[ThePeople] = None


# Here the halves disagree with each other, so the name moves and the record moves with it.
THE_NAME_THE_PEOPLE_USE: Dict[str, TheirName] = {
    # A Tswana given name carrying a Tamil surname.
    "EV000115": TheirName("Naidoo", "Molefe"),
    # An Nguni given name carrying a Tamil surname on a Tswana record.
    "EV000194": TheirName("Naidoo", "Dlamini", ThePeople("Zulu", ("Zulu", "English"))),
    # A Kamba given name on a Kalenjin record.
    "PT000559": TheirName("Mutuku", "Kiprono"),
    # A Runyoro given name on an Acholi record.
    "EV000340": TheirName("Byaruhanga", "Ocen"),
    # Nine more Acholi records carrying a Luganda or Runyankole surname -- Ssekandi, Nakimuli,
    # Byamukama, Tumusiime -- which is the shape the four Okots had. The given name is Acholi, or
    # is written through the record either way, so the surname is the half that moves, to an Acholi
    # one the cohort already carries.
    "PT000736": TheirName("Ssekandi", "Komakech"),
    "PT000886": TheirName("Nakimuli", "Oceng"),
    "PT001298": TheirName("Byamukama", "Lakony"),
    "PT001302": TheirName("Ssekandi", "Oneka"),
    "PT001303": TheirName("Nakimuli", "Komakech"),
    "EV000138": TheirName("Ssekandi", "Lamwaka"),
    "EV000173": TheirName("Tumusiime", "Oceng"),
    "EV000355": TheirName("Byamukama", "Lakony"),
    "EV000470": TheirName("Byamukama", "Oneka"),
    # A Sotho surname on a South African Indian Hindu household in Durban, where the ethnicity,
    # the religion and the address all agree with each other and only the surname does not. Pillay
    # is a surname the Durban Tamil community carries and the corpus already uses.
    "PT001321": TheirName("Mokoena", "Pillay"),
    # Half an Afrikaans surname -- van der Merwe with the van der gone -- on a Zulu-speaking Zulu
    # household in Johannesburg.
    "PT000579": TheirName("Merwe", "Mthembu"),
    # A Luganda surname on an Acholi record. The ethnicity stays: the corpus pairs this given name
    # with Acholi records twice elsewhere, and the language field says Acholi too, so the surname
    # is the half out of step -- written four times against the given name's forty-six. Lamwaka is
    # Acholi and the cohort already carries it.
    "EV000052": TheirName("Ssekandi", "Lamwaka"),
    # A Luganda given name carrying an Acholi surname, on a Muganda record.
    "EV000256": TheirName("Okot", "Ssentongo"),
    "EV000229": TheirName("Okot", "Ssali", ThePeople("Muganda", ("Luganda", "English"))),
    "EV000096": TheirName("Okot", "Kirabo", ThePeople("Munyankole", ("Runyankole", "English"))),
    # Twenty-eight Nigerian records whose two halves name different houses. The given name is the
    # anchor, not the surname: it is what the notes and the conversations say on every line, while
    # the surname appears a handful of times, so the surname is the half that moves. Each
    # replacement is a surname the cohort already carries for that house.
    "PT000580": TheirName("Nnamdi", "Akume", YORUBA_IGBO_HAUSA["Tiv"]),        # Terungwa
    "PT000593": TheirName("Eze", "Oyewole", YORUBA_IGBO_HAUSA["Yoruba"]),      # Ayomide
    "PT000604": TheirName("Uzo", "Olatunji", YORUBA_IGBO_HAUSA["Yoruba"]),     # Femi
    "PT000613": TheirName("Lawal", "Bamidele", YORUBA_IGBO_HAUSA["Yoruba"]),   # Tomiwa
    "PT000622": TheirName("Yusuf", "Okeke", YORUBA_IGBO_HAUSA["Igbo"]),        # Ifeoma
    "PT000642": TheirName("Nwachinemelu", "Maikano", YORUBA_IGBO_HAUSA["Hausa"]),   # Fatima
    "PT000646": TheirName("Iheanacho", "Salami", YORUBA_IGBO_HAUSA["Yoruba"]),      # Rukayat
    "PT000651": TheirName("Oyelaran", "Udeh", YORUBA_IGBO_HAUSA["Igbo"]),      # Chidinma
    "PT000654": TheirName("Akinyemi", "Tanko", YORUBA_IGBO_HAUSA["Hausa"]),    # Bashir
    "PT000664": TheirName("Nwachinemelu", "Sanusi", YORUBA_IGBO_HAUSA["Yoruba"]),   # Rukayat
    "PT000665": TheirName("Abubakar", "Ajayi", YORUBA_IGBO_HAUSA["Yoruba"]),   # Adebayo
    "PT000668": TheirName("Oyelaran", "Jibrin", YORUBA_IGBO_HAUSA["Hausa"]),   # Sadiq
    "PT000672": TheirName("Nwachinemelu", "Haruna", YORUBA_IGBO_HAUSA["Hausa"]),    # Sadiq
    "PT000676": TheirName("Abubakar", "Onyeka", YORUBA_IGBO_HAUSA["Igbo"]),    # Chidinma
    "PT000678": TheirName("Ogundipe", "Nwankwo", YORUBA_IGBO_HAUSA["Igbo"]),   # Amarachi
    "PT000712": TheirName("Musa", "Afolabi", YORUBA_IGBO_HAUSA["Yoruba"]),     # Kayode
    "PT000737": TheirName("Alabi", "Gambo", YORUBA_IGBO_HAUSA["Hausa"]),       # Sadiq
    "PT000564": TheirName("Okezie", "Nuhu", YORUBA_IGBO_HAUSA["Hausa"]),       # Sadiq
    "PT000619": TheirName("Onyekwere", "Shehu", YORUBA_IGBO_HAUSA["Hausa"]),   # Ibrahim
    "PT000620": TheirName("Nweke", "Mamman", YORUBA_IGBO_HAUSA["Hausa"]),      # Zainab
    "EV000049": TheirName("Musa", "Aluko", YORUBA_IGBO_HAUSA["Yoruba"]),       # Yetunde
    "EV000074": TheirName("Musa", "Okafor", YORUBA_IGBO_HAUSA["Igbo"]),        # Adaeze
    "EV000083": TheirName("Bello", "Olaniyan", YORUBA_IGBO_HAUSA["Yoruba"]),   # Temitope
    "EV000089": TheirName("Musa", "Obiora", YORUBA_IGBO_HAUSA["Igbo"]),        # Chiamaka
    "EV000098": TheirName("Bello", "Nwosu", YORUBA_IGBO_HAUSA["Igbo"]),        # Chiamaka
    "EV000106": TheirName("Musa", "Anyanwu", YORUBA_IGBO_HAUSA["Igbo"]),       # Obinna
    "EV000126": TheirName("Musa", "Okoye", YORUBA_IGBO_HAUSA["Igbo"]),         # Nkechi
    "EV000129": TheirName("Nwachukwu", "Dauda", YORUBA_IGBO_HAUSA["Hausa"]),   # Kabiru
    "EV000143": TheirName("Musa", "Oyelowo", YORUBA_IGBO_HAUSA["Yoruba"]),     # Ayodele
    "EV000150": TheirName("Yusuf", "Okwu", YORUBA_IGBO_HAUSA["Igbo"]),         # Uche
    "EV000165": TheirName("Bello", "Ezeh", YORUBA_IGBO_HAUSA["Igbo"]),         # Adaeze
    "EV000189": TheirName("Yusuf", "Ibe", YORUBA_IGBO_HAUSA["Igbo"]),          # Chidubem
    "EV000196": TheirName("Eze", "Audu", YORUBA_IGBO_HAUSA["Hausa"]),          # Musa
    "EV000203": TheirName("Musa", "Agu", YORUBA_IGBO_HAUSA["Igbo"]),           # Emeka
    "EV000375": TheirName("Ogundipe", "Mbah", YORUBA_IGBO_HAUSA["Igbo"]),      # Ikechukwu
    # Effiong and Udo are Efik given names already sitting on Efik records; only the surname,
    # borrowed from another house, has to come home.
    # An Acholi given name on a Luganda surname, on an Acholi record.
    "EV000305": TheirName("Nabagereka", "Lamwaka"),                            # Aciro
    "EV000385": TheirName("Lawal", "Bassey"),                                  # Effiong
    "EV000387": TheirName("Iheanacho", "Etim"),                                # Udo
}

# A prayer camp is a Ghanaian and Nigerian charismatic Christian institution. These three faiths
# have their own places, and one of them forbids this practice outright.
# Keyed by faith rather than by patient, so it reaches whoever carries it. A prayer camp is real
# and common for a Ghanaian or Nigerian charismatic Christian, so those are left exactly as they
# are; these three traditions have their own places, and one of them forbids the practice outright.
WHAT_THE_FAITH_ACTUALLY_DOES: Tuple[Tuple[re.Pattern, Tuple[Tuple[str, str], ...]], ...] = (
    (re.compile(r"Islam|Muslim", re.I),
     ((" a prayer camp", " a stay at a shrine with a sheikh"),
      ("weeks at a prayer camp", "weeks of readings with a Qur'anic healer"),
      ("prayer camp", "shrine"))),
    (re.compile(r"Jehovah's Witness", re.I),
     ((" a prayer camp", " a period of intensive prayer with congregation elders"),
      ("weeks at a prayer camp", "weeks of prayer with congregation elders"),
      ("prayer camp", "elders' prayer"))),
    (re.compile(r"Ethiopian Orthodox", re.I),
     ((" a prayer camp", " a holy-water site at a monastery"),
      ("weeks at a prayer camp", "weeks at a monastery's holy-water site"),
      ("prayer camp", "holy-water site"))),
)

# What a boiled herbal decoction is called where the patient lives. `Agbo` is Yoruba and travels
# through southern Nigeria in pidgin; it does not travel north.
A_NORTHERN_NIGERIAN = re.compile(r"Hausa|Fulani|Kanuri|Nupe|Berom|Middle-Belt", re.I)
INSTEAD_OF_AGBO: Tuple[Tuple[str, str], ...] = (
    ("agbo (a bitter herbal decoction, often bitter-leaf/dogoyaro/scent-leaf based, brewed at home "
     "for fevers and 'stomach cleansing')",
     "maganin gargajiya (a bitter decoction of boiled bark and dogoyaro leaves, brewed at home for "
     "fevers and 'washing the stomach')"),
    ("a bitter herbal decoction (agbo)",
     "a bitter decoction of boiled bark and dogoyaro leaves (maganin gargajiya)"),
    ("a traditional herbal decoction (agbo)",
     "a traditional decoction of boiled bark and leaves (maganin gargajiya)"),
    ("agbo", "maganin gargajiya"),
)
# `Ekyogero` is a Luganda herbal bath for an infant, not something an adult drinks for a fever --
# and it was being given to Acholi and Basoga patients, whose language it is not.
AN_EAST_AFRICAN = ("Ugandan",)
INSTEAD_OF_EKYOGERO: Tuple[Tuple[str, str], ...] = (
    ("a boiled bitter-leaf or herbal-root decoction ('ekyogero'-style home brew) taken for fever "
     "and stomach complaints",
     "a boiled decoction of mululuza (bitter leaf) or herbal roots, taken for fever and stomach "
     "complaints"),
    ("bitter-leaf", "mululuza (bitter leaf)"),
)
# Khat is chewed in the Horn and in Kenya. It is chewed in neither of these two countries.
INSTEAD_OF_KHAT: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "EV000368": ((" chewing khat", " chewing kola nut"), ("khat", "kola nut")),
    "EV000030": ((" chewing khat", " chewing tobacco"), ("khat", "tobacco")),
}
# An Igbo woman from the south-east recorded as Sunni. The alcohol diagnosis she carries is left
# alone; it is the pairing of this name with this faith that does not stand.
# A given name can carry a faith as plainly as a surname carries a people. Fatima, Rukayat,
# Bashir, Sadiq, Ibrahim, Zainab, Maryam and Kabiru are Muslim names -- Rukayat and the other
# Yoruba-ized Arabic forms no less than the northern ones -- and Adaeze, Ifeoma, Nneka, Obinna and
# Emeka are Igbo names from Christian households. A cohort that sampled the name and the faith
# apart from each other produced Anglican Fatimas and Muslim Adaezes. The faith follows the name.
#
# What is left alone is as important: Adebayo Akinyemi and Olumide Akinyemi stay Muslim, because
# roughly half of Yorubaland is, and Blessing Aliyu and Friday Musa stay Christian, because the
# Middle Belt is. Only a name that carries its faith moves the faith.
THE_FAITH_THE_RECORD_SUPPORTS = {
    "EV000076": "Roman Catholic",
    "PT000552": "Pentecostal Christianity",   # Success Anyanwu, an Igbo virtue name
    "PT000564": "Sunni Islam",                # Sadiq
    "PT000580": "Roman Catholic",             # Terungwa, a Tiv name
    "PT000619": "Sunni Islam",                # Ibrahim
    "PT000620": "Sunni Islam",                # Zainab
    "PT000642": "Sunni Islam",                # Fatima
    "PT000646": "Sunni Islam",                # Rukayat
    "PT000654": "Sunni Islam",                # Bashir
    "PT000660": "Sunni Islam",                # Rukayat
    "PT000664": "Sunni Islam",                # Rukayat
    "PT000668": "Sunni Islam",                # Sadiq
    "PT000671": "Sunni Islam",                # Sadiq
    "PT000672": "Sunni Islam",                # Sadiq
    "PT000737": "Sunni Islam",                # Sadiq
    "EV000061": "Roman Catholic",             # Adaeze
    "EV000106": "Roman Catholic",             # Obinna
    "EV000111": "Sunni Islam",                # Maryam
    "EV000129": "Sunni Islam",                # Kabiru
    "EV000159": "Roman Catholic",             # Ifeoma
    "EV000176": "Roman Catholic",             # Nneka
    "EV000186": "Sunni Islam",                # Kabiru
    "EV000203": "Roman Catholic",             # Emeka
}


def sociocultural_of(patient: Dict[str, Any]) -> Dict[str, Any]:
    """The patient's sociocultural block, created if the record has none."""
    return patient.setdefault("sociocultural", {})


def every_string_in(held: Any) -> Iterator[Tuple[Any, Any, str]]:
    """Every piece of prose anywhere inside a record, with where it is held.

    Args:
        held: Any part of a record.

    Returns:
        Each (container, key, text) so the text can be written back.
    """
    if isinstance(held, dict):
        for key, value in held.items():
            if isinstance(value, str):
                yield held, key, value
            else:
                yield from every_string_in(value)
    elif isinstance(held, list):
        for position, value in enumerate(held):
            if isinstance(value, str):
                yield held, position, value
            else:
                yield from every_string_in(value)


def rewritten_throughout(held: Any, sentences: Tuple[Tuple[str, str], ...]) -> int:
    """Replaces each quoted phrase everywhere inside a record.

    Args:
        held: The record, changed in place.
        sentences: What each phrase should read instead, longest first.

    Returns:
        How many strings changed.
    """
    changed = 0
    for container, key, written in list(every_string_in(held)):
        corrected = written
        for was, instead in sentences:
            # The guard is only for a replacement that keeps the words it replaces, which would
            # match itself and grow on every run. Applied to a plain substitution it suppresses the
            # fix: a field whose first phrase was already rewritten to "kola nut" then skipped the
            # pair that would have caught the second "khat" in the same field.
            if was in instead and instead in corrected:
                continue
            corrected = corrected.replace(was, instead)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def renamed_throughout(held: Any, was: str, instead: str) -> int:
    """Writes one name for another everywhere inside a record, and never inside a longer name.

    A name is replaced only where it stands as a whole name. A plain substring replacement turns
    Ezekiel into Auduekiel on its way to renaming a man called Eze, and a hyphen counts as a word
    boundary, so Jean-Pierre is not a man called Jean. The clinician who wrote the note is left
    out: five of these records are read by a doctor who shares the surname being moved, and she
    is not the patient.

    Args:
        held: The record, changed in place.
        was: The name that does not belong.
        instead: The name it should read.

    Returns:
        How many pieces of prose changed.
    """
    naming = re.compile(rf"(?<![\w-]){re.escape(was)}(?![\w-])")
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = naming.sub(instead, written)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_people_settled(patient: Dict[str, Any], people: ThePeople) -> int:
    """Writes the people a record's own name belongs to, and the languages of that house.

    Args:
        patient: The patient, changed in place.
        people: The people the name belongs to.

    Returns:
        How many fields changed.
    """
    changed = 0
    if sociocultural_of(patient).get("ethnicity") != people.ethnicity:
        sociocultural_of(patient)["ethnicity"] = people.ethnicity
        changed += 1
    if people.language and patient.get("language") != list(people.language):
        patient["language"] = list(people.language)
        changed += 1
    return changed


def settled_for(mrn: str, patient: Dict[str, Any], encounters: Any,
                seed: Dict[str, Any]) -> Counter:
    """Settles one record's name, people, faith and remedies.

    Args:
        mrn: The patient's record number.
        patient: The patient, changed in place.
        encounters: Their visits, changed in place.
        seed: Their conversations, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    people = THE_PEOPLE_THE_NAME_BELONGS_TO.get(mrn)
    if people is not None:
        changed["a people settled against the name"] += the_people_settled(patient, people)
    renamed = THE_NAME_THE_PEOPLE_USE.get(mrn)
    if renamed is not None:
        if renamed.was in str(patient.get("name") or ""):
            changed["a name settled against the people"] += 1
        # The patient record holds the planned timeline, whose summaries name them too, and the
        # name field itself is one more string in it.
        for holder in (patient, encounters, seed):
            changed["a passage that followed the name"] += renamed_throughout(
                holder, renamed.was, renamed.instead)
        if renamed.people is not None:
            changed["a people settled against the name"] += the_people_settled(
                patient, renamed.people)
    religion = str(sociocultural_of(patient).get("religion") or "")
    for named, instead_of_a_camp in WHAT_THE_FAITH_ACTUALLY_DOES:
        if not named.search(religion):
            continue
        for holder in (patient, encounters, seed):
            changed["a practice settled against the faith"] += rewritten_throughout(
                holder, instead_of_a_camp)
    instead = THE_FAITH_THE_RECORD_SUPPORTS.get(mrn)
    if instead is not None and sociocultural_of(patient).get("religion") != instead:
        sociocultural_of(patient)["religion"] = instead
        changed["a faith settled against the name"] += 1
    khat = INSTEAD_OF_KHAT.get(mrn)
    if khat is not None:
        for holder in (patient, encounters, seed):
            changed["a stimulant settled against the country"] += rewritten_throughout(holder, khat)
    if A_NORTHERN_NIGERIAN.search(str(sociocultural_of(patient).get("ethnicity") or "")):
        for holder in (patient, encounters, seed):
            changed["a remedy named as the north names it"] += rewritten_throughout(
                holder, INSTEAD_OF_AGBO)
    if str(patient.get("nationality") or "") in AN_EAST_AFRICAN:
        for holder in (patient, encounters, seed):
            changed["a remedy named as Uganda names it"] += rewritten_throughout(
                holder, INSTEAD_OF_EKYOGERO)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settles one cohort's names, peoples, faiths and remedies.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        mrn = str(patient.get("mrn_no") or "")
        changed.update(settled_for(mrn, patient, emr.get(mrn) or [], seeds.get(mrn) or {}))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return {key: value for key, value in changed.items() if value}


def main() -> None:
    """Let every name, faith and remedy belong to the people the record names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
