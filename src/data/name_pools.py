"""
Extra given names and family names, for cohorts that have run out of distinct ones.

The second use is clinicians. A clinician is one person: they hold one cadre, practise in one
country, and carry a name from a naming culture rather than from a shared bag. Honouring that
needs roughly three distinct names per country, specialty and sex, and sixteen countries did not
have the vocabulary to supply them -- which is why the same doctor was signing notes in eight
countries at once.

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

EXTRA_GIVEN_NAMES.update({
    ("Ghanaian", "M"): ["Kwabena", "Yaw", "Fiifi", "Nii", "Ato", "Osei", "Bediako", "Antwi"],
    ("Ghanaian", "F"): ["Adwoa", "Afia", "Esi", "Maame", "Abena", "Yaa", "Nana Ama", "Akua"],
    ("Ugandan", "M"): ["Wasswa", "Okello", "Ssempijja", "Mugabi", "Byaruhanga", "Tumusiime"],
    ("Ugandan", "F"): ["Nakimuli", "Auma", "Atim", "Nabukenya", "Kirabo", "Birungi", "Nalwoga", "Achen"],
    ("Ethiopian", "M"): ["Getachew", "Tesfaye", "Abebe", "Dawit", "Yohannes", "Mulugeta", "Solomon", "Girma"],
    ("Ethiopian", "F"): ["Hirut", "Meseret", "Tigist", "Selamawit", "Abeba", "Genet", "Bethlehem", "Rahel"],
    ("Tanzanian", "M"): ["Juma", "Baraka", "Salum", "Hamisi", "Rajabu", "Shabani"],
    ("Tanzanian", "F"): ["Neema", "Rehema", "Zawadi", "Upendo", "Sikujua", "Tatu", "Mwajuma", "Subira"],
    ("Zambian", "M"): ["Chileshe", "Mulenga", "Kabwe", "Lwando", "Mwansa", "Sibeso"],
    ("Zambian", "F"): ["Mwaka", "Chanda", "Bwalya", "Mutinta", "Nsofwa", "Temwani", "Lushomo", "Kondwani"],
    ("Zimbabwean", "M"): ["Tinashe", "Farai", "Takudzwa", "Munyaradzi", "Simba", "Tapiwanashe"],
    ("Zimbabwean", "F"): ["Rudo", "Tariro", "Nyasha", "Chipo", "Vimbai", "Fadzai", "Anesu", "Tsitsi"],
    ("Beninese", "M"): ["Kossi", "Sedjro", "Dossou", "Ayao", "Zinsou", "Gbenou"],
    ("Beninese", "F"): ["Adjoa", "Senami", "Akouavi", "Colombe", "Vignon", "Hounyo"],
    ("Senegalese", "M"): ["Ousmane", "Cheikh", "Modou", "Ibrahima", "Abdou", "Serigne"],
    ("Senegalese", "F"): ["Aminata", "Ndeye", "Sokhna", "Mariama", "Khady", "Bineta", "Coumba", "Adja"],
    ("Sierra Leonean", "M"): ["Alhaji", "Sorie", "Momoh", "Santigie", "Foday", "Abu"],
    ("Sierra Leonean", "F"): ["Kadiatu", "Isatu", "Fatmata", "Aminata", "Hawa", "Marie"],
    ("Somali", "M"): ["Abdirahman", "Guled", "Farah", "Omar", "Abdullahi", "Liban"],
    ("Somali", "F"): ["Hodan", "Deqa", "Ubah", "Sahra", "Fartun", "Asha"],
    ("Sudanese", "M"): ["Babiker", "Tayeb", "Mubarak", "Siddig", "Osman", "Elfatih"],
    ("Sudanese", "F"): ["Howaida", "Amna", "Rehab", "Muna", "Nahid", "Sitana"],
    ("Egyptian", "M"): ["Mostafa", "Tarek", "Sherif", "Hossam", "Ayman", "Ashraf"],
    ("Egyptian", "F"): ["Mona", "Heba", "Rania", "Dalia", "Nermin", "Ghada"],
    ("Moroccan", "M"): ["Youssef", "Hicham", "Abdelaziz", "Mehdi", "Rachid", "Karim"],
    ("Moroccan", "F"): ["Khadija", "Latifa", "Samira", "Naima", "Zineb", "Amal"],
    ("Ivorian", "M"): ["Konan", "Brou", "Kouassi", "Zadi", "Yao", "Koffi"],
    ("Ivorian", "F"): ["Adjoua", "Akissi", "Affoue", "Amenan", "Aya", "Ahou"],
    ("Nigerien", "M"): ["Issoufou", "Mahamane", "Harouna", "Bachir", "Abdou", "Illiassou"],
    ("Nigerien", "F"): ["Hadiza", "Ramatou", "Fatchima", "Zeinabou", "Maimouna", "Balkissa"],
    ("Congolese (Republic)", "M"): ["Mabiala", "Bouya", "Okemba", "Loubaki", "Ondongo", "Ngoma"],
    ("Congolese (Republic)", "F"): ["Mboussi", "Nkodia", "Bilongo", "Massamba", "Mouko", "Bouanga"],
    ("Nigerian", "M"): ["Adebayo", "Ikechukwu", "Sadiq", "Olumide", "Nnamdi", "Bashir"],
    ("Nigerian", "F"): ["Oluwaseun", "Chidinma", "Rukayat", "Amarachi", "Morenike", "Fatima"],
})

# nationality -> family names
EXTRA_FAMILY_NAMES: Dict[str, List[str]] = {
    "Rwandan": ["Hakizimana", "Nshimiyimana", "Ndayisaba", "Mugisha", "Munyaneza", "Gasana",
                "Karangwa", "Mutabazi", "Byiringiro", "Nkurunziza", "Tuyishime", "Iradukunda",
                "Rwigema", "Ntirenganya"],
    "Congolese (DRC)": ["Kabeya", "Mutombo", "Lubaki", "Nzuzi", "Bakala"],
    "Cameroonian": ["Mballa", "Ngassa", "Fomba", "Tchoupo", "Njike"],
    "Ghanaian": ["Boateng", "Owusu", "Sarpong", "Amoah", "Danquah", "Quartey", "Agyapong", "Asamoah"],
    "Ugandan": ["Ssekandi", "Kyeyune", "Nsubuga", "Lukwago", "Odongo", "Wanyama", "Muhumuza", "Byamugisha"],
    "Ethiopian": ["Tadesse", "Wolde", "Kebede", "Assefa", "Desta", "Gebre", "Alemu", "Bekele"],
    "Tanzanian": ["Mwakalinga", "Kimaro", "Mwenda", "Shayo", "Mbwana", "Massawe", "Lema", "Nyoni"],
    "Zambian": ["Banda", "Phiri", "Tembo", "Zulu", "Mwale", "Sakala", "Chirwa", "Nkandu"],
    "Zimbabwean": ["Moyo", "Ncube", "Mutasa", "Shumba", "Madzima", "Chigumba", "Nyathi", "Mupfumi"],
    "Beninese": ["Hounkpe", "Agbodjan", "Zannou", "Adjovi", "Tossou", "Gbaguidi"],
    "Senegalese": ["Diop", "Ndiaye", "Fall", "Sow", "Gueye", "Sarr", "Cisse", "Faye"],
    "Sierra Leonean": ["Kamara", "Sesay", "Bangura", "Koroma", "Conteh", "Jalloh"],
    "Somali": ["Warsame", "Jama", "Hirsi", "Abdi", "Osman", "Mohamud"],
    "Sudanese": ["El Amin", "Abdalla", "Musa", "Bashir", "Nur", "Hamid"],
    "Egyptian": ["El-Sayed", "Mansour", "Fahmy", "Soliman", "Zaki", "El-Masry"],
    "Moroccan": ["Benali", "El Amrani", "Bouazza", "Tazi", "Chraibi", "Berrada"],
    "Ivorian": ["N'Guessan", "Kouadio", "Bamba", "Gnagne", "Diomande", "Tanoh"],
    "Nigerien": ["Ousmane", "Souley", "Adamou", "Maiga", "Boubacar", "Sani"],
    "Congolese (Republic)": ["Ngatse", "Makosso", "Bikindou", "Ondze", "Moukala", "Tsiba"],
    "Nigerian": ["Oyelaran", "Nwachinemelu", "Abubakar", "Ogundipe", "Iheanacho", "Akinyemi"],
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


# Names that belong to real public figures. A synthetic patient or clinician carrying one reads as
# a claim about that person, so they are kept out of every pool. Given names alone are fine -- it
# is the full pairing that identifies somebody.
PUBLIC_FIGURE_NAMES: frozenset[str] = frozenset({
    "Sekou Toure", "Ahmed Sekou Toure", "Modibo Keita", "Thomas Sankara", "Blaise Compaore",
    "Idriss Deby", "Mahamat Deby", "Thabo Mbeki", "Jacob Zuma", "Cyril Ramaphosa", "Nelson Mandela",
    "Winnie Mandela", "Walter Sisulu", "Albertina Sisulu", "Oliver Tambo", "Desmond Tutu", "Steve Biko",
    "Jomo Kenyatta", "Uhuru Kenyatta", "Julius Nyerere", "Kwame Nkrumah", "Jerry Rawlings",
    "John Kufuor", "Paul Kagame", "Yoweri Museveni", "Robert Mugabe", "Emmerson Mnangagwa",
    "Muhammadu Buhari", "Goodluck Jonathan", "Olusegun Obasanjo", "Patrice Lumumba",
    "Felix Tshisekedi", "Joseph Kabila", "Haile Selassie", "Abiy Ahmed", "Meles Zenawi",
    "Anwar Sadat", "Hosni Mubarak", "Leopold Senghor", "Macky Sall", "Alassane Ouattara",
    "Laurent Gbagbo", "Patrice Talon", "Hastings Banda", "Kenneth Kaunda", "Levy Mwanawasa",
    "Michael Sata", "Edgar Lungu", "Hakainde Hichilema", "Samora Machel", "Siaka Stevens",
    "Omar al-Bashir", "Hassan Sheikh", "Mohamed Siad Barre",
})


def is_public_figure(name: str) -> bool:
    """Whether a full name belongs to a real public figure and must not be used.

    Args:
        name: A full name, with or without a clinical title.

    Returns:
        `True` when the name should be replaced.
    """
    bare = name.replace("Dr. ", "").strip()
    return bare in PUBLIC_FIGURE_NAMES
