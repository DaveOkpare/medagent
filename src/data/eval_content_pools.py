"""
Name/occupation/address/household content pools for the EVAL-ONLY patient
cohort (sampling/build_eval_patients.py) -- used to "flesh out" the structural
skeletons sample_patient_skeletons() already produces (schema-shape identical
to the main 500-patient corpus) into full PatientBiodata records, entirely
independently of the main cohort's own name pool.

Deliberately its own file, not a re-export of anything derived from
data/patients.json: the whole point of the eval cohort is zero overlap with
train, so every name here is checked against the main corpus's real name set
at generation time (see build_eval_patients.py's _unique_name) rather than
merely being drawn from a visually-different-looking pool that could still
coincidentally collide.

Covers the same top nationalities as the main corpus (for consistency with
the rest of this project's cultural-grounding work -- see data/
cultural_health_context.py) plus a few additional ones for outlier diversity.
Every (first, last) pair is a plausible, real naming pattern for that
nationality/ethnicity -- not literally real individuals.
"""

import random
from typing import Dict, List, TypedDict

from schema.patients import (
    DigitalAccessProfile,
    EducationLevel,
    HealthDecisionMaker,
    ResidenceType,
    SocioculturalContext,
    SocioeconomicStatus,
    TraditionalMedicineUse,
)


class NationalityNamePool(TypedDict):
    ethnicities: List[str]
    male_first: List[str]
    female_first: List[str]
    last: List[str]
    cities: List[str]  # "City, Region" strings for `address`
    religions: List[str]


NATIONALITY_NAME_POOLS: Dict[str, NationalityNamePool] = {
    "Nigerian": {
        "ethnicities": ["Yoruba", "Igbo", "Hausa", "Ijaw", "Edo", "Efik", "Tiv", "Urhobo"],
        "male_first": ["Tunde", "Emeka", "Ibrahim", "Chukwuemeka", "Ayodele", "Uche", "Kabiru", "Segun", "Obinna", "Musa", "Femi", "Chidubem"],
        "female_first": ["Folake", "Adaeze", "Zainab", "Ngozi", "Bimpe", "Chiamaka", "Halima", "Yetunde", "Nkechi", "Aisha", "Temitope", "Ijeoma"],
        "last": ["Adewale", "Nwachukwu", "Balogun", "Okonkwo", "Yusuf", "Ogunleye", "Eze", "Bello", "Chukwu", "Afolabi", "Musa", "Nnamdi"],
        "cities": ["Ibadan, Oyo State", "Enugu, Enugu State", "Kano, Kano State", "Port Harcourt, Rivers State", "Abeokuta, Ogun State", "Onitsha, Anambra State", "Ilorin, Kwara State", "Jos, Plateau State"],
        "religions": ["Roman Catholic", "Sunni Islam", "Pentecostal Christianity", "Celestial Church of Christ", "Anglican Christianity"],
    },
    "South African": {
        "ethnicities": ["Zulu", "Xhosa", "Tswana", "Sotho", "Afrikaner", "South African Indian"],
        "male_first": ["Thabo", "Sipho", "Lerato", "Bongani", "Mandla", "Johan", "Kagiso", "Themba"],
        "female_first": ["Nomvula", "Palesa", "Zanele", "Thandiwe", "Anika", "Precious", "Lindiwe", "Karabo"],
        "last": ["Dlamini", "Mokoena", "Botha", "Nkosi", "Van der Merwe", "Khumalo", "Mahlangu", "Naidoo"],
        "cities": ["Soweto, Gauteng", "Durban, KwaZulu-Natal", "Bloemfontein, Free State", "Port Elizabeth, Eastern Cape", "Polokwane, Limpopo", "Rustenburg, North West"],
        "religions": ["Zion Christian Church", "Dutch Reformed Church", "Roman Catholic", "Methodist Christianity", "Traditional/Ancestral Practice"],
    },
    "Kenyan": {
        "ethnicities": ["Kikuyu", "Luo", "Kalenjin", "Kamba", "Luhya"],
        "male_first": ["Kevin", "Otieno", "Kiplangat", "Mutuku", "Wafula", "Njoroge", "Kimani", "Odhiambo"],
        "female_first": ["Achieng", "Wanjiru", "Chebet", "Mueni", "Nafula", "Wambui", "Awino", "Njeri"],
        "last": ["Mwangi", "Otieno", "Kiptoo", "Muthama", "Wekesa", "Kamau", "Onyango", "Njuguna"],
        "cities": ["Nakuru, Nakuru County", "Kisumu, Kisumu County", "Eldoret, Uasin Gishu County", "Machakos, Machakos County", "Mombasa, Mombasa County"],
        "religions": ["Roman Catholic", "Anglican Christianity", "Pentecostal Christianity", "Sunni Islam", "Seventh-day Adventist"],
    },
    "Ugandan": {
        "ethnicities": ["Muganda", "Munyankole", "Musoga", "Acholi"],
        "male_first": ["Kato", "Mugisha", "Okello", "Ssemakula", "Byaruhanga", "Wasswa"],
        "female_first": ["Namutebi", "Akello", "Nabirye", "Nakato", "Kyomuhendo", "Aciro"],
        "last": ["Ssekandi", "Tumusiime", "Okot", "Nabagereka", "Byamukama", "Nakimuli"],
        "cities": ["Mbarara, Western Region", "Gulu, Northern Region", "Jinja, Eastern Region", "Mbale, Eastern Region", "Masaka, Central Region"],
        "religions": ["Roman Catholic", "Anglican Christianity", "Pentecostal Christianity", "Sunni Islam"],
    },
    "Ghanaian": {
        "ethnicities": ["Akan", "Ga", "Ewe"],
        "male_first": ["Kwame", "Kofi", "Yaw", "Kwabena", "Nii", "Kwaku"],
        "female_first": ["Ama", "Akosua", "Efua", "Adjoa", "Naa", "Abena"],
        "last": ["Mensah", "Owusu", "Asante", "Boateng", "Addo", "Ankrah"],
        "cities": ["Kumasi, Ashanti Region", "Takoradi, Western Region", "Tamale, Northern Region", "Tema, Greater Accra", "Cape Coast, Central Region"],
        "religions": ["Pentecostal Christianity", "Roman Catholic", "Methodist Christianity", "Sunni Islam"],
    },
    "Ethiopian": {
        "ethnicities": ["Amhara", "Oromo", "Tigrinya"],
        "male_first": ["Abebe", "Dawit", "Tesfaye", "Girma", "Mulugeta"],
        "female_first": ["Almaz", "Hirut", "Tigist", "Selamawit", "Fikirte"],
        "last": ["Bekele", "Alemu", "Haile", "Gebre", "Tadesse"],
        "cities": ["Bahir Dar, Amhara Region", "Adama, Oromia Region", "Mekelle, Tigray Region", "Hawassa, SNNPR"],
        "religions": ["Ethiopian Orthodox Tewahedo Christianity", "Sunni Islam", "Pentecostal Christianity"],
    },
    "Congolese (DRC)": {
        "ethnicities": ["Kongo", "Luba", "Congolese (Bangala)"],
        "male_first": ["Jean-Pierre", "Patrice", "Emmanuel", "Joseph"],
        "female_first": ["Chantal", "Beatrice", "Esperance", "Marie-Claire"],
        "last": ["Kabeya", "Mukendi", "Tshisekedi", "Ilunga"],
        "cities": ["Kananga, Kasai-Central", "Bukavu, South Kivu", "Mbandaka, Equateur"],
        "religions": ["Roman Catholic", "Pentecostal Christianity", "Kimbanguism"],
    },
    "Rwandan": {
        "ethnicities": ["Banyarwanda"],
        "male_first": ["Emmanuel", "Jean Bosco", "Eric", "Theoneste", "Fidele", "Innocent"],
        "female_first": ["Mukamana", "Claudine", "Josiane", "Immaculee", "Divine", "Chantal"],
        "last": ["Uwimana", "Habimana", "Mukandayisenga", "Niyonzima", "Bizimana", "Nsengiyumva"],
        "cities": ["Kigali, Kigali City", "Huye, Southern Province", "Musanze, Northern Province", "Rubavu, Western Province", "Nyagatare, Eastern Province"],
        "religions": ["Roman Catholic", "Protestant Christianity", "Seventh-day Adventist", "Pentecostal Christianity"],
    },
    "Tanzanian": {
        "ethnicities": ["Chagga", "Nyamwezi", "Swahili (Zanzibari)"],
        "male_first": ["Juma", "Baraka", "Msafiri", "Emmanuel"],
        "female_first": ["Neema", "Amina", "Furaha", "Zawadi"],
        "last": ["Mwakasege", "Mushi", "Kimaro", "Salum"],
        "cities": ["Arusha, Arusha Region", "Mwanza, Mwanza Region", "Dodoma, Dodoma Region", "Zanzibar City, Zanzibar"],
        "religions": ["Roman Catholic", "Sunni Islam", "Pentecostal Christianity"],
    },
    "Somali": {
        "ethnicities": ["Somali"],
        "male_first": ["Abdullahi", "Mohamed", "Hassan", "Yusuf"],
        "female_first": ["Fatuma", "Hodan", "Sagal", "Ifrah"],
        "last": ["Farah", "Ali", "Warsame", "Mohamud"],
        "cities": ["Hargeisa, Woqooyi Galbeed", "Bosaso, Bari", "Baidoa, Bay"],
        "religions": ["Sunni Islam"],
    },
    "Senegalese": {
        "ethnicities": ["Wolof", "Fulani (Peul)"],
        "male_first": ["Mamadou", "Ousmane", "Cheikh", "Ibrahima"],
        "female_first": ["Aminata", "Fatou", "Coumba", "Awa"],
        "last": ["Diop", "Ndiaye", "Fall", "Diallo"],
        "cities": ["Thies, Thies Region", "Saint-Louis, Saint-Louis Region", "Ziguinchor, Ziguinchor Region"],
        "religions": ["Sunni Islam", "Roman Catholic"],
    },
    "Egyptian": {
        "ethnicities": ["Egyptian"],
        "male_first": ["Ahmed", "Mahmoud", "Karim", "Youssef"],
        "female_first": ["Mona", "Nour", "Sara", "Yasmin"],
        "last": ["El-Sayed", "Hassan", "Ibrahim", "Farouk"],
        "cities": ["Giza, Giza Governorate", "Alexandria, Alexandria Governorate", "Luxor, Luxor Governorate"],
        "religions": ["Sunni Islam", "Coptic Orthodox Christianity"],
    },
    # Every remaining nationality LANGUAGE_NATIONALITY_PRIORS (sampling/patient.py) can produce
    # under the Phase-1 African language distribution gets its own dedicated pool here -- added
    # after a real audit finding: nationalities without an entry silently fell back to a
    # DIFFERENT country's name/city/ethnicity/religion pool (unique_name_generator's own
    # last-resort default), producing patients like "nationality: Sierra Leonean" with a
    # Ghanaian name, Ghanaian ethnicity, and a real Ghanaian city as their address -- a
    # coherence break no reviewing clinician would miss. No fallback should ever be needed now.
    "Sudanese": {
        "ethnicities": ["Sudanese Arab", "Nubian", "Beja", "Fur"],
        "male_first": ["Omar", "Khalid", "Yasin", "Musa"],
        "female_first": ["Salma", "Layla", "Nawal", "Amani"],
        "last": ["Al-Amin", "Idris", "Hamid", "Suleiman"],
        "cities": ["Omdurman, Khartoum State", "Port Sudan, Red Sea State", "Nyala, South Darfur", "Kassala, Kassala State"],
        "religions": ["Sunni Islam", "Coptic Orthodox Christianity"],
    },
    "Sierra Leonean": {
        "ethnicities": ["Temne", "Mende", "Krio", "Limba"],
        "male_first": ["Sorie", "Mohamed", "Alusine", "Foday"],
        "female_first": ["Isata", "Mariama", "Fatmata", "Adama"],
        "last": ["Kamara", "Sesay", "Bangura", "Koroma"],
        "cities": ["Bo, Southern Province", "Kenema, Eastern Province", "Makeni, Northern Province", "Freetown, Western Area"],
        "religions": ["Sunni Islam", "Roman Catholic", "Methodist Christianity"],
    },
    "Eritrean": {
        "ethnicities": ["Tigrinya", "Tigre", "Saho"],
        "male_first": ["Yonas", "Habte", "Semere", "Isaias"],
        "female_first": ["Saba", "Luwam", "Senait", "Freweini"],
        "last": ["Ghebre", "Teklai", "Woldu", "Kidane"],
        "cities": ["Keren, Anseba Region", "Massawa, Northern Red Sea", "Mendefera, Southern Region"],
        "religions": ["Eritrean Orthodox Tewahedo Christianity", "Sunni Islam"],
    },
    "Cameroonian": {
        "ethnicities": ["Bamileke", "Beti-Pahuin", "Fulani (Peul)", "Duala"],
        "male_first": ["Achille", "Ibrahim", "Etienne", "Serge"],
        "female_first": ["Brigitte", "Adiya", "Ngo", "Fatimatou"],
        "last": ["Fotso", "Mballa", "Nkeng", "Abega"],
        "cities": ["Douala, Littoral Region", "Bamenda, Northwest Region", "Garoua, North Region"],
        "religions": ["Roman Catholic", "Sunni Islam", "Presbyterian Christianity"],
    },
    "Guinean": {
        "ethnicities": ["Fulani (Peul)", "Malinke", "Susu"],
        "male_first": ["Alpha", "Mamadou", "Sekou", "Ibrahima"],
        "female_first": ["Kadiatou", "Aissatou", "Hadja", "Mariame"],
        "last": ["Diallo", "Camara", "Conde", "Toure"],
        "cities": ["Kankan, Kankan Region", "Labe, Labe Region", "Nzerekore, Nzerekore Region"],
        "religions": ["Sunni Islam", "Roman Catholic"],
    },
    "Zambian": {
        "ethnicities": ["Bemba", "Tonga", "Nyanja"],
        "male_first": ["Mwamba", "Chanda", "Bwalya", "Mulenga"],
        "female_first": ["Chola", "Natasha", "Bupe", "Mutinta"],
        "last": ["Banda", "Phiri", "Mwansa", "Zulu"],
        "cities": ["Kitwe, Copperbelt Province", "Ndola, Copperbelt Province", "Livingstone, Southern Province"],
        "religions": ["Roman Catholic", "Pentecostal Christianity", "Seventh-day Adventist"],
    },
    "Nigerien": {
        "ethnicities": ["Hausa", "Zarma-Songhai", "Fulani (Peul)", "Tuareg"],
        "male_first": ["Boubacar", "Issoufou", "Amadou", "Rabiou"],
        "female_first": ["Zeinabou", "Hadiza", "Ramatou", "Aichatou"],
        "last": ["Diori", "Moussa", "Alassane", "Sani"],
        "cities": ["Zinder, Zinder Region", "Maradi, Maradi Region", "Agadez, Agadez Region"],
        "religions": ["Sunni Islam"],
    },
    "Beninese": {
        "ethnicities": ["Fon", "Yoruba", "Bariba"],
        "male_first": ["Pascal", "Romeo", "Sefou", "Barnabe"],
        "female_first": ["Chantal", "Adjoavi", "Rachidatou", "Esperance"],
        "last": ["Houngbedji", "Adjovi", "Sacca", "Kponou"],
        "cities": ["Parakou, Borgou Department", "Abomey, Zou Department", "Porto-Novo, Oueme Department"],
        "religions": ["Roman Catholic", "Sunni Islam", "Vodun / Traditional Practice"],
    },
    "Ivorian": {
        "ethnicities": ["Akan (Baoule)", "Senufo", "Dioula"],
        "male_first": ["Kouassi", "Yao", "Adama", "Konan"],
        "female_first": ["Akissi", "Affoue", "Mariam", "Ama"],
        "last": ["Kone", "Ouattara", "Kouame", "Bamba"],
        "cities": ["Bouake, Vallee du Bandama", "Yamoussoukro, Lacs District", "San-Pedro, Bas-Sassandra"],
        "religions": ["Sunni Islam", "Roman Catholic", "Harrist Church"],
    },
    "Basotho (Lesotho)": {
        "ethnicities": ["Basotho"],
        "male_first": ["Thabo", "Teboho", "Lehlohonolo", "Mohau"],
        "female_first": ["Mpho", "Palesa", "Nthabiseng", "Litaba"],
        "last": ["Nkuebe", "Mofolo", "Ramaili", "Sekoati"],
        "cities": ["Maseru, Maseru District", "Leribe, Leribe District", "Mafeteng, Mafeteng District"],
        "religions": ["Roman Catholic", "Lesotho Evangelical Church"],
    },
    "Chadian": {
        "ethnicities": ["Sara", "Arab Chadian", "Toubou"],
        "male_first": ["Mahamat", "Idriss", "Ngarta", "Ousman"],
        "female_first": ["Achta", "Halime", "Kaltouma", "Zenaba"],
        "last": ["Deby", "Itno", "Abakar", "Moussa"],
        "cities": ["Moundou, Logone Occidental", "Sarh, Moyen-Chari", "Abeche, Ouaddai"],
        "religions": ["Sunni Islam", "Roman Catholic"],
    },
    "Zimbabwean": {
        "ethnicities": ["Shona", "Ndebele"],
        "male_first": ["Tapiwa", "Tinashe", "Farai", "Blessing"],
        "female_first": ["Rutendo", "Chiedza", "Vimbai", "Nyasha"],
        "last": ["Moyo", "Ncube", "Chikwava", "Sibanda"],
        "cities": ["Bulawayo, Bulawayo Province", "Mutare, Manicaland", "Gweru, Midlands"],
        "religions": ["Roman Catholic", "Apostolic Faith", "Methodist Christianity"],
    },
    "Namibian": {
        "ethnicities": ["Ovambo", "Herero", "Damara"],
        "male_first": ["Immanuel", "Petrus", "Uatja", "Simeon"],
        "female_first": ["Ndapewa", "Meme", "Katjijova", "Selma"],
        "last": ["Shikongo", "Nujoma", "Kavari", "Amutenya"],
        "cities": ["Windhoek, Khomas Region", "Swakopmund, Erongo Region", "Oshakati, Oshana Region"],
        "religions": ["Lutheran Christianity", "Roman Catholic"],
    },
    "Congolese (Republic)": {
        "ethnicities": ["Kongo", "Teke", "Mbochi"],
        "male_first": ["Prosper", "Destin", "Rock", "Ferdinand"],
        "female_first": ["Merveille", "Grace", "Bienvenue", "Divine"],
        "last": ["Nguesso", "Ondongo", "Moungalla", "Bemba"],
        "cities": ["Pointe-Noire, Kouilou", "Dolisie, Niari", "Brazzaville, Brazzaville"],
        "religions": ["Roman Catholic", "Pentecostal Christianity", "Kimbanguism"],
    },
    "Malian": {
        "ethnicities": ["Bambara", "Fulani (Peul)", "Songhai"],
        "male_first": ["Sekou", "Modibo", "Oumar", "Bakary"],
        "female_first": ["Kadidia", "Djeneba", "Assitan", "Fatoumata"],
        "last": ["Traore", "Keita", "Diarra", "Toure"],
        "cities": ["Sikasso, Sikasso Region", "Mopti, Mopti Region", "Segou, Segou Region"],
        "religions": ["Sunni Islam"],
    },
    "Burkinabe": {
        "ethnicities": ["Mossi", "Fulani (Peul)", "Bobo"],
        "male_first": ["Rasmane", "Boureima", "Salif", "Issa"],
        "female_first": ["Awa", "Rasmata", "Alizeta", "Kadiatou"],
        "last": ["Kabore", "Ouedraogo", "Sawadogo", "Zongo"],
        "cities": ["Bobo-Dioulasso, Hauts-Bassins", "Koudougou, Centre-Ouest", "Ouahigouya, Nord"],
        "religions": ["Sunni Islam", "Roman Catholic"],
    },
    "Moroccan": {
        "ethnicities": ["Arab-Moroccan", "Amazigh (Berber)"],
        "male_first": ["Youssef", "Karim", "Hamza", "Rachid"],
        "female_first": ["Fatima Zahra", "Salma", "Imane", "Khadija"],
        "last": ["El Idrissi", "Benali", "Chraibi", "Tazi"],
        "cities": ["Fes, Fes-Meknes", "Marrakesh, Marrakesh-Safi", "Tangier, Tanger-Tetouan"],
        "religions": ["Sunni Islam"],
    },
    "Algerian": {
        "ethnicities": ["Arab-Algerian", "Amazigh (Kabyle)"],
        "male_first": ["Amine", "Yacine", "Riad", "Karim"],
        "female_first": ["Amina", "Nour", "Lina", "Sarah"],
        "last": ["Bouzid", "Meziane", "Belkacem", "Haddad"],
        "cities": ["Oran, Oran Province", "Constantine, Constantine Province", "Annaba, Annaba Province"],
        "religions": ["Sunni Islam"],
    },
    "Togolese": {
        "ethnicities": ["Ewe", "Kabye"],
        "male_first": ["Kodjo", "Komi", "Essowe", "Yawo"],
        "female_first": ["Afiwa", "Akouvi", "Essi", "Ablavi"],
        "last": ["Lawson", "Amegan", "Tchassa", "Agbeko"],
        "cities": ["Sokode, Centrale Region", "Kara, Kara Region", "Kpalime, Plateaux Region"],
        "religions": ["Roman Catholic", "Sunni Islam"],
    },
}

_OCCUPATIONS_BY_AGE_BAND = {
    "infant": ["Not applicable (infant)"],
    "child": ["Primary school pupil", "Not yet in school"],
    "adolescent": ["Secondary school student", "Apprentice tailor", "Out-of-school youth, helps at family stall"],
    "adult": [
        "Petty trader (market stall)", "Subsistence farmer", "Motorcycle taxi (boda-boda/okada) rider",
        "Primary school teacher", "Tailor / seamstress", "Hairdresser", "Bricklayer / construction worker",
        "Domestic worker", "Security guard", "Nurse aide", "Small shop owner", "Long-distance truck driver",
        "Civil servant (local government office)", "Fisherman", "Mechanic", "Electrician",
    ],
    "elderly": ["Retired civil servant", "Retired teacher", "Subsistence farmer (semi-retired)", "No longer working, cared for by family"],
}

_MARITAL_STATUS_ADULT = ["Married (monogamous)", "Married (polygamous, second wife)", "Single, never married", "Widowed", "Divorced", "Cohabiting, not formally married"]
_MARITAL_STATUS_CHILD = ["Single (minor)"]

# Split by whether the PATIENT is the dependent (a minor, described relative to their
# parents/guardians) or the household-defining adult -- an audit found a 40-year-old
# patient assigned "Lives with grandparents while parents work in the city" (a household
# structure that only makes sense from a child's perspective), so age must gate the pool.
_HOUSEHOLD_STRUCTURES_CHILD = [
    "Nuclear family, lives with both parents and siblings",
    "Single-parent household, mother-headed",
    "Single-parent household, father-headed",
    "Lives with grandparents while parents work in the city",
    "Multigenerational extended family household",
    "One of several children in a polygamous household",
]
_HOUSEHOLD_STRUCTURES_ADULT = [
    "Nuclear family, lives with spouse and children",
    "Multigenerational extended family household, lives with own parents/in-laws",
    "Single-parent household, raising children alone",
    "Polygamous household, one of several wives/co-wives",
    "Lives alone, supported remotely by extended family",
    "Head of household, several dependents",
    "Lives with adult children who help provide care",
]


def unique_name_generator(rng: random.Random, existing_names: set) -> "callable":
    """Returns a function that draws (nationality) -> (name, sex, ethnicity) guaranteed not
    to collide with `existing_names` (the main corpus's real name set, passed in by the
    caller) or with any name already drawn in this session."""
    used = set(existing_names)

    def draw(nationality: str, sex: str) -> Dict[str, str]:
        pool = NATIONALITY_NAME_POOLS.get(nationality) or NATIONALITY_NAME_POOLS["Nigerian"]
        first_pool = pool["male_first"] if sex == "M" else pool["female_first"]
        for _ in range(200):
            first = rng.choice(first_pool)
            last = rng.choice(pool["last"])
            full = f"{first} {last}"
            if full not in used:
                used.add(full)
                return {
                    "name": full,
                    "ethnicity": rng.choice(pool["ethnicities"]),
                    "religion": rng.choice(pool["religions"]),
                    "city": rng.choice(pool["cities"]),
                }
        # Exceedingly unlikely given pool sizes vs. cohort size, but never loop forever.
        suffix = rng.randint(1000, 9999)
        full = f"{rng.choice(first_pool)} {rng.choice(pool['last'])}-{suffix}"
        used.add(full)
        return {"name": full, "ethnicity": rng.choice(pool["ethnicities"]), "religion": rng.choice(pool["religions"]), "city": rng.choice(pool["cities"])}

    return draw


def age_band(age: float) -> str:
    if age < 2:
        return "infant"
    if age < 12:
        return "child"
    if age < 18:
        return "adolescent"
    if age < 60:
        return "adult"
    return "elderly"


def sample_occupation(age: float, rng: random.Random) -> str:
    return rng.choice(_OCCUPATIONS_BY_AGE_BAND[age_band(age)])


def sample_marital_status(age: float, rng: random.Random) -> str:
    if age < 16:
        return _MARITAL_STATUS_CHILD[0]
    return rng.choice(_MARITAL_STATUS_ADULT)


def sample_household_structure(age: float, rng: random.Random) -> str:
    pool = _HOUSEHOLD_STRUCTURES_CHILD if age < 18 else _HOUSEHOLD_STRUCTURES_ADULT
    return rng.choice(pool)


def address_for(city: str) -> str:
    return city


_RESIDENCE_WEIGHTS = (0.40, 0.20, 0.25, 0.10, 0.05)
_SOCIOECONOMIC_WEIGHTS = (0.35, 0.30, 0.25, 0.10)
_EDUCATION_WEIGHTS = (0.10, 0.05, 0.25, 0.25, 0.15, 0.20)
_DECISION_MAKER_WEIGHTS = (0.45, 0.20, 0.15, 0.08, 0.05, 0.07)
_TRADITIONAL_MEDICINE_WEIGHTS = (0.35, 0.40, 0.10, 0.15)
_DEVICES = ("Smartphone", "Basic/Feature Phone", "Shared Household Phone", "Public/Cybercafe Access")
_DEVICE_WEIGHTS = (0.55, 0.20, 0.20, 0.05)
_CONNECTIVITY = ("Reliable", "Intermittent", "Very Limited / Data-Constrained")
_CONNECTIVITY_WEIGHTS = (0.45, 0.35, 0.20)
_URBAN_FACILITY_DISTANCE_KM = (0.5, 3.0)
_RURAL_FACILITY_DISTANCE_KM = (2.0, 35.0)
_CONSTRAINED_DATA_ODDS = 0.65
_COMFORTABLE_DATA_ODDS = 0.25
_LOWER_INCOME = (SocioeconomicStatus.LOW_INCOME, SocioeconomicStatus.LOWER_MIDDLE_INCOME)


def sample_sociocultural(age: float, persona: NationalityNamePool | Dict[str, str],
                         rng: random.Random) -> SocioculturalContext:
    """Draw a plausible sociocultural profile: where the patient lives, what they can afford, and how they get online.

    Args:
        age: The patient's age, which decides the household structure.
        persona: The drawn persona, read for its `ethnicity` and `religion`.
        rng: The random source.

    Returns:
        The sociocultural context.
    """
    residence = rng.choices(list(ResidenceType), weights=_RESIDENCE_WEIGHTS, k=1)[0]
    status = rng.choices(list(SocioeconomicStatus), weights=_SOCIOECONOMIC_WEIGHTS, k=1)[0]
    near, far = _URBAN_FACILITY_DISTANCE_KM if residence == ResidenceType.URBAN else _RURAL_FACILITY_DISTANCE_KM
    data_odds = _CONSTRAINED_DATA_ODDS if status in _LOWER_INCOME else _COMFORTABLE_DATA_ODDS
    digital = DigitalAccessProfile(device_type=rng.choices(_DEVICES, weights=_DEVICE_WEIGHTS, k=1)[0],
                                   connectivity_quality=rng.choices(_CONNECTIVITY, weights=_CONNECTIVITY_WEIGHTS, k=1)[0],
                                   data_cost_sensitivity=rng.random() < data_odds)
    return SocioculturalContext(
        ethnicity=persona["ethnicity"], religion=persona["religion"],
        education_level=rng.choices(list(EducationLevel), weights=_EDUCATION_WEIGHTS, k=1)[0],
        socioeconomic_status=status, residence_type=residence,
        distance_to_nearest_facility_km=round(rng.uniform(near, far), 1),
        household_structure=sample_household_structure(age, rng),
        health_decision_maker=rng.choices(list(HealthDecisionMaker), weights=_DECISION_MAKER_WEIGHTS, k=1)[0],
        traditional_medicine_use=rng.choices(list(TraditionalMedicineUse), weights=_TRADITIONAL_MEDICINE_WEIGHTS, k=1)[0],
        stigma_sensitivity=None, displacement_status=None, digital_access=digital)
