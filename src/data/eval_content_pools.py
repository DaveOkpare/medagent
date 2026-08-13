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
from typing import Dict, List, Optional, TypedDict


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

_HOUSEHOLD_STRUCTURES = [
    "Nuclear family, lives with both parents and siblings",
    "Multigenerational extended family household",
    "Single-parent household, mother-headed",
    "Single-parent household, father-headed",
    "Polygamous household, one of several wives/co-wives",
    "Lives alone, supported remotely by extended family",
    "Lives with grandparents while parents work in the city",
    "Lives with spouse and children in a nuclear household",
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


def sample_household_structure(rng: random.Random) -> str:
    return rng.choice(_HOUSEHOLD_STRUCTURES)


def address_for(city: str) -> str:
    return city
