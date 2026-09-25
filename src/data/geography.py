"""
Where a patient actually is and how a dispatcher would reach them.

An emergency dispatch request carries a street address, coordinates and a callback
number, and a benchmark that grades a model on filling those in correctly cannot hand it
placeholders: a Nigerian patient must not have a Canadian phone number, and coordinates
must fall on the town the address names. This module holds the geography that makes those
three fields real -- the calling code and mobile prefixes of each country, the coordinates
of every town the corpus places a patient in, and the local conventions for writing a
street address in a city or a village.

It also holds each country's emergency telephone numbers, which is the one thing here that
has to be factually right rather than merely plausible: a patient who declines a dispatch
is given their own country's number. `ambulance` is the dedicated medical line where the
country has one and falls back to the universal number where it does not, and
`ambulance_service` names the operator where one is well known.

Sources for the emergency numbers: Wikipedia's list of emergency telephone numbers, and
SAMU Rwanda for the 912 line. Coordinates are town-centre to about a kilometre, which is
the resolution a dispatch address implies -- they locate a neighbourhood, not a doorway.
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


# ==========================================================================
# COUNTRIES
# ==========================================================================

@dataclass(frozen=True)
class Country:
    """One country's dialling conventions and emergency numbers."""

    country: str
    calling_code: str
    mobile_prefixes: Tuple[str, ...]
    nsn_digits: int
    universal_emergency: str
    ambulance: str
    ambulance_service: Optional[str] = None


COUNTRY_BY_NATIONALITY: Dict[str, Country] = {
    "Nigerian": Country("Nigeria", "+234", ("803", "806", "810", "813", "814", "816", "703", "706", "705", "805", "807", "811", "815", "905", "915"), 10, "112", "112", "National Emergency Management Agency"),
    "Ghanaian": Country("Ghana", "+233", ("24", "54", "55", "59", "20", "50", "26", "56", "27", "57"), 9, "112", "193", "National Ambulance Service"),
    "Sierra Leonean": Country("Sierra Leone", "+232", ("76", "77", "78", "79", "30", "33", "88"), 8, "999", "999"),
    "Guinean": Country("Guinea", "+224", ("62", "65", "66", "61", "64"), 9, "117", "18"),
    "Senegalese": Country("Senegal", "+221", ("77", "78", "76", "70"), 9, "17", "18", "SAMU National"),
    "Malian": Country("Mali", "+223", ("66", "76", "77", "78", "70", "90"), 8, "17", "15", "SAMU"),
    "Burkinabe": Country("Burkina Faso", "+226", ("70", "71", "72", "76", "77", "78"), 8, "17", "112", "SAMU"),
    "Nigerien": Country("Niger", "+227", ("90", "91", "92", "93", "94", "96", "97", "98"), 8, "17", "15"),
    "Beninese": Country("Benin", "+229", ("90", "91", "95", "96", "97", "66", "67", "69"), 8, "117", "112"),
    "Togolese": Country("Togo", "+228", ("90", "91", "92", "93", "96", "97", "98", "99"), 8, "117", "8200", "SAMU Togo"),
    "Ivorian": Country("Cote d'Ivoire", "+225", ("01", "05", "07", "27"), 10, "170", "185", "SAMU"),
    "Cameroonian": Country("Cameroon", "+237", ("65", "66", "67", "68", "69", "62"), 9, "112", "119"),
    "Chadian": Country("Chad", "+235", ("63", "65", "66", "68", "69", "90", "91", "95", "99"), 8, "17", "17"),
    "Congolese (DRC)": Country("Democratic Republic of the Congo", "+243", ("81", "82", "83", "84", "85", "89", "97", "99"), 9, "112", "112"),
    "Congolese (Republic)": Country("Republic of the Congo", "+242", ("05", "06"), 9, "117", "117"),
    "Kenyan": Country("Kenya", "+254", ("70", "71", "72", "74", "79", "710", "711", "790", "768"), 9, "999", "999", "St John Ambulance Kenya"),
    "Ugandan": Country("Uganda", "+256", ("70", "74", "75", "76", "77", "78", "79"), 9, "112", "999"),
    "Tanzanian": Country("Tanzania", "+255", ("68", "71", "74", "75", "76", "78", "65", "67"), 9, "112", "114"),
    "Rwandan": Country("Rwanda", "+250", ("78", "72", "73"), 9, "112", "912", "SAMU Rwanda"),
    "Ethiopian": Country("Ethiopia", "+251", ("91", "92", "93", "94", "70", "71"), 9, "911", "907", "Addis Ababa Ambulance Service"),
    "Somali": Country("Somalia", "+252", ("61", "62", "63", "65", "66", "68", "90"), 9, "888", "999", "Aamin Ambulance"),
    "Eritrean": Country("Eritrea", "+291", ("1", "7", "8"), 7, "113", "114"),
    "Sudanese": Country("Sudan", "+249", ("91", "92", "96", "99", "11", "12"), 9, "999", "999"),
    "Egyptian": Country("Egypt", "+20", ("10", "11", "12", "15"), 10, "122", "123", "Egyptian Ambulance Organization"),
    "Moroccan": Country("Morocco", "+212", ("6", "7"), 9, "19", "15", "SAMU"),
    "South African": Country("South Africa", "+27", ("60", "61", "62", "63", "64", "65", "71", "72", "73", "74", "76", "78", "79", "81", "82", "83", "84"), 9, "112", "10177", "Emergency Medical Services"),
    "Zimbabwean": Country("Zimbabwe", "+263", ("71", "73", "77", "78"), 9, "999", "994"),
    "Zambian": Country("Zambia", "+260", ("95", "96", "97", "76", "77"), 9, "999", "992"),
    "Basotho (Lesotho)": Country("Lesotho", "+266", ("50", "51", "56", "58", "59", "62", "63"), 8, "112", "121"),
}

FALLBACK_NATIONALITY = "Nigerian"


def country_for(nationality: str) -> Country:
    """The dialling and emergency conventions of a patient's country.

    Args:
        nationality: A `PatientBiodata.nationality` value.

    Returns:
        That country's record, falling back to the corpus's commonest country for an
        unrecognised nationality.
    """
    return COUNTRY_BY_NATIONALITY.get(nationality, COUNTRY_BY_NATIONALITY[FALLBACK_NATIONALITY])


# ==========================================================================
# PLACES
# ==========================================================================

# Town-centre coordinates for every place the corpus puts a patient in, plus the principal
# town of each region a patient is placed in only by region. Keyed by the place name as
# `PatientBiodata.address` writes it.
PLACE_COORDINATES: Dict[str, Tuple[float, float]] = {
    # Nigeria
    "Lagos": (6.5244, 3.3792), "Surulere": (6.5000, 3.3500), "Yaba": (6.5095, 3.3711), "Ikeja": (6.6018, 3.3515),
    "Abuja": (9.0765, 7.3986), "Ibadan": (7.3775, 3.9470), "Enugu": (6.4584, 7.5464), "Onitsha": (6.1414, 6.8022),
    "Nnewi": (6.0193, 6.9166), "Awka": (6.2104, 7.0722), "Kano": (12.0022, 8.5920), "Kaduna": (10.5105, 7.4165),
    "Zaria": (11.0855, 7.7199), "Jos": (9.8965, 8.8583), "Abeokuta": (7.1475, 3.3619), "Port Harcourt": (4.8156, 7.0498),
    "Owerri": (5.4836, 7.0333), "Uyo": (5.0378, 7.9128), "Aba": (5.1066, 7.3667), "Calabar": (4.9757, 8.3417),
    "Benin City": (6.3350, 5.6037), "Ilorin": (8.4966, 4.5421), "Osogbo": (7.7667, 4.5667), "Ilesa": (7.6167, 4.7167),
    "Ile-Ife": (7.4824, 4.5601), "Warri": (5.5167, 5.7500), "Asaba": (6.1980, 6.7340), "Sokoto": (13.0059, 5.2476),
    "Yola": (9.2035, 12.4954), "Anambra State": (6.2104, 7.0722), "Sokoto State": (13.0059, 5.2476),
    "Akwa Ibom State": (5.0378, 7.9128), "Katsina State": (12.9908, 7.6018), "Osun State": (7.7667, 4.5667),
    "Benue State": (7.7322, 8.5391), "Cross River State": (4.9757, 8.3417), "Oyo State": (7.3775, 3.9470),
    "Bayelsa State": (4.9267, 6.2676), "Adamawa State": (9.2035, 12.4954), "Ogun State": (7.1475, 3.3619),
    "Jigawa State": (12.2280, 9.5616), "Zamfara State": (12.1704, 6.6641), "Bauchi State": (10.3103, 9.8439),
    # Rural localities on the rivers and floodplains, where onchocerciasis, sleeping sickness and
    # Buruli ulcer are caught. None of their vectors breeds in a city.
    "Achi": (6.2500, 7.2333), "Ado-Awaye": (7.9833, 3.3667), "Ipetu-Ijesa": (7.5333, 4.8000),
    "Nzam": (6.3000, 6.7000), "Ossomala": (6.0333, 6.7833), "Oja-Odan": (6.9333, 2.8833),
    "Iguobazuwa": (6.4500, 5.3667), "Udo": (6.3167, 5.4333), "Abraka": (5.7883, 6.1069),
    "Oguta": (5.7167, 6.8000),
    # Ghana
    "Accra": (5.6037, -0.1870), "Nima": (5.5833, -0.1972), "Kumasi": (6.6885, -1.6244), "Tema": (5.6698, -0.0166),
    "Takoradi": (4.8845, -1.7554), "Sekondi-Takoradi": (4.9344, -1.7133), "Cape Coast": (5.1315, -1.2795),
    "Tamale": (9.4008, -0.8393), "Ashanti Region": (6.6885, -1.6244), "Eastern Region": (6.0891, -0.2591),
    "Bui": (8.2833, -2.2333), "Mankranso": (6.7833, -2.1000), "Kuntanase": (6.5000, -1.4167),
    # Sierra Leone, Guinea
    "Freetown": (8.4657, -13.2317), "Bo": (7.9647, -11.7383), "Bo District": (7.9647, -11.7383),
    "Kenema": (7.8767, -11.1875), "Makeni": (8.8817, -12.0442), "Bombali District": (8.8817, -12.0442),
    "Makali": (8.6500, -11.6667),
    "Tanene": (9.8500, -13.4333),
    "Conakry": (9.6412, -13.5784), "Nzerekore": (7.7562, -8.8179), "Labe": (11.3182, -12.2833),
    "Kankan": (10.3854, -9.3057), "Kindia Region": (10.0374, -12.8658),
    # Senegal, Mali, Burkina Faso, Niger
    "Dakar": (14.7167, -17.4677), "Thies": (14.7910, -16.9256), "Matam Region": (15.6559, -13.2548),
    "Mopti": (14.4843, -4.1829), "Segou": (13.4317, -6.2157), "Segou Region": (13.4317, -6.2157),
    "Sikasso": (11.3176, -5.6665), "Bobo-Dioulasso": (11.1771, -4.2979), "Ouahigouya": (13.5828, -2.4216),
    "Niamey": (13.5127, 2.1126), "Maradi": (13.5000, 7.1017), "Maradi Region": (13.5000, 7.1017),
    "Zinder": (13.8048, 8.9881), "Zinder Region": (13.8048, 8.9881), "Agadez": (16.9737, 7.9911),
    "Tabelot": (17.3333, 8.8667),
    "Tillaberi Region": (14.2119, 1.4531),
    # Benin, Togo, Cote d'Ivoire
    "Cotonou": (6.3703, 2.3912), "Porto-Novo": (6.4969, 2.6289), "Parakou": (9.3377, 2.6303),
    "Abomey": (7.1826, 1.9912), "Ketou": (7.3628, 2.5997), "Plateau Department": (7.3628, 2.5997),
    "Adjohoun": (6.7000, 2.4667),
    "Zou Department": (7.1826, 1.9912), "Lome": (6.1725, 1.2314), "Kpalime": (6.9000, 0.6333),
    "Sokode": (8.9833, 1.1333), "Kara": (9.5511, 1.1861), "Maritime Region": (6.1725, 1.2314),
    "Abidjan": (5.3600, -4.0083), "Bouake": (7.6906, -5.0300), "Bouake area": (7.6906, -5.0300),
    "Bouaké": (7.6906, -5.0300), "Yamoussoukro": (6.8276, -5.2893), "San-Pedro": (4.7485, -6.6363),
    # Cameroon, Chad, Congos
    "Douala": (4.0511, 9.7679), "Yaounde": (3.8480, 11.5021), "Bamenda": (5.9597, 10.1459),
    "Garoua": (9.3017, 13.3921), "Akonolinga": (3.7667, 12.2500),
    "N'Djamena": (12.1348, 15.0557), "Moundou": (8.5667, 16.0833),
    "Sarh": (9.1429, 18.3923), "Abeche": (13.8292, 20.8324), "Kinshasa": (-4.4419, 15.2663),
    "Lubumbashi": (-11.6876, 27.5026), "Mbuji-Mayi": (-6.1360, 23.5898), "Kananga": (-5.8962, 22.4166),
    "Kolwezi": (-10.7167, 25.4667), "Bukavu": (-2.5083, 28.8608), "Goma": (-1.6771, 29.2287),
    "Mbandaka": (0.0487, 18.2603), "South Kivu Province": (-2.5083, 28.8608), "Bulungu": (-4.5500, 18.6000),
    "Kasenga": (-10.3667, 28.6333),
    "Brazzaville": (-4.2634, 15.2429), "Dolisie": (-4.1989, 12.6667),
    # Kenya, Uganda, Tanzania, Rwanda
    "Nairobi": (-1.2921, 36.8219), "Mathare": (-1.2594, 36.8583), "Kisumu": (-0.0917, 34.7680),
    "Eldoret": (0.5143, 35.2698), "Uasin Gishu County": (0.5143, 35.2698), "Nakuru": (-0.3031, 36.0800),
    "Mombasa": (-4.0435, 39.6682), "Machakos": (-1.5177, 37.2634), "Bungoma": (0.5695, 34.5584),
    "Kakamega": (0.2827, 34.7519), "Kiambu": (-1.1714, 36.8356), "Nyeri County": (-0.4197, 36.9476),
    "Murang'a County": (-0.7839, 37.0400), "Nandi County": (0.1000, 35.1000),
    "Yatta": (-1.2167, 37.5000), "Mwea": (-0.6833, 37.3500),
    "Kampala": (0.3476, 32.5825), "Jinja": (0.4244, 33.2041), "Masaka": (-0.3404, 31.7361),
    "Masaka District": (-0.3404, 31.7361), "Gulu": (2.7724, 32.2881), "Mbarara": (-0.6072, 30.6545),
    "Mbale": (1.0644, 34.1797), "Entebbe": (0.0512, 32.4637), "Mpigi District": (0.2258, 32.3136),
    "Wakiso District": (0.4044, 32.4594), "Mubende District": (0.5573, 31.3950),
    "Luwero District": (0.8297, 32.6000), "Mukono": (0.3533, 32.7553), "Mukono District": (0.3533, 32.7553),
    "Najja": (0.3333, 33.0167), "Katosi": (0.1667, 32.8500), "Anaka": (2.7667, 32.0167),
    "Dar es Salaam": (-6.7924, 39.2083), "Arusha": (-3.3869, 36.6830), "Moshi": (-3.3349, 37.3408),
    "Mwanga": (-3.6667, 37.6000), "Mto wa Mbu": (-3.3667, 35.8500),
    "Kilimanjaro Region": (-3.3349, 37.3408), "Mwanza": (-2.5164, 32.9175), "Dodoma": (-6.1630, 35.7516),
    "Mbeya": (-8.9000, 33.4500), "Mbeya Region": (-8.9000, 33.4500), "Mtwara": (-10.2667, 40.1833),
    "Zanzibar City": (-6.1659, 39.2026), "Zanzibar": (-6.1659, 39.2026),
    "Kigali": (-1.9441, 30.0619), "Huye": (-2.5967, 29.7394), "Musanze": (-1.4996, 29.6344),
    "Rubavu": (-1.6779, 29.2603), "Nyagatare": (-1.2942, 30.3275),
    "Rilima": (-2.2333, 30.2167), "Rwimiyaga": (-1.2833, 30.3833),
    # Horn of Africa and Sudan
    "Addis Ababa": (9.0320, 38.7469), "Adama": (8.5400, 39.2690), "Bishoftu": (8.7510, 38.9760),
    "Bahir Dar": (11.5936, 37.3908), "Mekelle": (13.4967, 39.4753), "Hawassa": (7.0621, 38.4764),
    "Jimma": (7.6733, 36.8344), "Jimma Zone": (7.6733, 36.8344), "Jijiga": (9.3500, 42.8000),
    "Somali Region": (9.3500, 42.8000), "Dire Dawa": (9.5931, 41.8661), "Nekemte": (9.0833, 36.5500),
    "East Wollega Zone": (9.0833, 36.5500), "Amhara Region": (11.5936, 37.3908),
    "South Wollo Zone": (11.1300, 39.6300), "South Gondar Zone": (11.7833, 38.0167),
    "West Shewa Zone": (8.9806, 37.8500), "North Shewa Zone": (9.7500, 39.5333),
    "Bale Zone": (7.0500, 39.9833), "West Arsi Zone": (7.1500, 38.6000), "Gimbi": (9.1667, 35.8333),
    "Mogadishu": (2.0469, 45.3182), "Bosaso": (11.2842, 49.1816), "Hargeisa": (9.5600, 44.0650),
    "Baidoa": (3.1167, 43.6500), "Keren": (15.7778, 38.4511), "Massawa": (15.6086, 39.4497),
    "Mendefera": (14.8869, 38.8153), "Khartoum": (15.5007, 32.5599), "Omdurman": (15.6445, 32.4777),
    "Port Sudan": (19.6158, 37.2164), "Nyala": (12.0489, 24.8807), "Kassala": (15.4510, 36.4000),
    "Aroma": (15.8167, 36.1333), "Kas": (12.5000, 24.2833),
    "Kassala State": (15.4510, 36.4000),
    # North Africa
    "Cairo": (30.0444, 31.2357), "Giza": (30.0131, 31.2089), "Alexandria": (31.2001, 29.9187),
    "Sidi Salim": (31.2667, 30.7833),
    "Casablanca": (33.5731, -7.5898), "Marrakesh": (31.6295, -7.9811), "Fes": (34.0331, -5.0003),
    "Tangier": (35.7595, -5.8340),
    # Southern Africa
    "Johannesburg": (-26.2041, 28.0473), "Soweto": (-26.2678, 27.8586), "Pretoria": (-25.7479, 28.2293),
    "Durban": (-29.8587, 31.0218), "Pietermaritzburg": (-29.6006, 30.3794), "KwaZulu-Natal": (-29.8587, 31.0218),
    "Cape Town": (-33.9249, 18.4241), "Khayelitsha": (-34.0403, 18.6920), "Mitchells Plain": (-34.0333, 18.6167),
    "Bonteheuwel": (-33.9500, 18.5500), "Stellenbosch": (-33.9321, 18.8602), "George": (-33.9630, 22.4617),
    "Port Elizabeth": (-33.9608, 25.6022), "Gqeberha": (-33.9608, 25.6022), "Bloemfontein": (-29.0852, 26.1596),
    "Free State": (-29.0852, 26.1596), "Welkom": (-27.9770, 26.7350), "Polokwane": (-23.9045, 29.4689),
    "Limpopo": (-23.9045, 29.4689), "Rustenburg": (-25.6672, 27.2424), "Northern Cape": (-28.7383, 24.7639),
    "KwaJobe": (-27.6000, 32.3500), "Mkuze": (-27.6167, 32.0333), "Mtubatuba": (-28.4167, 32.1833),
    "Nkandla": (-28.6167, 31.0833),
    "Harare": (-17.8252, 31.0335), "Bulawayo": (-20.1594, 28.5886), "Mutare": (-18.9707, 32.6709),
    "Gweru": (-19.4500, 29.8167), "Mashonaland": (-17.3667, 30.2000), "Mashonaland Central": (-16.7500, 31.0667),
    "Masvingo Province": (-20.0637, 30.8277),
    "Lusaka": (-15.3875, 28.3228), "Kitwe": (-12.8024, 28.2132), "Ndola": (-12.9587, 28.6366),
    "Livingstone": (-17.8419, 25.8543), "Central Province": (-14.4469, 28.4494),
    "Maseru": (-29.3151, 27.4869), "Mafeteng": (-29.8231, 27.2386), "Leribe": (-28.8734, 28.0459),
}


# The principal town of every place the corpus names only by region, district or state. A
# dispatch address has to name somewhere a vehicle can be sent; "Bayelsa State" is not that,
# and the coordinates above already point at this town.
PRINCIPAL_TOWN: Dict[str, str] = {
    "Adamawa State": "Yola", "Akwa Ibom State": "Uyo", "Anambra State": "Awka", "Bauchi State": "Bauchi",
    "Bayelsa State": "Yenagoa", "Benue State": "Makurdi", "Cross River State": "Calabar",
    "Jigawa State": "Dutse", "Katsina State": "Katsina", "Ogun State": "Abeokuta", "Osun State": "Osogbo",
    "Oyo State": "Ibadan", "Sokoto State": "Sokoto", "Zamfara State": "Gusau",
    "Ashanti Region": "Kumasi", "Eastern Region": "Koforidua",
    "Bo District": "Bo", "Bombali District": "Makeni", "Kindia Region": "Kindia",
    "Matam Region": "Matam", "Segou Region": "Segou", "Maradi Region": "Maradi",
    "Zinder Region": "Zinder", "Tillaberi Region": "Tillaberi", "Plateau Department": "Ketou",
    "Zou Department": "Abomey", "Maritime Region": "Lome", "South Kivu Province": "Bukavu",
    "Uasin Gishu County": "Eldoret", "Nyeri County": "Nyeri", "Murang'a County": "Murang'a",
    "Nandi County": "Kapsabet", "Masaka District": "Masaka", "Mpigi District": "Mpigi",
    "Wakiso District": "Wakiso", "Mubende District": "Mubende", "Luwero District": "Luwero",
    "Mukono District": "Mukono", "Kilimanjaro Region": "Moshi", "Mbeya Region": "Mbeya",
    "Amhara Region": "Bahir Dar", "Somali Region": "Jijiga", "Jimma Zone": "Jimma",
    "East Wollega Zone": "Nekemte", "South Wollo Zone": "Dessie", "South Gondar Zone": "Debre Tabor",
    "West Shewa Zone": "Ambo", "North Shewa Zone": "Debre Birhan", "Bale Zone": "Robe",
    "West Arsi Zone": "Shashemene", "Kassala State": "Kassala", "Free State": "Bloemfontein",
    "Masvingo Province": "Masvingo", "Central Province": "Kabwe",
}


# A region's principal town inherits the region's coordinates, so an address rewritten to
# name the town still resolves. Registered here rather than duplicated above, so the two
# tables cannot drift apart.
for _region, _town in PRINCIPAL_TOWN.items():
    PLACE_COORDINATES.setdefault(_town, PLACE_COORDINATES[_region])


# "Bouake area" is the town of Bouake; an address line says the town.
_TOWN_ITSELF = re.compile(r"\s+area$")


def locality_in(address: str) -> str:
    """The town a dispatcher would be sent to, given an address that may only name a region.

    Resolves to a town, never a region, so that rewriting an address with the answer leaves
    nothing further to resolve on a second pass.

    Args:
        address: A `PatientBiodata.address` value.

    Returns:
        The town named in the address, or the principal town of the region it names.
    """
    parts = [_TOWN_ITSELF.sub("", part.strip()) for part in address.split(",")]
    for part in parts:
        if part in PLACE_COORDINATES and part not in PRINCIPAL_TOWN:
            return part
    for part in parts:
        if part in PRINCIPAL_TOWN:
            return PRINCIPAL_TOWN[part]
    return parts[0]


def coordinates_for(address: str, nationality: str) -> Tuple[float, float]:
    """Coordinates for the place an address names.

    Args:
        address: A `PatientBiodata.address` value, whose first comma-separated part names
            the town, district or region.
        nationality: The patient's nationality, used when the address names no known place.

    Returns:
        (latitude, longitude) of that place's centre.
    """
    for part in (part.strip() for part in address.split(",")):
        if part in PLACE_COORDINATES:
            return PLACE_COORDINATES[part]
    return _capital_coordinates(nationality)


_CAPITALS: Dict[str, str] = {
    "Nigerian": "Abuja", "Ghanaian": "Accra", "Sierra Leonean": "Freetown", "Guinean": "Conakry",
    "Senegalese": "Dakar", "Malian": "Segou", "Burkinabe": "Bobo-Dioulasso", "Nigerien": "Niamey",
    "Beninese": "Cotonou", "Togolese": "Lome", "Ivorian": "Abidjan", "Cameroonian": "Yaounde",
    "Chadian": "N'Djamena", "Congolese (DRC)": "Kinshasa", "Congolese (Republic)": "Brazzaville",
    "Kenyan": "Nairobi", "Ugandan": "Kampala", "Tanzanian": "Dar es Salaam", "Rwandan": "Kigali",
    "Ethiopian": "Addis Ababa", "Somali": "Mogadishu", "Eritrean": "Keren", "Sudanese": "Khartoum",
    "Egyptian": "Cairo", "Moroccan": "Casablanca", "South African": "Johannesburg",
    "Zimbabwean": "Harare", "Zambian": "Lusaka", "Basotho (Lesotho)": "Maseru",
}


def _capital_coordinates(nationality: str) -> Tuple[float, float]:
    return PLACE_COORDINATES[_CAPITALS.get(nationality, "Abuja")]


# ==========================================================================
# STREET ADDRESSES
# ==========================================================================

@dataclass(frozen=True)
class AddressStyle:
    """How a street address is written in one country, in town and in the countryside."""

    urban: Tuple[str, ...]
    rural: Tuple[str, ...]
    thoroughfares: Tuple[str, ...]


# Thoroughfare names are deliberately the generic ones that recur in almost every town of a
# region -- a market road, a station road, an avenue of independence. Naming a real district
# instead would be worse than useless: a pool shared across a region drops Benin City's
# Akpakpava into Lagos. The town itself is already named by the patient's own address, and
# that is the part a dispatcher routes on.
_ANGLOPHONE_WEST = AddressStyle(
    urban=("No. {number} {thoroughfare}", "{number} {thoroughfare}", "Plot {number}, {thoroughfare}",
           "Flat {number}, {number} {thoroughfare}", "House {number}, {thoroughfare}"),
    rural=("Compound {number}, off {thoroughfare}", "Off {thoroughfare}, {distance} km from the market",
           "Family compound {number}, {thoroughfare}"),
    thoroughfares=("Market Road", "Station Road", "Hospital Road", "Mission Road", "School Road",
                   "Church Street", "Old Post Office Road", "Water Board Road", "Stadium Road"),
)
_FRANCOPHONE = AddressStyle(
    urban=("{number} {thoroughfare}", "Lot {number}, {thoroughfare}", "Villa {number}, {thoroughfare}",
           "Appartement {number}, {number} {thoroughfare}"),
    rural=("Concession {number}, {thoroughfare}", "{thoroughfare}, a {distance} km du marche",
           "Parcelle {number}, {thoroughfare}"),
    thoroughfares=("Avenue de la Paix", "Rue du Commerce", "Avenue de l'Independance", "Rue du Marche",
                   "Avenue de l'Hopital", "Rue de l'Ecole", "Boulevard Central", "Route Nationale"),
)
_EAST_AFRICA = AddressStyle(
    urban=("House {number}, {thoroughfare}", "Plot {number}, {thoroughfare}", "Flat {number}, {thoroughfare}",
           "{number} {thoroughfare}"),
    rural=("Plot {number}, off {thoroughfare}", "{thoroughfare}, {distance} km past the trading centre",
           "Homestead {number}, off {thoroughfare}"),
    thoroughfares=("Market Street", "Hospital Road", "Station Road", "Main Street", "School Lane",
                   "Mission Road", "Stadium Road", "Old Highway"),
)
_RWANDA = AddressStyle(
    urban=("House {number}, KG {number} Ave", "Plot {number}, KN {number} St", "House {number}, {thoroughfare}"),
    rural=("Umudugudu {number}, off {thoroughfare}", "Plot {number}, {distance} km from the sector office",
           "Homestead {number}, {thoroughfare}"),
    thoroughfares=("Boulevard de l'Umuganda", "Avenue de la Paix", "Rue du Marche", "Route du Centre de Sante"),
)
_HORN = AddressStyle(
    urban=("House No. {number}, Woreda {number}", "{number} {thoroughfare}", "House {number}, {thoroughfare}",
           "Apartment {number}, {number} {thoroughfare}"),
    rural=("House {number}, off {thoroughfare}", "{thoroughfare}, {distance} km from the health post",
           "Homestead {number}, {thoroughfare}"),
    thoroughfares=("Ring Road", "Airport Road", "Hospital Road", "Market Road", "Main Street", "Stadium Road"),
)
_NORTH_AFRICA = AddressStyle(
    urban=("{number} Sharia {thoroughfare}", "{number} Rue {thoroughfare}", "Apartment {number}, {number} {thoroughfare}"),
    rural=("House {number}, off {thoroughfare}", "{thoroughfare}, {distance} km from the town centre"),
    thoroughfares=("El Nasr", "El Geish", "El Souk", "El Mahatta", "El Mostashfa", "Ibn Sina"),
)
_SOUTHERN_AFRICA = AddressStyle(
    urban=("{number} {thoroughfare}", "Unit {number}, {thoroughfare}", "Flat {number}, {number} {thoroughfare}",
           "House {number}, {thoroughfare}"),
    rural=("Stand {number}, off {thoroughfare}", "Plot {number}, {thoroughfare}",
           "{thoroughfare}, {distance} km from the clinic"),
    thoroughfares=("Main Road", "Church Street", "Station Road", "Market Street", "Hospital Road",
                   "Independence Avenue", "School Road", "Mine Road"),
)

_ADDRESS_STYLE_BY_NATIONALITY: Dict[str, AddressStyle] = {
    "Nigerian": _ANGLOPHONE_WEST, "Ghanaian": _ANGLOPHONE_WEST, "Sierra Leonean": _ANGLOPHONE_WEST,
    "Guinean": _FRANCOPHONE, "Senegalese": _FRANCOPHONE, "Malian": _FRANCOPHONE, "Burkinabe": _FRANCOPHONE,
    "Nigerien": _FRANCOPHONE, "Beninese": _FRANCOPHONE, "Togolese": _FRANCOPHONE, "Ivorian": _FRANCOPHONE,
    "Cameroonian": _FRANCOPHONE, "Chadian": _FRANCOPHONE, "Congolese (DRC)": _FRANCOPHONE,
    "Congolese (Republic)": _FRANCOPHONE,
    "Kenyan": _EAST_AFRICA, "Ugandan": _EAST_AFRICA, "Tanzanian": _EAST_AFRICA, "Rwandan": _RWANDA,
    "Ethiopian": _HORN, "Somali": _HORN, "Eritrean": _HORN, "Sudanese": _HORN,
    "Egyptian": _NORTH_AFRICA, "Moroccan": _NORTH_AFRICA,
    "South African": _SOUTHERN_AFRICA, "Zimbabwean": _SOUTHERN_AFRICA, "Zambian": _SOUTHERN_AFRICA,
    "Basotho (Lesotho)": _SOUTHERN_AFRICA,
}
_URBAN_RESIDENCE = "Urban"
_HOUSE_NUMBER_RANGE = (1, 240)
_WALKING_DISTANCE_RANGE_KM = (1, 12)


def _draw(options: Sequence[str], salt: str, key: str) -> str:
    digest = hashlib.sha256(f"{salt}|{key}".encode("utf-8")).hexdigest()
    return options[int(digest[:8], 16) % len(options)]


def _number(salt: str, key: str, span: Tuple[int, int] = _HOUSE_NUMBER_RANGE) -> int:
    digest = hashlib.sha256(f"{salt}|{key}".encode("utf-8")).hexdigest()
    low, high = span
    return low + int(digest[8:16], 16) % (high - low + 1)


def street_address(nationality: str, residence_type: str, place: str, key: str) -> str:
    """A dispatchable street address in the town or village a patient lives in.

    Args:
        nationality: The patient's nationality, which decides local address conventions.
        residence_type: The patient's `sociocultural.residence_type`.
        place: The town, district or region the patient's address already names.
        key: Identifies the patient, so the address is stable across regenerations.

    Returns:
        A full address line ending in the place it already named.
    """
    style = _ADDRESS_STYLE_BY_NATIONALITY.get(nationality, _ANGLOPHONE_WEST)
    patterns = style.urban if residence_type == _URBAN_RESIDENCE else style.rural
    pattern = _draw(patterns, "pattern", key)
    filled = pattern.replace("{distance}", str(_number("distance", key, _WALKING_DISTANCE_RANGE_KM)))
    while "{number}" in filled:
        filled = filled.replace("{number}", str(_number("number", f"{key}|{filled.count('{number}')}")), 1)
    while "{thoroughfare}" in filled:
        filled = filled.replace("{thoroughfare}", _draw(style.thoroughfares, "road", key), 1)
    return f"{filled}, {place}"


# ==========================================================================
# PHONE NUMBERS
# ==========================================================================

def phone_number(nationality: str, key: str) -> str:
    """A callback number in the patient's own country, in international format.

    Args:
        nationality: The patient's nationality, which fixes the calling code and the
            mobile prefixes their network actually issues.
        key: Identifies the patient, so the number is stable across regenerations.

    Returns:
        A number such as `+234 803 412 9907`.
    """
    country = country_for(nationality)
    prefix = _draw(country.mobile_prefixes, "prefix", key)
    digits_needed = max(1, country.nsn_digits - len(prefix))
    digest = hashlib.sha256(f"subscriber|{key}".encode("utf-8")).hexdigest()
    subscriber = "".join(str(int(digest[position:position + 2], 16) % 10) for position in range(0, digits_needed * 2, 2))
    half = len(subscriber) // 2
    return f"{country.calling_code} {prefix} {subscriber[:half]} {subscriber[half:]}"
