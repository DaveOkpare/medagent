"""
Which of data/assistant_identities.json's 16 `primary_market` values are
plausible for a patient of a given nationality -- used to keep
AssistantIdentity assignment (sampling/build_session_seeds.py) from pairing a
resident of one country with an app whose stated market is a DIFFERENT single
country, or a regional bloc that doesn't actually include them. A patient's
own app doesn't have to be locally-headquartered (a Pan-African or "Global
South, Africa-first" product plausibly serves anyone), but a bare-country
market ("Kenya") or a named regional bloc ("East African Community (Kenya,
Uganda, Tanzania, Rwanda)") should only pair with a patient it actually names
or geographically covers.

Deliberately loose at the edges (a West African coastal product plausibly
covers a neighboring West African country too) -- the goal is ruling out
clear, checkable mismatches (a Ugandan patient on a "South Africa"-only app),
not enforcing a precise geopolitical boundary a human reviewer would quibble
with.
"""

from typing import Dict, List, Set

# Every market string that appears in data/assistant_identities.json.
_ALWAYS_PLAUSIBLE = {"Pan-African", "Global South, Africa-first"}

_MARKET_FIT_BY_NATIONALITY: Dict[str, Set[str]] = {
    "Nigerian": {"Nigeria", "Nigeria and West Africa", "Ghana and the West African coast"},
    "Ghanaian": {"Ghana and the West African coast", "Nigeria and West Africa"},
    "Sierra Leonean": {"Ghana and the West African coast", "Nigeria and West Africa"},
    "Kenyan": {"Kenya", "East African Community (Kenya, Uganda, Tanzania, Rwanda)", "Cross-border East & Central Africa corridor"},
    "Ugandan": {"Uganda and the Great Lakes region", "East African Community (Kenya, Uganda, Tanzania, Rwanda)", "Cross-border East & Central Africa corridor"},
    "Tanzanian": {"East African Community (Kenya, Uganda, Tanzania, Rwanda)", "Cross-border East & Central Africa corridor"},
    "Rwandan": {"East African Community (Kenya, Uganda, Tanzania, Rwanda)", "Uganda and the Great Lakes region",
                "Cross-border East & Central Africa corridor"},
    "Ethiopian": {"Ethiopia and the Horn of Africa", "Horn of Africa"},
    "Somali": {"Horn of Africa", "Ethiopia and the Horn of Africa"},
    "Eritrean": {"Horn of Africa"},
    "South African": {"South Africa", "Southern African Development Community"},
    "Zimbabwean": {"Southern African Development Community"},
    "Zambian": {"Southern African Development Community"},
    "Basotho (Lesotho)": {"Southern African Development Community"},
    "Congolese (DRC)": {"Francophone West & Central Africa", "Cross-border East & Central Africa corridor"},
    "Congolese (Republic)": {"Francophone West & Central Africa", "Cross-border East & Central Africa corridor"},
    "Sudanese": {"North Africa and the Sahel", "Horn of Africa"},
    "Egyptian": {"North Africa and the Sahel"},
    "Moroccan": {"North Africa and the Sahel"},
    "Chadian": {"Francophone West & Central Africa", "North Africa and the Sahel"},
    "Nigerien": {"Francophone West & Central Africa", "North Africa and the Sahel"},
    "Malian": {"Francophone West & Central Africa", "North Africa and the Sahel"},
    "Burkinabe": {"Francophone West & Central Africa", "North Africa and the Sahel"},
    "Beninese": {"Francophone West & Central Africa", "Nigeria and West Africa"},
    "Senegalese": {"Francophone West & Central Africa"},
    "Cameroonian": {"Francophone West & Central Africa"},
    "Ivorian": {"Francophone West & Central Africa"},
    "Guinean": {"Francophone West & Central Africa", "Ghana and the West African coast"},
    "Togolese": {"Francophone West & Central Africa", "Ghana and the West African coast"},
}


def acceptable_markets_for(nationality: str) -> Set[str]:
    """Never raises -- a nationality with no explicit entry still accepts the two
    always-plausible pan-regional markets, so this degrades to 'don't flag' rather
    than 'wrongly flag' for a nationality this mapping doesn't yet cover."""
    return _MARKET_FIT_BY_NATIONALITY.get(nationality, set()) | _ALWAYS_PLAUSIBLE


def market_fits_nationality(market: str, nationality: str) -> bool:
    return market in acceptable_markets_for(nationality)
