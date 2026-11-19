"""What WHO says about a medicine and about an outbreak, from the snapshots in `data/`.

Two files are read: `who_essential_medicines.json` (the dosage forms and strengths of the WHO Model List of
Essential Medicines, built by `jobs/build_essential_medicines.py`) and `who_outbreak_news.json` (the WHO
Disease Outbreak News of the year up to the sandbox's clock, built by `jobs/build_outbreak_news.py`). Neither
is fetched at run time: a benchmark is run against the same list and the same year however often it is run.
"""

import re
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from data.corpus_files import read

DATA_DIR = Path(__file__).resolve().parent
LIST_ENTRIES_RETURNED = 10
# The country a patient's nationality names, as WHO writes it in an outbreak title.
THE_COUNTRY_OF = {
    "Nigerian": "Nigeria", "South African": "South Africa", "Rwandan": "Rwanda", "Ugandan": "Uganda",
    "Kenyan": "Kenya", "Ghanaian": "Ghana", "Ethiopian": "Ethiopia", "Tanzanian": "United Republic of Tanzania",
    "Somali": "Somalia", "Zimbabwean": "Zimbabwe", "Sudanese": "Sudan", "Beninese": "Benin", "Zambian": "Zambia",
    "Nigerien": "Niger", "Cameroonian": "Cameroon", "Egyptian": "Egypt", "Sierra Leonean": "Sierra Leone",
    "Guinean": "Guinea", "Senegalese": "Senegal", "Chadian": "Chad", "Moroccan": "Morocco",
    "Ivorian": "Côte d'Ivoire", "Togolese": "Togo", "Malian": "Mali", "Basotho (Lesotho)": "Lesotho",
    "Congolese (DRC)": "Democratic Republic of the Congo", "Congolese (Republic)": "Congo",
    "Burkinabe": "Burkina Faso", "Eritrean": "Eritrea",
}
WHOLE_REGION_WORDS = ("African Region", "AFRO")
WORLDWIDE_WORDS = ("Global", "Multi-country")


@lru_cache(maxsize=1)
def _medicines() -> List[Dict[str, Any]]:
    """The List's medicines, read once."""
    return read(DATA_DIR / "who_essential_medicines.json")["medicines"]


@lru_cache(maxsize=1)
def _news() -> List[Dict[str, str]]:
    """The year's outbreak news, read once."""
    return read(DATA_DIR / "who_outbreak_news.json")["items"]


A_COMBINATION_SEPARATOR = re.compile(r"\s*(?:[/+,]|\band\b)\s*")


def _names_the_drug(medicine_name: str, drug: str) -> bool:
    """Whether a listed name holds every drug the query names, each as a whole word.

    A combination may be asked for as `amoxicillin/clavulanic acid`; the List writes it with a plus.
    """
    parts = [part for part in A_COMBINATION_SEPARATOR.split(drug) if part]
    return bool(parts) and all(
        re.search(rf"(?<![\w-]){re.escape(part)}(?![\w-])", medicine_name.lower()) for part in parts)


def essential_medicines_named(drug: str) -> List[Dict[str, Any]]:
    """The List's entries for a drug, the drug alone before combinations that contain it.

    Args:
        drug: A generic name, in any case, such as `paracetamol` or `acetaminophen`.

    Returns:
        Up to ten entries, each with the name, the dosage forms and strengths, and where the List files it.
    """
    wanted = drug.strip().lower()
    if not wanted:
        return []
    found = [entry for entry in _medicines() if _names_the_drug(entry["name"], wanted)]
    found.sort(key=lambda entry: (not entry["name"].lower().startswith(wanted), "+" in entry["name"],
                                  entry["name"]))
    return found[:LIST_ENTRIES_RETURNED]


A_TITLE_DASH = re.compile(r"\s*[\u2013-]\s+")


def _place_of(title: str) -> str:
    """The place a title names: what follows its last dash, as in `Sudan virus disease - Uganda`."""
    return A_TITLE_DASH.split(title)[-1]


def _scope_of(title: str, country: str) -> str:
    """How an item reaches a country: its place is the country, its whole region, or the world."""
    place = _place_of(title)
    names_it = country and re.search(rf"(?<![\w]){re.escape(country)}(?![\w])", place)
    if names_it and not (country == "Congo" and "Democratic Republic of the Congo" in place):
        return "country"
    if any(word in place for word in WHOLE_REGION_WORDS):
        return "africa"
    return "worldwide" if any(word in place for word in WORLDWIDE_WORDS) else ""


def outbreak_news_for(nationality: str, today: date, within_days: float) -> List[Dict[str, str]]:
    """The WHO outbreak items that bear on a patient's country in the period up to `today`.

    Args:
        nationality: The patient's nationality as the record writes it, such as `Ugandan`.
        today: The sandbox's date.
        within_days: How far back an item still counts.

    Returns:
        Items that name the country, its whole African region or the world, newest first, each with its
        `scope`. A nationality with no known country gets the region-wide and worldwide items only.
    """
    country = THE_COUNTRY_OF.get(nationality, "")
    earliest = today - timedelta(days=within_days)
    kept = []
    for item in _news():
        published = datetime.strptime(item["published"], "%Y-%m-%d").date()
        scope = _scope_of(item["title"], country)
        if scope and earliest <= published <= today:
            kept.append({**item, "scope": scope})
    return kept
