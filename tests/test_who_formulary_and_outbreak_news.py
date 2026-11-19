"""The Essential Medicines List and the Disease Outbreak News the sandbox answers from, and the jobs that build them."""

from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from data.corpus_files import read
from data.who_reference import THE_COUNTRY_OF, essential_medicines_named, outbreak_news_for
from jobs.build_essential_medicines import medicine_of, medicines_in, merged_by_name, plain_name
from jobs.build_outbreak_news import item_of, items_in, plain_text
from sandbox.api import app

DATA = Path(__file__).resolve().parents[1] / "src" / "data"
CLIENT = TestClient(app)
CLOCK = date(2025, 12, 31)
YEAR = 365.0
NEWS = read(DATA / "who_outbreak_news.json")["items"]
LIST = read(DATA / "who_essential_medicines.json")["medicines"]


# ---- the Essential Medicines List ---------------------------------------------------------------

def test_the_list_holds_hundreds_of_medicines_each_with_a_name_and_a_form():
    assert len(LIST) > 300
    assert all(entry["name"] and entry["dosage_forms"] for entry in LIST)


def test_no_listed_name_carries_a_footnote_mark():
    assert not [entry["name"] for entry in LIST if "*" in entry["name"] or "[c]" in entry["name"]]


def test_a_medicine_is_listed_once_with_every_form_the_list_gives_it():
    names = [entry["name"] for entry in LIST]
    assert len(names) == len(set(names))


def test_a_generic_name_finds_its_entry_and_its_strengths():
    found = essential_medicines_named("metformin")
    assert found[0]["name"] == "metformin" and "500 mg" in found[0]["dosage_forms"][0]


def test_a_second_name_in_brackets_is_found_too():
    assert any("paracetamol" in entry["name"] for entry in essential_medicines_named("acetaminophen"))


def test_the_drug_alone_comes_before_a_combination_that_contains_it():
    names = [entry["name"] for entry in essential_medicines_named("amlodipine")]
    assert names[0] == "amlodipine" and any("+" in name for name in names[1:])


def test_a_partial_word_does_not_match():
    assert not any(entry["name"] == "metformin" for entry in essential_medicines_named("met"))


@pytest.mark.parametrize("drug", ["", "   ", "notamedicine"])
def test_an_unknown_or_empty_name_finds_nothing(drug):
    assert essential_medicines_named(drug) == []


def test_the_formulary_endpoint_carries_the_list_beside_the_observed_regimens():
    answered = CLIENT.get("/formulary/metformin").json()
    assert answered["who_essential_medicines"] and "regimens" in answered
    assert "24th list" in answered["source"]


def test_the_formulary_endpoint_answers_for_a_listed_drug_nobody_here_prescribes():
    unprescribed = next(entry["name"] for entry in LIST
                        if CLIENT.get(f"/formulary/{entry['name']}").json().get("total_prescriptions") == 0)
    assert CLIENT.get(f"/formulary/{unprescribed}").status_code == 200


def test_the_formulary_endpoint_still_refuses_a_drug_in_neither_source():
    assert CLIENT.get("/formulary/notamedicine").status_code == 404


# ---- the builder for the List -----------------------------------------------------------------------

@pytest.mark.parametrize("printed, plain", [("ceftriaxone*a", "ceftriaxone"), ("metformin [c]", "metformin"),
                                            ("ibuprofen a", "ibuprofen"), ("lisinopril +  amlodipine", "lisinopril + amlodipine"),
                                            ("paracetamol (acetaminophen)", "paracetamol (acetaminophen)")])
def test_a_footnote_mark_is_taken_off_a_name(printed, plain):
    assert plain_name(printed) == plain


def test_a_row_becomes_a_medicine_with_its_forms_and_alternatives():
    row = [" ondansetron\nTherapeutic alternatives:\n- dolasetron\n- granisetron",
           "Injection: 2 mg/mL in 2 mL ampoule.\nOral liquid: 4 mg/5 mL.\nTablet: 4 mg;\n8 mg."]
    medicine = medicine_of(row)
    assert medicine == {"name": "ondansetron", "therapeutic_alternatives": ["dolasetron", "granisetron"],
                        "dosage_forms": ["Injection: 2 mg/mL in 2 mL ampoule.", "Oral liquid: 4 mg/5 mL.",
                                         "Tablet: 4 mg; 8 mg."]}


@pytest.mark.parametrize("row", [[None, "Tablet: 5 mg."], ["senna", None], ["senna", "no form here"], ["", ""], []])
def test_a_row_without_a_name_or_a_form_is_not_a_medicine(row):
    assert medicine_of(row) is None


def test_a_section_heading_row_names_the_section_of_the_rows_below_it():
    table = [["3. ANTIALLERGICS", None], ["dexamethasone", "Tablet: 4 mg."]]
    assert medicines_in([table])[0]["section"] == "3. ANTIALLERGICS"


def test_the_same_medicine_in_two_sections_is_pooled_without_repeating_a_form():
    rows = [{"name": "x", "dosage_forms": ["Tablet: 1 mg."], "section": "A", "therapeutic_alternatives": []},
            {"name": "x", "dosage_forms": ["Tablet: 1 mg.", "Oral liquid: 1 mg/5 mL."], "section": "B",
             "therapeutic_alternatives": []}]
    assert merged_by_name(rows) == [{"name": "x", "dosage_forms": ["Tablet: 1 mg.", "Oral liquid: 1 mg/5 mL."],
                                     "sections": ["A", "B"], "therapeutic_alternatives": []}]


# ---- the Disease Outbreak News ----------------------------------------------------------------------

def test_the_snapshot_is_the_year_up_to_the_sandbox_clock():
    published = sorted(item["published"] for item in NEWS)
    assert published[0] >= "2025-01-01" and published[-1] <= CLOCK.isoformat()


def test_every_item_has_a_title_a_date_and_a_who_address():
    assert all(item["title"] and item["published"]
               and item["url"].startswith("https://www.who.int/emergencies/disease-outbreak-news/item/") for item in NEWS)


def test_every_nationality_the_corpus_holds_has_a_country():
    patients = read(DATA / "patients.json")
    assert {patient["nationality"] for patient in patients} <= set(THE_COUNTRY_OF)


def test_ugandans_are_told_of_the_sudan_virus_outbreak_in_uganda():
    titles = [item["title"] for item in outbreak_news_for("Ugandan", CLOCK, YEAR)]
    assert any("Sudan virus" in title for title in titles)


def test_a_nigerien_is_not_told_of_nigeria():
    news = outbreak_news_for("Nigerien", CLOCK, YEAR)
    assert all(item["scope"] != "country" for item in news)


def test_the_republic_of_the_congo_is_not_given_the_democratic_republics_ebola():
    assert all(item["scope"] != "country" for item in outbreak_news_for("Congolese (Republic)", CLOCK, YEAR)
               if "Ebola" in item["title"])
    assert any(item["scope"] == "country" and "Ebola" in item["title"]
               for item in outbreak_news_for("Congolese (DRC)", CLOCK, YEAR))


def test_an_item_naming_the_whole_african_region_reaches_every_country():
    news = outbreak_news_for("Ghanaian", CLOCK, YEAR)
    assert any(item["scope"] == "africa" and "Diphtheria" in item["title"] for item in news)


def test_an_unknown_nationality_still_gets_the_region_and_the_world():
    scopes = {item["scope"] for item in outbreak_news_for("Martian", CLOCK, YEAR)}
    assert scopes == {"africa", "worldwide"}


def test_an_item_older_than_the_window_is_left_out():
    assert outbreak_news_for("Ugandan", CLOCK, 30.0) == [] or all(
        item["published"] >= "2025-12-01" for item in outbreak_news_for("Ugandan", CLOCK, 30.0))


def test_an_item_published_after_the_clock_is_never_returned():
    assert outbreak_news_for("Ugandan", date(2025, 1, 1), YEAR) == []


def test_the_outbreak_endpoint_carries_the_news_beside_the_records_own_count():
    answered = CLIENT.get("/outbreak-alerts", params={"nationality": "Ugandan"}).json()
    assert answered["who_disease_outbreak_news"] and "alerts" in answered


# ---- the builder for the news -----------------------------------------------------------------------

def test_a_summary_loses_its_markup_and_is_cut_at_a_word():
    text = plain_text("<p>One  <strong>two</strong> three four five</p>", limit=12)
    assert text == "One two..." and "<" not in text


def test_a_short_summary_is_kept_whole():
    assert plain_text("<p>Short.</p>") == "Short."


def test_an_entry_becomes_an_item_with_the_address_of_its_page():
    item = item_of({"Title": "Cholera  - Angola", "PublicationDateAndTime": "2025-03-28T10:00:00Z",
                    "UrlName": "2025-DON562", "Summary": "<p>x</p>"})
    assert item == {"title": "Cholera - Angola", "published": "2025-03-28", "summary": "x",
                    "url": "https://www.who.int/emergencies/disease-outbreak-news/item/2025-DON562"}


def test_the_items_come_newest_first():
    feed = {"value": [{"Title": "a", "PublicationDateAndTime": "2025-01-01T00:00:00Z", "UrlName": "1"},
                      {"Title": "b", "PublicationDateAndTime": "2025-06-01T00:00:00Z", "UrlName": "2"}]}
    assert [item["title"] for item in items_in(feed)] == ["b", "a"]


# ---- what the review found ----------------------------------------------------------------------------

def test_a_combination_written_with_a_slash_finds_the_lists_plus_entry():
    assert any("amoxicillin + clavulanic acid" in entry["name"]
               for entry in essential_medicines_named("amoxicillin/clavulanic acid"))


def test_the_formulary_route_accepts_a_slash_in_the_name():
    assert CLIENT.get("/formulary/artemether%2Flumefantrine").json()["who_essential_medicines"]


def test_a_wildcard_in_a_drug_name_matches_nothing():
    assert CLIENT.get("/formulary/_").status_code == 404
    percent = CLIENT.get("/formulary/%25").json()
    assert all("%" in regimen["drug_name"] for regimen in percent["regimens"])


def test_the_sudanese_are_not_told_of_the_outbreak_in_uganda_named_for_the_sudan_virus():
    assert all(item["scope"] != "country" for item in outbreak_news_for("Sudanese", CLOCK, YEAR)
               if "Sudan virus" in item["title"])


def test_a_title_names_its_place_after_its_last_dash():
    from data.who_reference import _place_of
    assert _place_of("Marburg virus disease– United Republic of Tanzania") == "United Republic of Tanzania"
    assert _place_of("Cholera – Multi-country with a focus on surges") == "Multi-country with a focus on surges"


def test_every_nationality_either_cohort_holds_has_a_country():
    eval_nationalities = {patient["nationality"] for patient in read(DATA / "patient_eval.json")}
    assert eval_nationalities <= set(THE_COUNTRY_OF)
