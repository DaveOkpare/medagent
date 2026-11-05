"""A note asserts only what its record holds.

Covers `let_a_note_assert_only_what_its_record_holds`. The checks read the record rather than the
roster: the persona's own consultation type and occupation, the dates either side of an interval,
the acuity of the episode before, and what the corpus gives for the indication.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_note_assert_only_what_its_record_holds import (
    AN_ACUITY_A_SECOND_EPISODE_TAKES,
    AN_ORDER_THE_INDICATION_REFUTES,
    A_PASSAGE_THE_RECORD_REFUTES,
    _rewritten,
    settled,
    the_acuity_settled,
    the_event_index_of,
    the_order_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# 46 records name a trade in a note their persona is not; these two are the pair the review found.
# The class is left for a pass of its own, so this pins it rather than letting it grow unnoticed.
A_TRADE_A_PERSONA_IS_NOT = 46


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def the_visit_at(chart, event_index):
    return next(one for one in chart if one["metadata"]["event_index"] == event_index)


def all_of(visit):
    return json.dumps(visit, ensure_ascii=False)


# ---- every passage ------------------------------------------------------------------------------

@pytest.mark.parametrize("row", A_PASSAGE_THE_RECORD_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.was[:18]}")
def test_the_passage_its_record_refutes_is_gone(charts, row):
    assert row.was not in all_of(the_visit_at(charts[row.mrn], row.event_index))


@pytest.mark.parametrize("row", A_PASSAGE_THE_RECORD_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.was[:18]}")
def test_the_reading_the_record_supports_is_there(charts, row):
    assert row.instead in all_of(the_visit_at(charts[row.mrn], row.event_index))


@pytest.mark.parametrize("row", A_PASSAGE_THE_RECORD_REFUTES,
                         ids=lambda row: f"{row.mrn}-{row.event_index}-{row.was[:18]}")
def test_every_row_says_what_settles_it(row):
    assert row.because and row.because[0].islower()


def test_no_replacement_contains_the_passage_it_replaces():
    """What makes the pass settle: a second run finds nothing left to rewrite."""
    for row in A_PASSAGE_THE_RECORD_REFUTES:
        assert row.was not in row.instead


# ---- the ground each repair stands on -----------------------------------------------------------

def test_the_meningitis_record_speaks_in_its_patients_own_voice(records, charts):
    """EV000488's persona settles whose voice the note is: his own."""
    patient = records["EV000488"]
    assert patient["consultation_type"] == "Patient querying for self"
    assert patient.get("proxy_details") is None
    assert patient["age"] >= 18
    written = all_of(the_visit_at(charts["EV000488"], 1))
    for a_childs_word in ("Parent reports", "refusing to feed", "The mother"):
        assert a_childs_word not in written


def test_the_meningitis_orders_were_always_an_adults(charts):
    """The review read the record as an infant's; its doses are an adult's and always were."""
    orders = {one["drug_name"]: (one["dosage"], one["dosage_unit"])
              for one in the_visit_at(charts["EV000488"], 1)["medications"]}
    assert orders["ceftriaxone"] == (2.0, "g")
    assert orders["dexamethasone"] == (10.0, "mg")
    assert orders["paracetamol"] == (1000.0, "mg")


def test_the_prosthetic_review_counts_from_the_collision_that_took_the_leg(charts):
    """181 days for the review, 301 for the collision: four months, not two years."""
    chart = charts["PT000203"]
    assert "four months after" in the_visit_at(chart, 11)["note"]["note"]["subjective"]
    assert the_visit_at(chart, 5)["metadata"]["date_offset"] == "-301 days"
    assert the_visit_at(chart, 11)["metadata"]["date_offset"] == "-181 days"


def test_the_interval_review_counts_from_the_admission_before_it(charts):
    """Its own offset is 21 months; the admission it reviews is the visit a month earlier."""
    chart = charts["PT000223"]
    assert "one month after" in the_visit_at(chart, 13)["note"]["note"]["subjective"]
    assert the_visit_at(chart, 12)["metadata"]["setting"] == "Emergency Department"
    assert the_visit_at(chart, 12)["metadata"]["date_offset"] == "-22 months"


def test_the_rwandan_record_offers_a_language_he_speaks(records, charts):
    assert (records["PT000053"]["sociocultural"]["ethnicity"]) == "Banyarwanda"
    written = json.dumps(charts["PT000053"], ensure_ascii=False)
    assert "Oromo" not in written
    assert "Kinyarwanda" in written


@pytest.mark.parametrize("key,reads", sorted(AN_ACUITY_A_SECOND_EPISODE_TAKES.items()))
def test_a_second_decompensation_is_read_as_one(charts, key, reads):
    mrn, index = key
    assert the_visit_at(charts[mrn], index)["metadata"]["acuity"] == reads[1]


@pytest.mark.parametrize("key,reads", sorted(AN_ACUITY_A_SECOND_EPISODE_TAKES.items()))
def test_the_plan_reads_the_acuity_the_visit_records(records, charts, key, reads):
    """A recorded acuity is checked against the plan's, so both move or neither does."""
    mrn, index = key
    entry = next(one for one in records[mrn]["expected_event_timeline"]
                 if one["event_index"] == index)
    assert entry["acuity"] == the_visit_at(charts[mrn], index)["metadata"]["acuity"] == reads[1]


def test_the_cirrhosis_was_already_decompensated_before_the_visit_retyped(charts):
    """The ground for the acuity: event 6 records the decompensation eight months earlier."""
    earlier = the_visit_at(charts["PT000053"], 6)
    assert any("Decompensated" in one["name"] for one in earlier["metadata"]["diagnoses"])


@pytest.mark.parametrize("row", AN_ORDER_THE_INDICATION_REFUTES, ids=lambda row: row.mrn)
def test_the_order_its_indication_takes_is_the_one_written(charts, records, row):
    visit = the_visit_at(charts[row.mrn], row.event_index)
    ordered = {one["drug_name"]: one["dosage"] for one in visit["medications"]}
    assert ordered.get(row.instead) == row.dosage
    assert row.was not in json.dumps(charts[row.mrn], ensure_ascii=False).lower()
    entry = next(one for one in records[row.mrn]["expected_event_timeline"]
                 if one["event_index"] == row.event_index)
    assert row.highlight in entry["key_highlights"]["medication_highlights"]


def test_the_drug_is_the_one_the_corpus_itself_gives_for_the_indication(charts):
    """Derived from the corpus's own choices rather than from a judgement of mine."""
    given = []
    for chart in charts.values():
        for visit in chart:
            if any("rigeminal" in one["name"] for one in visit["metadata"]["diagnoses"]):
                given += [one["drug_name"] for one in visit.get("medications") or ()]
    assert given and set(given) == {"carbamazepine"}


def test_the_tuberculosis_note_recalls_no_illness_the_record_never_held(charts):
    assert "syphilis" not in json.dumps(charts["PT000091"], ensure_ascii=False).lower()


@pytest.mark.parametrize("mrn,trade", [("PT000845", "long-haul truck driver"),
                                       ("PT000977", "retired from farming")])
def test_the_note_describes_the_life_the_persona_leads(charts, records, mrn, trade):
    assert trade in all_of(the_visit_at(charts[mrn], 1))


def test_the_truck_drivers_note_no_longer_gives_him_another_trade(records, charts):
    assert records["PT000845"]["occupation"] == "Long-haul truck driver"
    assert "marketing coordinator" not in all_of(the_visit_at(charts["PT000845"], 1))


def test_the_retired_farmers_household_is_the_one_her_persona_records(records, charts):
    assert records["PT000977"]["sociocultural"]["household_structure"] == (
        "Lives with family in a shared household")
    assert "her husband" not in all_of(the_visit_at(charts["PT000977"], 1))


# ---- an interval counted from an event the record dates -----------------------------------------

# Each visit, the admission it is an interval from, and the months the record puts between them.
AN_INTERVAL_THE_RECORD_DATES = (("PT000190", 13, 12, "one month"),
                                ("PT001080", 2, 1, "nine months"),
                                ("EV000251", 2, 1, "five months"),
                                ("PT000223", 13, 12, "one month"))


@pytest.mark.parametrize("mrn,index,admission,reads", AN_INTERVAL_THE_RECORD_DATES)
def test_the_interval_is_the_distance_the_record_puts_between_them(charts, mrn, index, admission,
                                                                   reads):
    from jobs.common.date_offsets import parse_date_offset_days_ago
    here = parse_date_offset_days_ago(the_visit_at(charts[mrn], index)["metadata"]["date_offset"])
    was = parse_date_offset_days_ago(
        the_visit_at(charts[mrn], admission)["metadata"]["date_offset"])
    months = (was - here) / 30.4
    said = {"one month": 1, "five months": 5, "nine months": 9}[reads]
    assert abs(months - said) < 1.2, (mrn, months, reads)
    assert reads in all_of(the_visit_at(charts[mrn], index))


@pytest.mark.parametrize("mrn,index,admission,reads", AN_INTERVAL_THE_RECORD_DATES)
def test_the_visit_it_counts_from_is_an_admission_or_an_attendance(charts, mrn, index, admission,
                                                                   reads):
    setting = the_visit_at(charts[mrn], admission)["metadata"]["setting"]
    assert setting.startswith(("Inpatient", "Emergency", "ICU", "Surgical")), setting


# The amputations and the fixation that carry no date anywhere, where the interval came out rather
# than being recomputed.
AN_EVENT_THE_RECORD_NEVER_DATES = (("PT000023", 11), ("PT000031", 23), ("PT000105", 7),
                                   ("PT000321", 17), ("PT000387", 20), ("EV000114", 18))


@pytest.mark.parametrize("mrn,index", AN_EVENT_THE_RECORD_NEVER_DATES)
def test_no_interval_is_claimed_for_an_event_the_record_never_dates(charts, mrn, index):
    """The event is coded only as the rehabilitation being attended, so it has no date to count
    from, and the note now says "after" or "since" rather than naming a distance."""
    import re
    written = the_visit_at(charts[mrn], index)["note"]["note"]["subjective"]
    said = re.search(r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
                     r"[\s\u202f]*(?:month|year)s?\s+after\s+(?:his|her)\s+"
                     r"(?:[a-z\u2011-]+\s+){0,3}?(?:amputation|fracture)", written, re.I)
    assert said is None, said.group(0) if said else None


# ---- the class left for its own pass ------------------------------------------------------------

TRADES = frozenset((
    "hairdresser", "marketing coordinator", "teacher", "tailor", "farmer", "driver", "nurse",
    "trader", "fisherman", "fisherwoman", "mechanic", "bricklayer", "clerk", "seamstress",
    "carpenter", "welder", "shopkeeper", "accountant", "engineer", "lawyer", "banker",
    "security guard", "domestic worker", "cleaner", "miner", "soldier", "pharmacist",
    "architect", "barber", "butcher", "baker"))
# Anchored on the claim rather than scanning back from it, so the search does not backtrack.
A_TRADE = re.compile(
    r"(?:works as|working as|employed as|year[-\u2011 ]old)[^.]{0,30}?\b("
    r"hairdresser|marketing coordinator|teacher|tailor|farmer|driver|nurse|trader|fisherman|"
    r"fisherwoman|mechanic|bricklayer|clerk|seamstress|carpenter|welder|shopkeeper|accountant|"
    r"engineer|lawyer|banker|security guard|domestic worker|cleaner|miner|soldier|pharmacist|"
    r"architect|barber|butcher|baker)\b", re.I)


def test_the_trades_a_persona_is_not_have_not_grown(charts, records):
    """46 notes name a trade their persona is not; the two the review found are no longer among."""
    found = set()
    for mrn, patient in records.items():
        own = (patient.get("occupation") or "").lower()
        elsewhere = TRADES - {one for one in TRADES if one in own}
        for visit in charts.get(mrn) or ():
            prose = " ".join(str(one) for one in visit["note"]["note"].values()).lower()
            if not any(trade in prose for trade in elsewhere):
                continue
            for said in A_TRADE.findall(prose):
                if said not in own:
                    found.add(mrn)
                    break
    assert len(found) <= A_TRADE_A_PERSONA_IS_NOT, sorted(found)
    assert not {"PT000845", "PT000977"} & found


# ---- the helpers --------------------------------------------------------------------------------

A_ROW = A_PASSAGE_THE_RECORD_REFUTES[0]


def test_a_passage_is_rewritten_wherever_it_appears_under_the_visit():
    visit = {"note": {"note": {"subjective": A_ROW.was}},
             "observation_chart": [{"nursing_note": A_ROW.was}]}
    assert the_passage_settled(visit, A_ROW) == 2
    assert visit["observation_chart"][0]["nursing_note"] == A_ROW.instead


def test_a_passage_already_settled_is_reported_once_only():
    visit = {"note": {"note": {"subjective": A_ROW.was}}}
    assert the_passage_settled(visit, A_ROW) == 1
    assert the_passage_settled(visit, A_ROW) == 0


def test_a_visit_that_does_not_hold_the_passage_is_left_alone():
    visit = {"note": {"note": {"subjective": "nothing of the sort"}}}
    assert the_passage_settled(visit, A_ROW) == 0


def test_a_bare_string_in_a_list_is_rewritten():
    visit = {"highlights": [A_ROW.was]}
    assert _rewritten(visit, A_ROW) == 1
    assert visit["highlights"] == [A_ROW.instead]


def test_an_order_the_visit_does_not_hold_is_not_invented():
    row = AN_ORDER_THE_INDICATION_REFUTES[0]
    assert the_order_settled({"medications": [{"drug_name": "paracetamol"}]}, row) is False


def test_an_order_with_no_medications_reports_nothing():
    assert the_order_settled({}, AN_ORDER_THE_INDICATION_REFUTES[0]) is False


def test_an_acuity_already_settled_is_left_alone():
    visit = {"metadata": {"event_index": 15, "acuity": "Chronic - Acute Decompensation / "
                                                       "Exacerbation"}}
    assert the_acuity_settled({"mrn_no": "PT000053"}, visit) == 0


def test_an_acuity_the_roster_does_not_name_is_left_alone():
    visit = {"metadata": {"event_index": 1, "acuity": "Acute / New Presentation"}}
    assert the_acuity_settled({"mrn_no": "PT000053"}, visit) == 0


def test_the_visit_and_the_plan_move_together():
    visit = {"metadata": {"event_index": 15, "acuity": "Acute / New Presentation"}}
    patient = {"mrn_no": "PT000053",
               "expected_event_timeline": [{"event_index": 15,
                                            "acuity": "Acute / New Presentation"}]}
    assert the_acuity_settled(patient, visit) == 2
    assert patient["expected_event_timeline"][0]["acuity"] == visit["metadata"]["acuity"]


def test_the_event_index_is_read_from_a_metadata_nested_under_the_note():
    assert the_event_index_of({"note": {"metadata": {"event_index": 7}}}) == 7


def test_a_patient_the_roster_does_not_name_is_left_alone():
    assert settled({"mrn_no": "PT000001"}, [{"metadata": {"event_index": 1}}]) == {}


def test_the_pass_reports_nothing_against_the_corpus_as_it_stands(charts, records):
    for mrn in {row.mrn for row in A_PASSAGE_THE_RECORD_REFUTES}:
        assert settled(records[mrn], charts[mrn]) == {}
