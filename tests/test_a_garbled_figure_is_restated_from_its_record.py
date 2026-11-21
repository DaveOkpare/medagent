"""A garbled figure is restated from the record around it.

Covers `let_a_garbled_figure_be_restated_from_its_record`.
"""

import re
from pathlib import Path

from data.corpus_files import read
from sampling.correct_each_record import as_the_corpus_spells_it, rewritten_by_hand
from sampling.let_a_garbled_figure_be_restated_from_its_record import THE_ROWS, correct

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(mrn, event_index, text):
    return {"metadata": {"mrn_no": mrn, "event_index": event_index}, "note": {"note": {"daily_notes": text}}}


def test_a_sentence_is_matched_whatever_space_and_hyphen_the_corpus_wrote():
    pattern = as_the_corpus_spells_it("metronidazole 9718 mg every 8 hours, de-escalated")
    assert pattern.search("metronidazole 9718 mg every 8 hours, de‑escalated")
    assert not pattern.search("metronidazole 9719 mg every 8 hours, de-escalated")


def test_a_garbled_dose_is_written_as_the_order_holds_it_wherever_it_occurs():
    visit = _visit("PT000491", 7, "metronidazole 9718 mg every eight hours; then metronidazole 9718 mg IV")
    assert correct({}, [visit]) == {"garbled figures restated": 1}
    assert visit["note"]["note"]["daily_notes"] == "metronidazole 150 mg every eight hours; then metronidazole 150 mg IV"


def test_a_range_is_written_between_its_neighbours():
    visit = _visit("PT000300", 2, "Afebrile, HR 85‑45 bpm, BP 108‑62/65‑68 mmHg, RR 18")
    correct({}, [visit])
    assert re.search(r"HR 85.95 bpm, BP 104.108/62.68 mmHg", visit["note"]["note"]["daily_notes"])


def test_the_same_words_in_another_visit_are_left_alone():
    visit = _visit("PT000001", 1, "metronidazole 9718 mg")
    assert rewritten_by_hand({}, visit, THE_ROWS) == 0


def test_a_second_run_changes_nothing():
    visits = [_visit("EV000486", 1, "to normotensive values (130/120 mmHg) and PR 70")]
    assert correct({}, visits) == {"garbled figures restated": 1}
    assert correct({}, visits) == {}


def test_a_timeline_entry_that_quotes_the_figure_follows_where_asked():
    entry = {"event_index": 1, "encounter_summary": "BP had risen to 63/60 mmHg"}
    patient = {"expected_event_timeline": [entry]}
    rewritten_by_hand(patient, _visit("PT001244", 1, ""), THE_ROWS, include_timeline=True)
    assert entry["encounter_summary"] == "BP had risen to 104/64 mmHg"


def test_no_stored_note_still_holds_a_garbled_figure_of_the_six():
    garbled = (re.compile(r"metronidazole 9718"), re.compile(r"increased to 35.mg"), re.compile(r"\b63/60\b"),
               re.compile(r"130/120"), re.compile(r"85.45 bpm"), re.compile(r"(?:66/70|73/60|66/68|69/72)"))
    found = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                text = str((visit.get("note") or {}).get("note"))
                found += [(mrn, visit["metadata"]["event_index"], p.pattern) for p in garbled if p.search(text)]
    assert found == []
