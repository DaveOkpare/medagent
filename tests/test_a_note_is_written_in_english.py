"""A note is written in English.

Covers `let_a_note_be_written_in_english`.
"""

import re
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_note_be_written_in_english import THE_TRANSLATIONS, correct, the_note_settled

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_FRENCH_WORD = re.compile(r"\b(?:le|la|les|des|du|est|avec|pour|dans|sur|une|douleur|depuis|traitement|"
                           r"présente|fièvre|toux|patient(?:e)? (?:est|présente))\b", re.I)
MINIMUM_FRENCH_WORDS_IN_A_FRENCH_FIELD = 4


def _visit(mrn, event_index, **fields):
    return {"metadata": {"mrn_no": mrn, "event_index": event_index}, "note": {"note": dict(fields)}}


def test_a_french_field_of_a_listed_visit_is_translated():
    visit = _visit("PT000332", 9, assessment="Dermatite de contact irritante/allergique probable")
    assert the_note_settled(visit) == 1
    assert visit["note"]["note"]["assessment"].startswith("Probable irritant or allergic contact dermatitis")


def test_a_translated_field_settles_even_where_it_opens_as_the_french_one_did():
    visit = _visit("PT000332", 9)
    visit["note"]["note"]["subjective"] = THE_TRANSLATIONS[("PT000332", 9)]["subjective"][1]
    assert the_note_settled(visit) == 0


def test_another_visit_is_not_translated():
    visit = _visit("PT000001", 1, assessment="Dermatite de contact")
    assert correct({}, [visit]) == {}


def test_the_order_dose_is_the_one_the_plan_is_written_at():
    english = THE_TRANSLATIONS[("PT000020", 23)]["plan"][1]
    assert "insulin glargine 18 units" in english and "10 units" not in english


def test_every_figure_of_a_translation_is_written_with_a_point():
    for fields in THE_TRANSLATIONS.values():
        for _, english in fields.values():
            assert not re.search(r"\d,\d", english)


def test_no_stored_note_is_written_in_french():
    french = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                note = (visit.get("note") or {}).get("note")
                for field, text in (note.items() if isinstance(note, dict) else []):
                    if isinstance(text, str) and len(A_FRENCH_WORD.findall(text)) >= MINIMUM_FRENCH_WORDS_IN_A_FRENCH_FIELD:
                        french.append((mrn, visit["metadata"]["event_index"], field))
    assert french == []
