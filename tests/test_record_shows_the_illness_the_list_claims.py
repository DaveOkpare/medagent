"""The record shows the illness its own list and its own notes claim."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
def test_a_classification_gets_the_measurement_it_rests_on():
    from sampling.let_the_record_show_the_illness_the_list_claims import (
        AFTER_THE_EXAMINATION,
        THE_MEASUREMENT_THE_NOTE_RESTS_ON,
        settled,
    )

    patient = {"mrn_no": "PT000681", "expected_event_timeline": []}
    encounters = [{"metadata": {"event_index": 2},
                   "note": {"note": {"objective": f"BP 115/79. {AFTER_THE_EXAMINATION}"}}}]
    assert settled(patient, encounters)["the measurement its own classification rests on"] == 1
    said = encounters[0]["note"]["note"]["objective"]
    assert "Peak expiratory flow 76 % of predicted" in said
    # The replacement keeps the words it replaces, so it must not append itself again.
    assert settled(patient, encounters) == {}
    assert said.count("Peak expiratory flow") == 1
