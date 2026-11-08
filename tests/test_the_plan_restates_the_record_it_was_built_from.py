"""The generator's plan restates the record the service serves.

`extract_details_context` hands a planned visit's `encounter_summary` and `key_highlights` to the
brief generator unaltered, and the viewer renders the highlights, so a figure the plan keeps after
the chart has moved reaches a reader as though it were the record. A review round reported two
corrected doses as live faults for exactly that reason.
"""

import functools
import json
import pathlib

import pytest

from sampling.let_the_plan_restate_the_record_it_was_built_from import (
    A_HIGHLIGHT,
    A_SUMMARY_FIGURE_SETTLED,
    COHORT_FILES,
    every_planned_visit,
    the_cohort_of,
    the_dose_the_record_holds,
    the_note_of,
    the_note_states,
    the_orders_named,
    the_planned_visit_of,
    the_summary_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
SUMMARY_FIGURES_THE_NOTE_SETTLES = 3
# Each left-alone class, pinned so it cannot grow unnoticed.
THE_NOTE_STATES_NEITHER = 26
THE_UNITS_DIFFER = 7
THE_NOTE_STATES_BOTH = 1
# A highlight whose drug the visit orders more than once matches one of them every
# time, so it is partial rather than wrong and never counts as a disagreement.
A_DRUG_ORDERED_MORE_THAN_ONCE = 393
# The five summaries whose figure the note supports, which the detector first reported as drift.
A_SUMMARY_THE_NOTE_SUPPORTS = (("PT000411", 7), ("PT000686", 1), ("PT000780", 1),
                               ("EV000071", 4), ("EV000130", 14))
THE_SAME_FIGURE = 0.01


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's profiles and charts once: each chart is tens of megabytes."""
    profiles_file, chart_file = COHORT_FILES[cohort]
    return (json.loads((DATA_DIR / profiles_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def _every_highlight():
    for cohort in COHORT_FILES:
        profiles, chart = _cohort(cohort)
        for planned, event in every_planned_visit(profiles, chart):
            for line in (planned.get("key_highlights") or {}).get("medication_highlights") or ():
                yield cohort, planned, event, line


def _disagreeing():
    """Each highlight whose dose differs from every order of its visit for that drug."""
    for cohort, planned, event, line in _every_highlight():
        found = A_HIGHLIGHT.match(line)
        if not found:
            continue
        same = the_orders_named(event, found.group("drug"))
        doses = [one["dosage"] for one in same if one.get("dosage") is not None]
        said = float(found.group("dose"))
        if not doses or any(abs(said - one) <= THE_SAME_FIGURE for one in doses):
            continue
        yield cohort, planned, event, line, found, same, doses, said


def test_the_roster_is_the_class_the_note_settles():
    assert len(A_SUMMARY_FIGURE_SETTLED) == SUMMARY_FIGURES_THE_NOTE_SETTLES


@pytest.mark.parametrize("row", A_SUMMARY_FIGURE_SETTLED, ids=lambda row: f"{row.mrn}-{row.was}")
def test_every_summary_figure_is_the_one_its_note_states(row):
    profiles, _ = _cohort(the_cohort_of(row.mrn))
    summary = the_planned_visit_of(profiles, row.mrn, row.at)["encounter_summary"]
    assert row.instead in summary
    assert row.was not in summary


@pytest.mark.parametrize("row", A_SUMMARY_FIGURE_SETTLED, ids=lambda row: f"{row.mrn}-{row.was}")
def test_every_moved_summary_figure_is_written_in_the_note(row):
    """The note is the arbiter, so the figure the summary takes has to be the note's."""
    profiles, chart = _cohort(the_cohort_of(row.mrn))
    event = next(one for one in chart[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    figure = row.instead.split()[-1].removesuffix("kg")
    assert figure in the_note_of(event)


def test_no_highlight_is_left_that_its_own_note_settles():
    """The pass's own criterion, re-run over every planned visit of both cohorts."""
    left = [(planned.get("event_index"), line)
            for _, planned, event, line in _every_highlight()
            if the_dose_the_record_holds(event, line) is not None]
    assert left == []


def test_every_remaining_disagreement_is_one_of_the_classes_left_alone():
    counted = {"neither": 0, "units": 0, "both": 0}
    for _, _, event, _, found, same, doses, said in _disagreeing():
        if found.group("unit") != same[0].get("dosage_unit"):
            counted["units"] += 1
        else:
            written = the_note_of(event)
            has_order = the_note_states(written, found.group("drug"), doses[0],
                                        found.group("unit"))
            has_plan = the_note_states(written, found.group("drug"), said, found.group("unit"))
            assert not (has_order and not has_plan), (found.group("drug"), doses[0], said)
            counted["both" if has_order and has_plan else "neither"] += 1
    assert counted == {"neither": THE_NOTE_STATES_NEITHER, "units": THE_UNITS_DIFFER,
                       "both": THE_NOTE_STATES_BOTH}


def test_a_drug_the_visit_orders_twice_always_matches_one_of_them():
    """The rehydration passes split one order in two; the plan kept the first and is partial."""
    matched = total = 0
    for _, _, event, line in _every_highlight():
        found = A_HIGHLIGHT.match(line)
        if not found:
            continue
        doses = [one["dosage"] for one in the_orders_named(event, found.group("drug"))
                 if one.get("dosage") is not None]
        if len(doses) < 2:
            continue
        total += 1
        matched += any(abs(float(found.group("dose")) - one) <= THE_SAME_FIGURE for one in doses)
    assert (total, matched) == (A_DRUG_ORDERED_MORE_THAN_ONCE, A_DRUG_ORDERED_MORE_THAN_ONCE)


@pytest.mark.parametrize("mrn,at", A_SUMMARY_THE_NOTE_SUPPORTS)
def test_a_summary_whose_own_note_supports_it_is_left_whole(mrn, at):
    """A detector comparing a summary against `vitals` reported seven; the note leaves two."""
    profiles, chart = _cohort(the_cohort_of(mrn))
    summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
    event = next(one for one in chart[mrn] if one["metadata"]["event_index"] == at)
    stated = [word.removesuffix("kg").rstrip() for word in summary.split("weight ")[1:]]
    assert stated
    figure = stated[0].split()[0]
    assert figure in the_note_of(event)


def test_the_admission_weight_of_a_stay_is_not_its_discharge_weight():
    """PT000780 arrives dehydrated at 54.0 kg and leaves at 56.3, and the summary says both."""
    profiles, chart = _cohort("train")
    summary = the_planned_visit_of(profiles, "PT000780", 1)["encounter_summary"]
    event = next(one for one in chart["PT000780"] if one["metadata"]["event_index"] == 1)
    assert "arrived lethargic" in summary and "weight 54.0 kg" in summary
    assert "weight 56.3 kg" in summary
    assert (event.get("vitals") or {}).get("weight_kg") == 56.3


def test_a_note_states_a_dose_in_either_order():
    assert the_note_states("ceftriaxone 500 mg once daily", "ceftriaxone", 500.0, "mg")
    assert the_note_states("gave 500 mg of ceftriaxone", "ceftriaxone", 500.0, "mg")
    assert not the_note_states("ceftriaxone 600 mg", "ceftriaxone", 500.0, "mg")


def test_a_note_states_a_dose_across_the_corpus_spacing():
    """The corpus writes a narrow no-break space between a figure and its unit."""
    assert the_note_states(the_note_of({"note": {"note": {"plan": "paracetamol 100 mg"}}}),
                           "paracetamol", 100.0, "mg")


def test_a_dose_is_not_read_across_a_sentence_end():
    assert not the_note_states("ceftriaxone once daily. Then 500 mg of something else",
                               "ceftriaxone", 500.0, "mg")


def test_a_highlight_with_no_dose_is_passed_over():
    assert the_dose_the_record_holds({"medications": []}, "IV ceftriaxone initiated") is None


def test_a_highlight_naming_no_order_is_passed_over():
    event = {"medications": [{"drug_name": "ceftriaxone", "dosage": 500.0, "dosage_unit": "mg"}]}
    assert the_dose_the_record_holds(event, "amoxicillin 250 mg twice daily") is None


def test_a_highlight_the_note_does_not_settle_is_passed_over():
    event = {"medications": [{"drug_name": "amoxicillin", "dosage": 500.0, "dosage_unit": "mg"}],
             "note": {"note": {"plan": "amoxicillin as prescribed"}}}
    assert the_dose_the_record_holds(event, "amoxicillin 250 mg twice daily") is None


def test_a_highlight_the_note_settles_is_restated_from_the_order():
    event = {"medications": [{"drug_name": "amoxicillin", "dosage": 500.0, "dosage_unit": "mg"}],
             "note": {"note": {"plan": "amoxicillin 500 mg twice daily for 5 days"}}}
    assert the_dose_the_record_holds(event, "amoxicillin 250 mg twice daily") == \
        "amoxicillin 500 mg twice daily"


def test_a_highlight_already_restated_is_not_restated_twice():
    event = {"medications": [{"drug_name": "amoxicillin", "dosage": 500.0, "dosage_unit": "mg"}],
             "note": {"note": {"plan": "amoxicillin 500 mg twice daily"}}}
    assert the_dose_the_record_holds(event, "amoxicillin 500 mg twice daily") is None


def test_the_schedule_the_plan_phrases_its_own_way_is_kept():
    event = {"medications": [{"drug_name": "enoxaparin", "dosage": 70.0, "dosage_unit": "mg",
                              "frequency": "twice daily"}],
             "note": {"note": {"plan": "enoxaparin 70 mg every 12 hours"}}}
    assert the_dose_the_record_holds(event, "enoxaparin 80 mg every 12 hours") == \
        "enoxaparin 70 mg every 12 hours"


def test_a_summary_already_written_is_not_written_twice():
    row = A_SUMMARY_FIGURE_SETTLED[0]
    assert the_summary_settled({"encounter_summary": row.instead}, row) is False


def test_a_summary_whose_figure_is_gone_is_refused():
    row = A_SUMMARY_FIGURE_SETTLED[0]
    with pytest.raises(ValueError):
        the_summary_settled({"encounter_summary": "nothing of the sort"}, row)


def test_a_planned_visit_the_cohort_lacks_is_refused():
    with pytest.raises(ValueError):
        the_planned_visit_of([], "PT000001", 1)


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000071") == "eval"
    assert the_cohort_of("PT001448") == "train"
