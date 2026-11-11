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
    A_DOSE_THE_SILENT_NOTE_LEAVES,
    A_HIGHLIGHT,
    A_SUMMARY_PASSAGE_SETTLED,
    COHORT_FILES,
    THE_SAME_FIGURE,
    a_hand_settles,
    the_amount_of,
    every_planned_visit,
    the_cohort_of,
    the_dose_the_record_holds,
    how_a_note_may_write,
    the_note_of,
    the_note_states,
    the_orders_named,
    the_planned_visit_of,
    the_summary_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
SUMMARY_PASSAGES_SETTLED = 16
A_DOSE_NO_NOTE_ARBITRATES = 20
# Each left-alone class, pinned so it cannot grow unnoticed. Nothing is left that the note
# settles and nothing that it leaves silent, so only the per-kilogram rules remain -- a rule in
# grams per kilogram is not an amount the order's grams can be read against.
THE_NOTE_STATES_NEITHER = 0
IT_STATES_A_RULE_AND_NOT_A_DOSE = 3
THE_NOTE_STATES_BOTH = 0
# A highlight whose drug the visit orders more than once matches one of them every
# time, so it is partial rather than wrong and never counts as a disagreement. Eight of these are
# the oxytocin bolus and infusion that `let_a_uterotonic_be_given_by_a_route_it_can_take` split
# out of one impossible row; the highlight quotes the bolus.
A_DRUG_ORDERED_MORE_THAN_ONCE = 389
# "weight 4 kg below usual" is a difference, not a weight: four summaries say it, and a first
# detector read every one as a disagreement with the chart.
A_SUMMARY_STATING_A_DIFFERENCE = (("PT000367", 22), ("PT000376", 20),
                                  ("PT000452", 2), ("PT000728", 1))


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
    """Each highlight stating a different amount from every order of its visit for that drug.

    The comparison is of amounts and not of figures, so a plan writing "ceftriaxone 2 g" against
    an order of 2000 mg is agreement and not a disagreement with an unreadable unit.
    """
    for cohort, planned, event, line in _every_highlight():
        found = A_HIGHLIGHT.match(line)
        if not found:
            continue
        same = the_orders_named(event, found.group("drug"))
        doses = [one["dosage"] for one in same if one.get("dosage") is not None]
        said = the_amount_of(float(found.group("dose")), found.group("unit"))
        amounts = [the_amount_of(one["dosage"], one.get("dosage_unit")) for one in same
                   if one.get("dosage") is not None]
        if not doses or said is None:
            continue
        if any(one is not None and said.is_the_same_dose_as(one) for one in amounts):
            continue
        yield cohort, planned, event, line, found, same, doses, float(found.group("dose"))


def test_the_roster_is_the_class_the_record_settles():
    assert len(A_SUMMARY_PASSAGE_SETTLED) == SUMMARY_PASSAGES_SETTLED
    assert len(A_DOSE_THE_SILENT_NOTE_LEAVES) == A_DOSE_NO_NOTE_ARBITRATES


def test_every_rostered_dose_is_a_visit_the_cohort_holds():
    """A roster row naming a visit that has gone would silently stop settling anything."""
    for row in A_DOSE_THE_SILENT_NOTE_LEAVES:
        profiles, chart = _cohort(the_cohort_of(row.mrn))
        the_planned_visit_of(profiles, row.mrn, row.at)
        event = next(one for one in chart[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        assert the_orders_named(event, row.drug), (row.mrn, row.at, row.drug)


def test_every_rostered_dose_is_one_no_note_arbitrates():
    """The roster is for silence. A row the note now settles is a row that should be deleted."""
    for row in A_DOSE_THE_SILENT_NOTE_LEAVES:
        _, chart = _cohort(the_cohort_of(row.mrn))
        event = next(one for one in chart[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        order = the_orders_named(event, row.drug)[0]
        assert not the_note_states(the_note_of(event), row.drug, order["dosage"],
                                   order["dosage_unit"]), (row.mrn, row.at, row.drug)


def test_every_rostered_highlight_now_states_its_order():
    for row in A_DOSE_THE_SILENT_NOTE_LEAVES:
        profiles, chart = _cohort(the_cohort_of(row.mrn))
        planned = the_planned_visit_of(profiles, row.mrn, row.at)
        event = next(one for one in chart[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        order = the_orders_named(event, row.drug)[0]
        written = planned["key_highlights"]["medication_highlights"]
        line = next(one for one in written if one.lower().startswith(row.drug.lower()))
        assert A_HIGHLIGHT.match(line)
        assert abs(float(A_HIGHLIGHT.match(line).group("dose")) - order["dosage"]) \
            <= THE_SAME_FIGURE


def test_a_hand_settles_reads_the_visit_and_the_drug():
    event = {"metadata": {"mrn_no": "PT000019", "event_index": 1}}
    assert a_hand_settles(event, "paracetamol")
    assert a_hand_settles(event, "PARACETAMOL")
    assert not a_hand_settles(event, "amoxicillin")
    assert not a_hand_settles({"metadata": {"mrn_no": "PT000019", "event_index": 2}},
                              "paracetamol")


@pytest.mark.parametrize("row", A_SUMMARY_PASSAGE_SETTLED, ids=lambda row: f"{row.mrn}-{row.was}")
def test_every_summary_figure_is_the_one_its_note_states(row):
    profiles, _ = _cohort(the_cohort_of(row.mrn))
    summary = the_planned_visit_of(profiles, row.mrn, row.at)["encounter_summary"]
    assert row.instead in summary
    assert row.was not in summary


@pytest.mark.parametrize("row", A_SUMMARY_PASSAGE_SETTLED, ids=lambda row: f"{row.mrn}-{row.was}")
def test_every_moved_summary_figure_is_one_the_record_states(row):
    """The record is the arbiter, so what the summary takes has to be the note's or the chart's."""
    profiles, chart = _cohort(the_cohort_of(row.mrn))
    event = next(one for one in chart[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    figures = [float(word) for word in row.instead.replace("(", " ").split()
               if word.replace(".", "", 1).isdigit()]
    if not figures:
        return
    # A note writes 53.0 kg as "53 kg", so each figure is looked for as the note would spell it.
    written, stored = the_note_of(event), (event.get("vitals") or {}).get("weight_kg")
    assert any(f"{figure:g}" in written or figure == stored for figure in figures), \
        (row.mrn, row.at, row.instead)


def test_no_highlight_is_left_that_its_own_note_settles():
    """The pass's own criterion, re-run over every planned visit of both cohorts."""
    left = [(planned.get("event_index"), line)
            for _, planned, event, line in _every_highlight()
            if the_dose_the_record_holds(event, line) is not None]
    assert left == []


def test_every_remaining_disagreement_is_one_of_the_classes_left_alone():
    counted = {"neither": 0, "a rule": 0, "both": 0}
    for _, _, event, _, found, same, doses, said in _disagreeing():
        planned = the_amount_of(float(found.group("dose")), found.group("unit"))
        ordered = the_amount_of(doses[0], same[0].get("dosage_unit"))
        if ordered is None or planned.kind != ordered.kind:
            counted["a rule"] += 1
        else:
            written = the_note_of(event)
            has_order = the_note_states(written, found.group("drug"), doses[0],
                                        same[0].get("dosage_unit"))
            has_plan = the_note_states(written, found.group("drug"), said, found.group("unit"))
            assert not (has_order and not has_plan), (found.group("drug"), doses[0], said)
            counted["both" if has_order and has_plan else "neither"] += 1
    assert counted == {"neither": THE_NOTE_STATES_NEITHER,
                       "a rule": IT_STATES_A_RULE_AND_NOT_A_DOSE,
                       "both": THE_NOTE_STATES_BOTH}


def test_a_dose_written_in_another_unit_is_the_same_dose():
    """Reading both sides as an amount is what settled four highlights a unit mismatch skipped."""
    for dose, unit, ordered, ordered_unit in ((400.0, "mcg", 0.4, "mg"), (2.0, "g", 2000.0, "mg"),
                                              (1.0, "g", 1000.0, "mg"), (0.5, "L", 500.0, "mL")):
        assert the_amount_of(dose, unit).is_the_same_dose_as(the_amount_of(ordered, ordered_unit))


def test_a_dose_in_another_unit_that_is_not_the_same_amount_is_a_disagreement():
    """PT000105's plan writes 0.9 g where the order and the note both hold 750 mg."""
    assert not the_amount_of(0.9, "g").is_the_same_dose_as(the_amount_of(750.0, "mg"))


def test_a_mass_is_not_a_volume_however_the_figures_compare():
    """Milligrams and millilitres are each worth one of their own kind and nothing of the other."""
    assert not the_amount_of(500.0, "mg").is_the_same_dose_as(the_amount_of(500.0, "mL"))


def test_a_per_kilogram_rule_is_not_an_amount_in_the_unit_it_names():
    """"Activated charcoal 1 g/kg" cannot be read against an order holding 17 g."""
    assert not the_amount_of(1.0, "g/kg").is_the_same_dose_as(the_amount_of(17.0, "g"))
    assert not the_amount_of(1.0, "g/kg").is_the_same_dose_as(the_amount_of(1.0, "g"))


def test_a_unit_with_no_family_compares_with_itself():
    """IU, units and a sachet have no ladder, so the figures are compared as they are written."""
    assert the_amount_of(10000.0, "IU").is_the_same_dose_as(the_amount_of(10000.0, "IU"))
    assert not the_amount_of(10000.0, "IU").is_the_same_dose_as(the_amount_of(5000.0, "IU"))


def test_a_dose_with_no_unit_at_all_is_no_amount():
    """An order holding a figure and no unit cannot be compared with anything."""
    assert the_amount_of(500.0, None) is None
    assert the_amount_of(500.0, "") is None


def test_the_slack_between_two_amounts_is_proportional():
    """A thousandth of a gram is a tenth of a milligram, and of two grams it is two."""
    assert the_amount_of(2.0, "g").is_the_same_dose_as(the_amount_of(2001.0, "mg"))
    assert not the_amount_of(2.0, "g").is_the_same_dose_as(the_amount_of(2010.0, "mg"))
    # Below a gram the proportional slack is finer than printing a figure, so the absolute
    # floor takes over: two milligrams a hundredth apart are the same printed dose.
    assert the_amount_of(1.0, "mg").is_the_same_dose_as(the_amount_of(1.0 + THE_SAME_FIGURE / 2,
                                                                     "mg"))
    assert not the_amount_of(1.0, "mg").is_the_same_dose_as(the_amount_of(1.0 + THE_SAME_FIGURE * 2,
                                                                         "mg"))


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


@pytest.mark.parametrize("mrn,at", A_SUMMARY_STATING_A_DIFFERENCE)
def test_a_summary_stating_a_difference_is_not_stating_a_weight(mrn, at):
    """"weight 4 kg below usual" is how much was lost, and says nothing about the body."""
    profiles, chart = _cohort(the_cohort_of(mrn))
    summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
    event = next(one for one in chart[mrn] if one["metadata"]["event_index"] == at)
    assert "weight 4 kg below usual" in summary
    assert (event.get("vitals") or {}).get("weight_kg") != 4.0


def test_a_summary_restating_the_chart_row_takes_its_weight():
    """Three notes quote the chart's whole row with the weight the one figure adrift."""
    for mrn, at, weight in (("PT000686", 1, 52.7), ("EV000071", 4, 58.9),
                            ("EV000130", 14, 64.5)):
        profiles, chart = _cohort(the_cohort_of(mrn))
        summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
        event = next(one for one in chart[mrn] if one["metadata"]["event_index"] == at)
        assert (event.get("vitals") or {}).get("weight_kg") == weight
        assert f"weight {weight:g} kg" in summary
        assert f"{weight:g}" in the_note_of(event)


def test_the_preterm_summary_belongs_to_the_baby_it_describes():
    """PT000388 carried PT000454's summary; its own note gives the age and the weight."""
    profiles, chart = _cohort("train")
    summary = the_planned_visit_of(profiles, "PT000388", 4)["encounter_summary"]
    event = next(one for one in chart["PT000388"] if one["metadata"]["event_index"] == 4)
    written = the_note_of(event)
    assert "now 7 weeks old" in summary and "now 3 weeks old" not in summary
    assert "Weight 4.6 kg" in summary and "Weight 2.1 kg" not in summary
    assert "is now 7 weeks old" in written
    assert (event.get("vitals") or {}).get("weight_kg") == 4.6
    # The gain is the note's own and is right, so it stays as the summary already had it.
    assert "gain 18 g/kg/day" in summary and "18" in written


def test_the_preterm_summary_does_not_start_a_supplement_already_running():
    """Its plan continues both until a year, which a seven-week-old is inside."""
    profiles, chart = _cohort("train")
    summary = the_planned_visit_of(profiles, "PT000388", 4)["encounter_summary"]
    event = next(one for one in chart["PT000388"] if one["metadata"]["event_index"] == 4)
    assert "vitamin D and iron continued through the first year" in summary
    assert "from 2 weeks" not in summary
    assert "until 1 year of age" in the_note_of(event)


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
    row = A_SUMMARY_PASSAGE_SETTLED[0]
    assert the_summary_settled({"encounter_summary": row.instead}, row) is False


def test_a_summary_whose_figure_is_gone_is_refused():
    row = A_SUMMARY_PASSAGE_SETTLED[0]
    with pytest.raises(ValueError):
        the_summary_settled({"encounter_summary": "nothing of the sort"}, row)


def test_a_planned_visit_the_cohort_lacks_is_refused():
    with pytest.raises(ValueError):
        the_planned_visit_of([], "PT000001", 1)


def test_the_cohort_is_read_off_the_record_prefix():
    assert the_cohort_of("EV000071") == "eval"
    assert the_cohort_of("PT001448") == "train"


def test_a_note_states_a_dose_written_a_thousand_apart():
    """"vitamin A 10 000 IU" is the dose the order calls 10000."""
    assert the_note_states("Vitamin A (retinol) 10 000 IU oral once daily",
                           "vitamin A (retinol)", 10000.0, "IU")
    assert the_note_states("gave 10,000 IU of vitamin A", "vitamin A", 10000.0, "IU")
    assert not the_note_states("Vitamin A 20 000 IU", "vitamin A", 10000.0, "IU")


def test_a_note_states_a_dose_in_the_unit_above_it():
    """An adult's gram is the thousand milligrams the order holds."""
    assert the_note_states("paracetamol 1 g orally q6h", "paracetamol", 1000.0, "mg")
    assert the_note_states("ceftriaxone 2 g IV once daily", "ceftriaxone", 2000.0, "mg")
    assert not the_note_states("paracetamol 2 g orally", "paracetamol", 1000.0, "mg")


def test_a_dose_below_its_unit_is_not_read_in_the_unit_above():
    """500 mg is not "0.5 g" to a note that never writes it that way."""
    assert how_a_note_may_write(500.0, "mg") == [("500", "mg")]
    assert ("1", "g") in how_a_note_may_write(1000.0, "mg")


def test_a_note_states_a_dose_through_a_non_breaking_hyphen():
    """The corpus spells co-trimoxazole with U+2011 in prose and plainly in the order."""
    written = the_note_of(
        {"note": {"note": {"plan": "oral co\u2011trimoxazole 100\u202fmg twice daily"}}})
    assert the_note_states(written, "co-trimoxazole", 100.0, "mg")


def test_a_rule_between_a_drug_and_its_dose_does_not_interrupt_the_clause():
    """A note states its own arithmetic that way, and the figure after it is still the drug's."""
    assert the_note_states(
        "Paracetamol will be continued at 15 mg/kg per dose (approximately 440 mg) orally",
        "paracetamol", 440.0, "mg")
    assert the_note_states(
        "Paracetamol will be given at approximately 14 mg per kilogram, which for him "
        "equates to 570 mg taken orally", "paracetamol", 570.0, "mg")


def test_a_clause_does_not_reach_past_another_drugs_dose():
    """"Enoxaparin continued, and ... atorvastatin 80 mg" is not an enoxaparin of eighty."""
    assert not the_note_states(
        "Enoxaparin continued, and beta-blocker (metoprolol 25 mg twice daily) and "
        "high-intensity statin (atorvastatin 80 mg nightly) were added",
        "enoxaparin", 80.0, "mg")
    assert the_note_states("Enoxaparin 60 mg subcutaneously every 12 h",
                           "enoxaparin", 60.0, "mg")


A_SUMMARY_NAMING_A_PROXY = (("PT001435", 1), ("PT001435", 2))
AS_THE_NOTES_NAME_HIM = "neighbour"


@pytest.mark.parametrize("mrn,at", A_SUMMARY_NAMING_A_PROXY)
def test_a_summary_names_the_proxy_its_own_notes_name(mrn, at):
    """Both of his notes name the neighbour who brought him, and no mother and no daughter."""
    profiles, chart = _cohort(the_cohort_of(mrn))
    summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
    written = the_note_of(next(one for one in chart[mrn]
                               if one["metadata"]["event_index"] == at))
    assert AS_THE_NOTES_NAME_HIM in written
    assert AS_THE_NOTES_NAME_HIM in summary
    for absent in ("mother", "daughter"):
        assert absent not in summary.lower(), (mrn, at, absent)
        assert absent not in written.lower(), (mrn, at, absent)


@pytest.mark.parametrize("mrn,at", A_SUMMARY_NAMING_A_PROXY)
def test_no_summary_of_his_calls_a_man_of_thirty_three_young(mrn, at):
    """Early-onset schizophrenia is a claim about an age the profile does not hold."""
    profiles, chart = _cohort(the_cohort_of(mrn))
    held = next(one for one in profiles if one["mrn_no"] == mrn)
    assert held["age"] >= 18, held["age"]
    summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
    for absent in ("early-onset", "unusually young"):
        assert absent not in summary.lower(), (mrn, at, absent)


AS_ONE_TEMPLATE_WAS_WORN_BY_TWO = (("PT001095", 1), ("PT001207", 1))
A_GRANDPARENT_IS_OLDER_BY = 40


@pytest.mark.parametrize("mrn,at", AS_ONE_TEMPLATE_WAS_WORN_BY_TWO)
def test_the_summary_names_the_relative_its_own_note_names(mrn, at):
    """Both notes say "a relative"; only the summaries said "her grandmother"."""
    profiles, chart = _cohort(the_cohort_of(mrn))
    summary = the_planned_visit_of(profiles, mrn, at)["encounter_summary"]
    written = the_note_of(next(one for one in chart[mrn]
                               if one["metadata"]["event_index"] == at))
    assert "grandmother" not in summary
    assert "relative" in summary
    assert "relative" in written


@pytest.mark.parametrize("mrn,at", AS_ONE_TEMPLATE_WAS_WORN_BY_TWO)
def test_neither_body_wearing_that_template_could_have_a_living_grandmother(mrn, at):
    """A grandmother of a woman of fifty-one would be in her nineties, which is what gave the
    template away: a toddler's accidental ingestion written onto two women in their fifties.
    """
    profiles, _ = _cohort(the_cohort_of(mrn))
    held = next(one for one in profiles if one["mrn_no"] == mrn)
    assert held["age"] + A_GRANDPARENT_IS_OLDER_BY > 90, (mrn, held["age"])
