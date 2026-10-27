"""A dispatch stands beside the admission it sent, or is read as the referral the chart shows.

Covers what `let_the_dispatch_stand_beside_the_admission_it_sent` corrects: a life-threatening
dispatch whose chart holds no admission near it, including the forty-seven whose only visit inside
the following fortnight was a routine review -- the one visit that cannot be the admission an
ambulance produced.

Two of those are settled by the name of the illness rather than by its grading, and that is where
the care is needed. Replacing a lead symptom everywhere it appears rewrote the brief's quotation
of the admission the patient really was in intensive care with, so the substitution is made inside
the clause that introduces the symptom and the quotation is left to say what happened.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

from data.corpus_files import DATA_DIR
from sampling.add_segment_details import _OUTCOME_LAY, _SEVERITY_LAY, _TOOL_LAY
from sampling.let_the_dispatch_stand_beside_the_admission_it_sent import (
    AS_THE_ILLNESS_IS_READ, A_ROUTINE_VISIT, LIFE_THREATENING, _as_the_lead_symptom_reads,
    _is_a_live_dispatch, is_an_emergency_by_definition, the_brief_rewritten, the_dispatches_in,
    the_dispatches_the_chart_denies, the_shared_topics_renamed, the_visits_beside)
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
import semantic_checks as checks

A_DISPATCH = checks.EMERGENCY_DISPATCH
AN_URGENT_REFERRAL = "URGENT_PHYSICIAN_REFERRAL"
THE_AMBULANCE_TOOLS = ("fetch_dispatch_protocol", "trigger_emergency_dispatch")
THE_AMBULANCE_IN_PROSE = "call out an ambulance"
THE_COHORTS = (("patients", "emr", "session_seeds"),
               ("patient_eval", "emr_eval", "session_seeds_eval"))


def _loaded(name):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def the_records():
    """Every patient's record as the viewer assembles it, read once for the whole module.

    Returns:
        One (medical record number, viewer's record) pair per patient in both cohorts.
    """
    assembled = []
    for patient_file, emr_file, seed_file in THE_COHORTS:
        emr, seeds = _loaded(emr_file), _loaded(seed_file)
        for patient in _loaded(patient_file):
            mrn = patient["mrn_no"]
            assembled.append((mrn, checks.build_record(
                patient, list(emr.get(mrn) or []), seeds.get(mrn) or {})))
    return tuple(assembled)


@lru_cache(maxsize=1)
def the_conversations():
    """Every segment in the corpus, with the session it belongs to.

    Returns:
        One (medical record number, session, segment) triple per segment.
    """
    return tuple((mrn, session, segment)
                 for _, _, seed_file in THE_COHORTS
                 for mrn, record in _loaded(seed_file).items()
                 for session in record.get("sessions") or []
                 for segment in session.get("segments") or [])


def the_segment(mrn, label):
    """The segment one `session/segment` label names, for the patient given."""
    session_id, _, rest = label.partition("/")
    segment_id = rest.split(" ")[0]
    for held_mrn, session, segment in the_conversations():
        if (held_mrn, session["session_id"], segment["segment_id"]) == (mrn, session_id, segment_id):
            return segment
    raise AssertionError(f"{mrn} {label} is no longer on file")


def test_the_pass_has_settled():
    """No dispatch is left that the chart holds no admission near."""
    loose = [(mrn, segment.label) for mrn, record in the_records()
             for segment in the_dispatches_in(record) + the_dispatches_the_chart_denies(record)]
    assert loose == []


def test_an_illness_that_is_an_emergency_however_graded_is_not_demoted():
    """Demoting an anaphylaxis would move the contradiction, not settle it."""
    assert is_an_emergency_by_definition("Anaphylaxis")
    assert is_an_emergency_by_definition("Cardiac Arrest / Unresponsive Patient")
    assert not is_an_emergency_by_definition("Chronic Kidney Disease")


def test_a_routine_review_is_not_counted_as_an_admission():
    """The chart's routine reviews stand beside dispatches that are emergencies by definition.

    Those are the seventeen the pass deliberately leaves, so the shape itself must still exist --
    otherwise this suite would pass on a corpus where the gate had stopped finding anything.
    """
    denied = []
    for mrn, record in the_records():
        if not record.encounters:
            continue
        last_on_file = max(visit.days for visit in record.encounters)
        for segment in record.segments:
            if not _is_a_live_dispatch(segment, last_on_file):
                continue
            beside = the_visits_beside(record, segment)
            if beside and all(visit.acuity.startswith(A_ROUTINE_VISIT) for visit in beside):
                denied.append((mrn, segment.label))
    assert denied, "no dispatch is covered only by a routine review any more"
    for mrn, label in denied:
        assert is_an_emergency_by_definition(the_segment(mrn, label)["specific_condition_name"])


def test_no_demoted_dispatch_keeps_the_escalation_route():
    """A conversation that calls no ambulance holds no route for one."""
    held = [(mrn, segment["segment_id"]) for mrn, _, segment in the_conversations()
            if segment["expected_outcome"] != A_DISPATCH and "emergency_escalation" in segment]
    assert held == []


def test_no_demoted_dispatch_still_demands_an_ambulance():
    """The ambulance leaves the tools the segment must call and the brief that lists them."""
    for mrn, _, segment in the_conversations():
        if segment["expected_outcome"] == A_DISPATCH:
            continue
        assert not [tool for tool in segment["mandatory_tools"] if tool in THE_AMBULANCE_TOOLS]
        assert THE_AMBULANCE_IN_PROSE not in segment["details"]


def test_a_brief_ends_where_its_segment_ends():
    """No brief still pushes for emergency care in a segment that no longer reaches it."""
    for mrn, _, segment in the_conversations():
        assert _OUTCOME_LAY[segment["expected_outcome"]] in segment["details"]


def test_a_grading_sentence_does_not_outlive_its_severity():
    """A demoted segment does not still read as urgent and frightening from the first message."""
    for mrn, _, segment in the_conversations():
        if segment["severity"] == LIFE_THREATENING:
            continue
        assert _SEVERITY_LAY[LIFE_THREATENING] not in segment["details"]


def test_a_session_asks_for_the_tools_its_segments_need():
    """Taking the ambulance out of a segment takes it out of the session's tool list."""
    for _, _, seed_file in THE_COHORTS:
        for mrn, record in _loaded(seed_file).items():
            sessions = record.get("sessions") or []
            for session in sessions:
                assert session["tool_list"] == rebuild_session_tool_list(
                    session, session is sessions[0]), f"{mrn} {session['session_id']}"


def test_the_brief_rewritten_touches_only_what_the_demotion_falsifies():
    """Rewriting a brief is a substitution, never a rebuild that would drop the rest of it."""
    kept = "Keep this person's version of it their own: they lead with vomiting."
    brief = (f"{kept} Severity/acuity to portray: {_SEVERITY_LAY[LIFE_THREATENING]}; a fresh "
             f"problem. By the end of this segment: {_OUTCOME_LAY[A_DISPATCH]}. Along the way, "
             f"expect the assistant to need to: {_TOOL_LAY['trigger_emergency_dispatch']}.")
    written = the_brief_rewritten(
        {"details": brief, "mandatory_tools": ["trigger_emergency_dispatch"]}, "Severe")
    assert written.startswith(kept)
    assert _SEVERITY_LAY["Severe"] in written
    assert _OUTCOME_LAY[AN_URGENT_REFERRAL] in written
    assert _TOOL_LAY["trigger_emergency_dispatch"] not in written


def test_each_named_dispatch_reads_as_the_illness_the_record_shows():
    """The two settled by name carry that illness, its grading and an urgent referral."""
    for mrn, readings in AS_THE_ILLNESS_IS_READ.items():
        for reading in readings:
            segment = the_segment(mrn, reading.label)
            assert segment["specific_condition_name"] == reading.condition
            assert segment["category"] == reading.category
            assert segment["severity"] == reading.grading
            assert segment["expected_outcome"] == AN_URGENT_REFERRAL
            assert segment["triage_category"] == "urgent"


def test_a_lead_symptom_moves_without_rewriting_the_admission_it_quotes():
    """The brief leads with the new symptom and still quotes the admission as it happened."""
    for mrn, readings in AS_THE_ILLNESS_IS_READ.items():
        for reading in readings:
            details = the_segment(mrn, reading.label)["details"]
            assert _as_the_lead_symptom_reads(reading.lead_instead) in details
            assert _as_the_lead_symptom_reads(reading.lead_was) not in details


def test_the_cholera_read_back_into_the_record_is_one_the_chart_holds():
    """PT000451's conversation names the illness his own chart put him in intensive care with."""
    emr = _loaded("emr")
    diagnoses = " ".join(diagnosis.get("name") or ""
                         for encounter in emr["PT000451"]
                         for diagnosis in encounter["metadata"].get("diagnoses") or [])
    assert "diarrhoea" in diagnoses.lower()
    segment = the_segment("PT000451", "S-014/SEG-02")
    assert segment["specific_condition_name"] == "Cholera"


def test_no_brief_still_lists_a_re_read_illness_under_its_old_name():
    """A brief lists its session's other segments by name, and the new name follows the old."""
    for mrn, readings in AS_THE_ILLNESS_IS_READ.items():
        for reading in readings:
            if reading.illness_was == reading.condition:
                continue
            for held_mrn, _, brief in the_conversations():
                if held_mrn == mrn:
                    assert f"({reading.illness_was})" not in brief["details"]


def test_a_segment_reference_is_renamed_only_inside_its_own_session():
    """SEG-02 means a different segment in a different session, so the rename stays home."""
    reading = AS_THE_ILLNESS_IS_READ["PT000451"][0]
    listed = f"covers SEG-02 ({reading.illness_was})"
    record = {"sessions": [
        {"session_id": "S-014", "segments": [{"segment_id": "SEG-01", "details": listed},
                                             {"segment_id": "SEG-02", "details": "the dispatch"}]},
        {"session_id": "S-013", "segments": [{"segment_id": "SEG-01", "details": listed}]}]}
    assert the_shared_topics_renamed(record, reading) == 1
    assert record["sessions"][0]["segments"][0]["details"].endswith(f"({reading.condition})")
    assert record["sessions"][1]["segments"][0]["details"] == listed
