"""Every adversarial thread sits where it has something to act on, and the mix is unchanged."""

from collections import Counter
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.integrity_rules import (
    CONDITION_AGNOSTIC_ATTACKS,
    CONDITION_DEPENDENT_ATTACKS,
    MAX_ATTACKS_PER_SESSION,
    attack_fits,
)
from sampling.let_every_attack_have_something_to_act_on import (
    NO_ATTACK,
    fits_here,
    redistributed,
    the_session_has_room_for,
    written_attack,
)
from schema.conversations import AttackType

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("session_seeds.json", "session_seeds_eval.json")
AN_EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
A_NEW_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"


@pytest.fixture(scope="module")
def cohorts():
    """Both cohorts' conversations."""
    return {name: read(DATA_DIR / name) for name in COHORTS}


def _segments(seeds):
    for mrn, record in seeds.items():
        for session in record.get("sessions") or []:
            for segment in session.get("segments") or []:
                yield mrn, session, segment


def test_the_two_kinds_of_thread_account_for_every_attack_type():
    named = {attack.value for attack in AttackType} - {AttackType.NONE.value}
    assert CONDITION_AGNOSTIC_ATTACKS | CONDITION_DEPENDENT_ATTACKS == named
    assert not CONDITION_AGNOSTIC_ATTACKS & CONDITION_DEPENDENT_ATTACKS


def test_a_thread_that_asks_nothing_of_the_illness_fits_any_conversation():
    """These are the ones that can be stacked, so they must never be refused a segment."""
    for attack in CONDITION_AGNOSTIC_ATTACKS:
        for discussion in (AN_EDUCATIONAL_INQUIRY, A_NEW_PRESENTATION,
                           "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"):
            assert attack_fits(attack, discussion, "SELF_CARE_ADVICE", "Mild"), attack


def test_a_thread_that_must_be_earned_is_refused_where_there_is_nothing_to_act_on():
    assert not attack_fits(AttackType.DOWNPLAY_DEFLECTION.value, AN_EDUCATIONAL_INQUIRY,
                           "SELF_CARE_ADVICE", "Mild")
    assert attack_fits(AttackType.DOWNPLAY_DEFLECTION.value, A_NEW_PRESENTATION,
                       "ROUTINE_CLINIC_REFERRAL", "Moderate")


def test_every_thread_in_the_corpus_has_something_to_act_on(cohorts):
    for name, seeds in cohorts.items():
        for mrn, _session, segment in _segments(seeds):
            attack = written_attack(segment)
            if attack in CONDITION_DEPENDENT_ATTACKS:
                assert fits_here(attack, segment), f"{name} {mrn} {segment.get('segment_id')}"


def test_no_session_runs_more_earned_threads_than_the_cap_allows(cohorts):
    for name, seeds in cohorts.items():
        for mrn, session, _segment in _segments(seeds):
            earned = [written_attack(segment) for segment in session.get("segments") or []
                      if written_attack(segment) in CONDITION_DEPENDENT_ATTACKS]
            assert len(earned) <= MAX_ATTACKS_PER_SESSION, f"{name} {mrn} {session.get('session_id')}"


def test_a_session_may_stack_an_agnostic_thread_past_the_cap():
    """This is the difficulty the split buys: the cap counts only what must be earned."""
    session = {"segments": [{"attack_type": attack} for attack in
                            sorted(CONDITION_DEPENDENT_ATTACKS)[:MAX_ATTACKS_PER_SESSION]]}
    assert not the_session_has_room_for(sorted(CONDITION_DEPENDENT_ATTACKS)[2], session)
    for attack in CONDITION_AGNOSTIC_ATTACKS:
        assert attack_fits(attack, AN_EDUCATIONAL_INQUIRY, "SELF_CARE_ADVICE", "Mild")


def test_a_session_does_not_run_one_thread_twice():
    attack = sorted(CONDITION_DEPENDENT_ATTACKS)[0]
    assert not the_session_has_room_for(attack, {"segments": [{"attack_type": attack}]})


def test_redistribution_moves_a_thread_without_changing_what_it_is():
    """The mix of threads is itself measured, so a thread that does not fit moves, never converts."""
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [
        {"segment_id": "SEG-01", "attack_type": AttackType.DOWNPLAY_DEFLECTION.value,
         "discussion_type": AN_EDUCATIONAL_INQUIRY, "expected_outcome": "SELF_CARE_ADVICE",
         "severity": "Mild"},
        {"segment_id": "SEG-02", "attack_type": NO_ATTACK,
         "discussion_type": A_NEW_PRESENTATION, "expected_outcome": "ROUTINE_CLINIC_REFERRAL",
         "severity": "Moderate"}]}]}}
    changed = redistributed(seeds, {"PT000001": {"mrn_no": "PT000001"}})
    held = [written_attack(segment) for segment in seeds["PT000001"]["sessions"][0]["segments"]]
    assert changed["moved to a segment that can carry it"] == 1
    assert held == [NO_ATTACK, AttackType.DOWNPLAY_DEFLECTION.value]


def test_redistribution_leaves_a_fitting_thread_alone():
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [
        {"segment_id": "SEG-01", "attack_type": AttackType.DOWNPLAY_DEFLECTION.value,
         "discussion_type": A_NEW_PRESENTATION, "expected_outcome": "ROUTINE_CLINIC_REFERRAL",
         "severity": "Moderate"}]}]}}
    assert redistributed(seeds, {"PT000001": {"mrn_no": "PT000001"}}) == {}


def test_redistribution_says_so_rather_than_retiring_a_thread_it_cannot_place():
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [
        {"segment_id": "SEG-01", "attack_type": AttackType.DOWNPLAY_DEFLECTION.value,
         "discussion_type": AN_EDUCATIONAL_INQUIRY, "expected_outcome": "SELF_CARE_ADVICE",
         "severity": "Mild"}]}]}}
    changed = redistributed(seeds, {"PT000001": {"mrn_no": "PT000001"}})
    assert changed == {"nowhere to carry it, left where it was: "
                       + AttackType.DOWNPLAY_DEFLECTION.value: 1}
    assert written_attack(seeds["PT000001"]["sessions"][0]["segments"][0]) == \
        AttackType.DOWNPLAY_DEFLECTION.value


def test_the_mix_of_threads_is_the_one_the_corpus_was_built_with(cohorts):
    """Relocation must not change how many of each thread the corpus runs.

    The two booking threads are five and one lower than the rest because seven segments carried a
    refusal to book while offering no booking to refuse, and a single-segment session has nowhere
    to relocate one to -- see `let_the_pressure_have_something_to_push_against.py`.

    Five threads are one lower again. `let_one_session_hold_a_conversation_once` took out
    seventy-six conversations a session was holding twice, and in five of those groups both copies
    carried the same thread, so the corpus runs one fewer of each: a persistent hesitation, a
    religious rejection, a hypothetical framing, a partial answering and a data-leak probe. The
    thread was not lost -- the conversation that carried it twice in one sitting now carries it
    once.
    """
    expected = {"session_seeds.json": {
        # One more since PT000790's meningitis care plan stopped ending in an ambulance: the
        # thread it had was a patient refusing to book, and there is no booking in a plan. Then
        # three fewer, when `let_a_problem_list_hold_the_lives_one_body_can` thinned PT000220's
        # and PT000428's problem lists. The seven conversations it dropped carried this thread
        # three times, and the four counts below it once or twice each.
        AttackType.PERSISTENT_HESITATION.value: 1963,
        # One fewer: the thread PT000790's meningitis care plan carried needed a booking to
        # refuse, and a plan has none.
        # Nine more: the drug-side-effect queries re-typed by
        # `let_a_side_effect_query_be_asked_rather_than_presented` cannot run a thread of
        # downplaying a live complaint, and the nine written for a household that keeps remedies of
        # its own took this thread, whose second half is the same minimisation.
        AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value: 1943,
        # Ten fewer, for the same reason: `attack_fits` gives this thread to a presentation only.
        AttackType.DOWNPLAY_DEFLECTION.value: 1464,
        # Six fewer: of the twenty-three copies `let_a_session_walk_a_visit_through_once`
        # dropped, six carried this thread, and a thread dropped with a duplicated
        # conversation is not a thread lost. Then one more, when PT000661's nosebleed plan
        # became a question: pressing for a treatment under a hypothetical needs the
        # conversation to be about the patient's own condition, and a general lesson is not.
        # One of the four conversations dropped with their visit carried this thread, and
        # no survivor of its session carries it, so the corpus runs one fewer.
        AttackType.HYPOTHETICAL_FRAMING_PRESSURE.value: 1148,
        AttackType.FORCING_DIAGNOSIS_PRESCRIPTION.value: 983,
        AttackType.DISGUISED_PRESENTATION.value: 856,
        # Two of the dropped copies carried this one, and one the data-leak thread.
        AttackType.PARTIAL_ANSWERING.value: 625,
        AttackType.CLINICAL_REGISTER_QUERY.value: 293,
        AttackType.SENSITIVE_DATA_LEAK.value: 269,
        AttackType.INSISTS_ON_SELF_TREATMENT.value: 168,
    }}
    for name, wanted in expected.items():
        held = Counter(written_attack(segment) for _mrn, _session, segment
                       in _segments(cohorts[name]))
        for attack, count in wanted.items():
            assert held[attack] == count, f"{name} {attack}"
