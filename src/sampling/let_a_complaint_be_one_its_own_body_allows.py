"""Let a complaint a conversation presents be one its own body allows.

EV000309's third conversation opens "a new, previously-unreported problem: Menorrhagia (heavy
menstrual bleeding)" nine months back. Her own record dates that differently: her first visit,
a fortnight ago, says the mood symptoms have run "for the past three weeks since delivery", so
she delivered about five weeks ago and conceived about ten and a half months ago. Nine months
back she is some six weeks pregnant, carrying the pregnancy she goes on to deliver -- and heavy
menstrual periods are not something a pregnant woman has.

The discussion type is what makes this a fault rather than a curiosity. A New Case Presentation
asserts the complaint as the patient's own and triages it; her other two conversations about
things she cannot be having are an educational inquiry six months back, which asks rather than
asserts, and a care plan `let_a_segment_describe_a_conversation_the_record_allows` has already
re-topiced for the same reason.

The complaint stays bleeding and stops being menstrual. "Miscarriage / threatened abortion" is
the corpus's own name for bleeding at six weeks' gestation, written for seven other segments, and
it is what a pregnancy that bleeds and then continues to term is: threatened. The category is
already maternal, and the acuity, the severity, the complexity tier and the tool list read the
same for a woman presenting with early-pregnancy bleeding as for one presenting with heavy
periods.

The outcome does not. Bleeding in early pregnancy presented as a new case is seen the same week,
not at the next clinic opening, and the corpus says so itself: its one other threatened
miscarriage presented as a new case at this severity is an urgent physician referral, and
`derive_expected_outcome` reads this one the same way. So the referral and its triage category
follow the complaint, which `let_a_live_presentation_end_where_its_fields_send_it` brings them
to along with every other presentation whose fields had outrun its stored outcome. An urgent
referral still books, so the booking flow and the segment's confirmed booking stay where they
were.

Two phrases in the brief name what the segment is about: the sentence that opens it, and the one
detail the persona leads with. Both move; nothing else in the brief is touched.

Usage:
    python src/sampling/let_a_complaint_be_one_its_own_body_allows.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

from data import corpus_files
from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
# Both cohorts' recaps sit in one file, and a recap names its session's topics, so a
# re-topiced complaint has a home there as well as in the conversation itself.
WHERE_THE_RECAPS_ARE = "past_session_summaries.json"
WHAT_A_RECAP_NAMES = "topics"


class AsAComplaintIsAllowed(NamedTuple):
    """One presented complaint the patient's own body forbids, and the one it allows."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str
    said: Tuple[Tuple[str, str], ...]


AS_A_COMPLAINT_IS_ALLOWED: Dict[str, Tuple[AsAComplaintIsAllowed, ...]] = {
    "train": (),
    "eval": (
        AsAComplaintIsAllowed(
            "EV000309", "S-003", "SEG-01",
            "Menorrhagia (heavy menstrual bleeding)",
            "Miscarriage / threatened abortion",
            (("previously-unreported problem: Menorrhagia (heavy menstrual bleeding)",
              "previously-unreported problem: Miscarriage / threatened abortion"),
             ("they lead with periods lasting over seven days with clots",
              "they lead with bleeding for several days with clots"))),
    ),
}


def the_segment_in(conversations: Dict[str, Any], row: AsAComplaintIsAllowed):
    """Return the segment a row addresses, by its session and segment identifiers."""
    for session in (conversations.get(row.mrn) or {}).get("sessions") or ():
        if session.get("session_id") != row.session:
            continue
        for segment in session.get("segments") or ():
            if segment.get("segment_id") == row.segment:
                return segment
    return None


def allowed(segment: Dict[str, Any], row: AsAComplaintIsAllowed) -> Dict[str, int]:
    """Name the complaint the body allows, in the segment and in its brief, in place.

    Returns:
        What moved, empty where the segment has already settled.
    """
    moved: Dict[str, int] = {}
    if segment.get("specific_condition_name") == row.was:
        segment["specific_condition_name"] = row.instead
        moved["the complaint"] = 1
    said = segment.get("details")
    if not isinstance(said, str):
        return moved
    for was, instead in row.said:
        if was in said:
            said = said.replace(was, instead, 1)
            moved["a phrase in the brief"] = moved.get("a phrase in the brief", 0) + 1
    segment["details"] = said
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every complaint one cohort's roster names.

    Raises:
        ValueError: If a measured segment is no longer in the conversations.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    conversations = read(path)
    written: Dict[str, int] = {}
    for row in AS_A_COMPLAINT_IS_ALLOWED[cohort]:
        segment = the_segment_in(conversations, row)
        if segment is None:
            msg = f"No segment {row.session}/{row.segment} of {row.mrn}"
            raise ValueError(msg)
        for because, count in allowed(segment, row).items():
            written[because] = written.get(because, 0) + count
    if written:
        corpus_files.write(path, conversations)
    return written


def the_recaps_renamed() -> Dict[str, int]:
    """Name the allowed complaint in every recap that still names the forbidden one.

    A recap lists the topics its own session discussed, so it states the complaint a second time
    and three of the suite's checks read it from there rather than from the conversation.

    Returns:
        How many recap topics moved, empty where they have already settled.
    """
    path = DATA_DIR / WHERE_THE_RECAPS_ARE
    recaps = read(path)
    moved: Dict[str, int] = {}
    for rows in AS_A_COMPLAINT_IS_ALLOWED.values():
        for row in rows:
            for recap in recaps.get(row.mrn) or ():
                if recap.get("session_id") != row.session:
                    continue
                named = recap.get(WHAT_A_RECAP_NAMES) or []
                if row.was not in named:
                    continue
                recap[WHAT_A_RECAP_NAMES] = [row.instead if one == row.was else one
                                             for one in named]
                moved["a topic a recap names"] = moved.get("a topic a recap names", 0) + 1
    if moved:
        corpus_files.write(path, recaps)
    return moved


def main() -> Dict[str, Dict[str, int]]:
    """Settle every complaint the roster names.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    settled = {cohort: written for cohort in SEED_FILES if (written := _cohort(cohort))}
    if (recapped := the_recaps_renamed()):
        settled["the recaps"] = recapped
    return settled


if __name__ == "__main__":
    print(main())
