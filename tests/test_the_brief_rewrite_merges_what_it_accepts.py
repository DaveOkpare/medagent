"""A reply is stored only if it is usable, and applying it joins it onto the right segment."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from briefs import run
from data.corpus_files import read
from briefs.run import (
    COHORT_FILES,
    _as_the_commands_are_given,
    apply_briefs,
    the_brief_returned,
    the_segments_read,
    what_a_reply_is_rejected_for,
)
from data.corpus_files import SIDECARS, write
from jobs.segment_details.build_batch_input import custom_id
from jobs.segment_details.parse_batch_output import (
    GENERATED_DETAILS, PARAGRAPH_LABELS, WORDS_PER_FIELD, brief_warnings, paragraphs_in)
from sampling.media_findings_templates import ADDENDUM_MARKER as PHOTO_MARKER

A_RECAP = "Seen in clinic with four weeks of itchy ring-shaped lesions. KOH positive."
AN_ADDRESS = ("train", "PT000001", "S-001", "SEG-01")
# Each paragraph has to sit inside the parser's word range for its field, so the fixture repeats this
# sentence until it reaches the middle of the range rather than a length of its own choosing.
A_PARAGRAPH = ("He has been turning this over for a fortnight and opens by asking whether the "
               "patches on his trunk are the same thing he was treated for before, naming the "
               "cream by sight rather than by name and saying it ran out before the course was "
               "finished, which is the detail that has to come out early here. ")


def _a_body(label: str, opening: str = "") -> str:
    """One paragraph's text, in the middle of its field's word range."""
    least, most = WORDS_PER_FIELD[label]
    repeats = max(1, round((least + most) / 2 / len(A_PARAGRAPH.split())))
    return f"{opening}{A_PARAGRAPH * repeats}".strip()


def _as_a_brief(transition: str = "") -> str:
    """One brief in the six labelled paragraphs the parser requires."""
    return "\n\n".join(f"{label}: {_a_body(label, transition if label == 'TRANSITION' else '')}"
                        for label in PARAGRAPH_LABELS)


def _as_a_reply(brief: str, segment_id: str = "SEG-01", kind: str = "succeeded") -> Any:
    """One batch result, shaped as the SDK returns it: a JSON field per paragraph."""
    fields = {label.lower(): body for label, body in paragraphs_in(brief).items()}
    answered = json.dumps({"session_id": "S-001", "segment_id": segment_id, **fields})
    return SimpleNamespace(
        custom_id=custom_id(*AN_ADDRESS),
        result=SimpleNamespace(type=kind, message=SimpleNamespace(
            content=[SimpleNamespace(type="text", text=answered)])))


def _as_a_segment(**fields: Any) -> Dict[str, Any]:
    """One segment the parser's rules can be read against."""
    return {"segment_id": "SEG-01", "details": "the brief it carries now",
            "emergency_escalation": {"escalation_route": "NONE"}, **fields}


def _as_a_cohort(tmp_path: Path, segment: Dict[str, Any], briefs: Dict[str, str]) -> Path:
    """A data directory holding one record's conversations and the briefs staged to join in."""
    seeds_file, briefs_file = COHORT_FILES["train"]
    (tmp_path / seeds_file).write_text(json.dumps(
        {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [segment]}]}}),
        encoding="utf-8")
    (tmp_path / briefs_file).write_text(json.dumps(briefs), encoding="utf-8")
    _eval_seeds, eval_briefs = COHORT_FILES["eval"]
    (tmp_path / _eval_seeds).write_text(json.dumps({}), encoding="utf-8")
    (tmp_path / eval_briefs).unlink(missing_ok=True)
    return tmp_path


def test_a_succeeded_reply_gives_up_its_brief() -> None:
    """The six fields come back joined into the labelled paragraphs the corpus stores."""
    brief = _as_a_brief()
    assert the_brief_returned(_as_a_reply(brief), "SEG-01") == (brief, "")


@pytest.mark.parametrize("kind", ["errored", "canceled", "expired"])
def test_a_reply_that_did_not_succeed_gives_up_nothing(kind: str) -> None:
    brief, why = the_brief_returned(_as_a_reply(_as_a_brief(), kind=kind), "SEG-01")
    assert brief is None
    assert kind in why


def test_a_reply_that_is_not_the_object_it_was_constrained_to_is_refused() -> None:
    reply = SimpleNamespace(custom_id="x", result=SimpleNamespace(
        type="succeeded", message=SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Here is the brief you asked for:")])))
    brief, why = the_brief_returned(reply, "SEG-01")
    assert brief is None
    assert "JSON object" in why


def test_a_reply_answering_for_another_segment_is_refused() -> None:
    """A reply merged by position rather than by name is how a brief lands on the wrong segment."""
    brief, why = the_brief_returned(_as_a_reply(_as_a_brief(), segment_id="SEG-02"), "SEG-01")
    assert brief is None
    assert "SEG-02" in why


def test_a_reply_holding_an_empty_brief_is_refused() -> None:
    brief, why = the_brief_returned(_as_a_reply("   "), "SEG-01")
    assert brief is None
    assert "the reply holds no" in why


def test_a_usable_brief_is_accepted() -> None:
    segments = {"train": {"PT000001|S-001|SEG-01": _as_a_segment()}}
    details_id, brief, problems = what_a_reply_is_rejected_for(
        _as_a_reply(_as_a_brief()), segments, {})
    assert (details_id, problems) == ("PT000001|S-001|SEG-01", [])
    assert brief is not None


def test_a_reply_for_a_segment_no_cohort_holds_is_rejected() -> None:
    details_id, brief, problems = what_a_reply_is_rejected_for(
        _as_a_reply(_as_a_brief()), {"train": {}}, {})
    assert brief is None
    assert problems == ["no such segment in this cohort"]


def test_a_brief_dropping_the_span_it_owes_is_rejected() -> None:
    segments = {"train": {"PT000001|S-001|SEG-01": _as_a_segment()}}
    owed = {custom_id(*AN_ADDRESS): A_RECAP}
    _details_id, brief, problems = what_a_reply_is_rejected_for(
        _as_a_reply(_as_a_brief()), segments, owed)
    assert brief is None
    assert problems == ["carries no quote under any of the three openers"]


def test_a_brief_carrying_the_span_it_owes_is_accepted() -> None:
    segments = {"train": {"PT000001|S-001|SEG-01": _as_a_segment()}}
    owed = {custom_id(*AN_ADDRESS): A_RECAP}
    _details_id, brief, problems = what_a_reply_is_rejected_for(
        _as_a_reply(_as_a_brief(f'Back then: "{A_RECAP}" ')), segments, owed)
    assert problems == []
    assert brief is not None and A_RECAP in brief


def test_a_thin_brief_is_stored_and_only_warned_about() -> None:
    segments = {"train": {"PT000001|S-001|SEG-01": _as_a_segment()}}
    thin = "\n\n".join(f"{label}: too short." for label in PARAGRAPH_LABELS)
    _details_id, brief, problems = what_a_reply_is_rejected_for(
        _as_a_reply(thin), segments, {})
    assert brief == thin and problems == []
    assert len(brief_warnings(brief)) == len(PARAGRAPH_LABELS)


def test_applying_joins_the_brief_onto_the_segment_its_address_names(tmp_path: Path,
                                                                    monkeypatch) -> None:
    segment = _as_a_segment()
    monkeypatch.setattr(run, "DATA_DIR", _as_a_cohort(
        tmp_path, segment, {"PT000001|S-001|SEG-01": "the rewritten brief"}))
    apply_briefs()
    written = read(tmp_path / COHORT_FILES["train"][0])
    joined = written["PT000001"]["sessions"][0]["segments"][0]
    assert joined["details"] == "the rewritten brief"
    assert joined["details_source"] == GENERATED_DETAILS


def test_applying_re_attaches_an_addendum_the_model_never_saw(tmp_path: Path,
                                                             monkeypatch) -> None:
    """The addenda are hand-written and carry facts nothing else states, so they are not trusted."""
    carried = _as_a_segment(details="the brief it carries now Cultural grounding for this "
                                    "segment: she turned to home-garden remedies instead.")
    monkeypatch.setattr(run, "DATA_DIR", _as_a_cohort(
        tmp_path, carried, {"PT000001|S-001|SEG-01": "the rewritten brief"}))
    apply_briefs()
    written = read(tmp_path / COHORT_FILES["train"][0])
    joined = written["PT000001"]["sessions"][0]["segments"][0]["details"]
    assert joined.startswith("the rewritten brief")
    assert "home-garden remedies" in joined


def test_applying_writes_the_photo_block_from_the_media_the_segment_holds_now(
        tmp_path: Path, monkeypatch) -> None:
    """A photo block kept from the old brief could describe a photo since withdrawn."""
    carried = _as_a_segment(
        details=f"the brief it carries now {PHOTO_MARKER} a photo that has gone",
        available_media=[{"filename": "PT000001_S_001_SEG_01.jpg",
                          "patient_facing_description": "the patch on my neck"}])
    monkeypatch.setattr(run, "DATA_DIR", _as_a_cohort(
        tmp_path, carried, {"PT000001|S-001|SEG-01": "the rewritten brief"}))
    apply_briefs()
    written = read(tmp_path / COHORT_FILES["train"][0])
    joined = written["PT000001"]["sessions"][0]["segments"][0]["details"]
    assert "a photo that has gone" not in joined
    assert "the patch on my neck" in joined


def test_applying_a_brief_that_names_no_segment_raises_rather_than_dropping_it(
        tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(run, "DATA_DIR", _as_a_cohort(
        tmp_path, _as_a_segment(), {"PT000999|S-001|SEG-01": "for nobody"}))
    with pytest.raises(ValueError):
        apply_briefs()


def test_applying_with_nothing_stored_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    segment = _as_a_segment()
    data_dir = _as_a_cohort(tmp_path, segment, {})
    (data_dir / COHORT_FILES["train"][1]).unlink()
    monkeypatch.setattr(run, "DATA_DIR", data_dir)
    apply_briefs()
    written = read(tmp_path / COHORT_FILES["train"][0])
    assert written["PT000001"]["sessions"][0]["segments"][0] == segment


def test_the_corpus_segments_are_read_by_the_address_that_names_them() -> None:
    segments = the_segments_read()
    assert sorted(segments) == ["eval", "train"]
    assert len(segments["train"]) == 14222
    assert segments["train"]["PT000017|S-019|SEG-01"]["segment_id"] == "SEG-01"


def test_writing_a_cohort_takes_the_brief_out_and_leaves_a_link(tmp_path: Path) -> None:
    """The split is what `write` does, so a conversation on disk never holds its own brief."""
    seeds_file = COHORT_FILES["train"][0]
    briefs_file = SIDECARS[seeds_file].filename
    write(tmp_path / seeds_file,
          {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [_as_a_segment()]}]}})
    # What is on disk, not what a reader sees: `read` would join the brief straight back in,
    # which is the thing being checked for here, so the stored bytes are parsed directly.
    held = json.loads((tmp_path / seeds_file).read_text(encoding="utf-8"))
    segment = held["PT000001"]["sessions"][0]["segments"][0]
    assert "details" not in segment
    assert segment["details_id"] == "PT000001|S-001|SEG-01"
    taken = json.loads((tmp_path / briefs_file).read_text(encoding="utf-8"))
    assert taken == {"PT000001|S-001|SEG-01": "the brief it carries now"}


def test_reading_a_cohort_puts_back_exactly_what_writing_took(tmp_path: Path) -> None:
    """And the join is what `read` does, so a reader sees the segment it was given."""
    segment = _as_a_segment()
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [dict(segment)]}]}}
    write(tmp_path / COHORT_FILES["train"][0], seeds)
    written = read(tmp_path / COHORT_FILES["train"][0])
    assert written["PT000001"]["sessions"][0]["segments"][0] == segment


def test_a_cohort_with_no_briefs_file_reads_as_the_conversations_it_holds(tmp_path: Path) -> None:
    """A missing briefs file is a cohort whose briefs were never stored, not an error."""
    seeds_file = COHORT_FILES["train"][0]
    briefs_file = SIDECARS[seeds_file].filename
    (tmp_path / seeds_file).write_text(json.dumps(
        {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [{"segment_id": "SEG-01"}]}]}}),
        encoding="utf-8")
    assert not (tmp_path / briefs_file).exists()
    held = read(tmp_path / seeds_file)
    assert held["PT000001"]["sessions"][0]["segments"][0] == {"segment_id": "SEG-01"}


def test_every_command_is_reachable_from_the_command_line() -> None:
    parser = _as_the_commands_are_given()
    for name in ("build", "submit", "apply"):
        assert parser.parse_args([name]).command == name
    assert parser.parse_args(["collect", "somewhere"]).wait is False
    assert parser.parse_args(["collect", "somewhere", "--wait"]).wait is True
    assert parser.parse_args(["build"]).limit is None
    assert parser.parse_args(["build", "--limit", "5"]).limit == 5
