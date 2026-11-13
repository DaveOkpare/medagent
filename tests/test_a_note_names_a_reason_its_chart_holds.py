"""A note naming what an earlier visit was for names something that visit was for.

An interval on its own is checked loosely, because a gap may be named roundly -- and a loose
tolerance refutes real faults. Three notes stated an interval that no visit of theirs sat at and
passed anyway, each because some other visit happened to sit at the right distance: a polydipsia
visit five months before a periodontal claim, a palpitations visit a month before a migraine
claim, and a visit 393 days back absorbing an asthma exacerbation that the chart never held
before that date at all.

Naming the reason removes the tolerance. The chart either holds an earlier visit for that reason
or it does not, and no arithmetic is involved. This guard is the companion to the interval one:
the interval decides how far back, and the reason decides which visit is being counted from.

Only a reason counts, and only a past one. "previous review with no evidence of weight gain"
describes what was found at that visit rather than what it was for, so the `with` phrasings are
out of scope. A return precaution is excluded for the opposite reason: "seek earlier review for
heavy bleeding" is an instruction to come back, and dates no visit at all.
"""

import json
import pathlib
import re

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
AN_EARLIER_VISIT_FOR = re.compile(
    r"(?:previous|last|prior|earlier)\s+(?:clinic\s+)?"
    r"(?:visit|review|admission|encounter|presentation|appointment|consultation)\s+"
    r"(?:was\s+)?(?:for|about|due to)\s+([^.;,]{4,70})", re.I)
# A reason that names no condition, so matching on it would match any visit.
NAMES_NO_CONDITION = re.compile(
    r"^(?:a |an |the )?(?:routine|follow|review|check|the same|this|her|his|similar|these|which|"
    r"that|it|them|care|treatment|management|further|ongoing|more|another|assessment)\b", re.I)
# A content word of a condition name. Clinical acronyms carry a diagnosis in three letters, so
# they are matched as written rather than by length.
A_CONTENT_WORD = re.compile(r"[a-z]{5,}", re.I)
AN_ACRONYM = re.compile(r"\b(?:HIV|AIDS|TB|UTI|DKA|HHS|COPD|CKD|SLE|COVID)\b")
# A note and a diagnosis name the same thing in different parts of speech -- "periodontal
# disease" against "chronic periodontitis" -- so a word counts as matched by its stem.
WHAT_A_STEM_IS = 6
# A return precaution looks exactly like a past reference and is the opposite of one: "seek
# earlier review for heavy bleeding" asks the patient to come back, and dates nothing.
A_RETURN_PRECAUTION = re.compile(r"(?:seek|return|come back|advise[ds]?|attend|present)\s+"
                                 r"(?:\w+\s+){0,3}$", re.I)
# A visit has to be at least this much earlier to be one this note could be counting from.
AN_EARLIER_VISIT_IS_EARLIER_BY_DAYS = 6.0


@pytest.fixture(scope="module")
def charts():
    """Every cohort's charts, keyed by cohort."""
    return {cohort: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for cohort, name in CHART_FILES.items()}


def the_terms_of(said):
    """The word stems and clinical acronyms of a phrase, for matching a diagnosis name."""
    return ({word.lower()[:WHAT_A_STEM_IS] for word in A_CONTENT_WORD.findall(said)}
            | {found.upper() for found in AN_ACRONYM.findall(said)})


def the_reasons_each_visit_was_for(visits):
    """Every visit's position and the terms of its diagnoses, in the order the chart lists them."""
    for position, visit in enumerate(visits):
        diagnosed = " ".join(one.get("name") or ""
                             for one in (visit.get("metadata") or {}).get("diagnoses") or [])
        yield position, the_terms_of(diagnosed)


def the_passages_of(visit):
    """Every written field of a visit's note, with the key it sits under."""
    for field, written in ((visit.get("note") or {}).get("note") or {}).items():
        if isinstance(written, str):
            yield field, written


def a_reason_no_earlier_visit_was_for(charts):
    """Every note naming an earlier visit's reason that no earlier visit of its chart holds."""
    for cohort, patients in charts.items():
        for mrn, visits in patients.items():
            reasons = list(the_reasons_each_visit_was_for(visits))
            for position, visit in enumerate(visits):
                before = [terms for where, terms in reasons if where < position]
                if not before:
                    # The chart's earliest visit: it has nothing before it to have been for.
                    continue
                for field, written in the_passages_of(visit):
                    for found in AN_EARLIER_VISIT_FOR.finditer(written):
                        if A_RETURN_PRECAUTION.search(written[:found.start()]):
                            continue
                        reason = found.group(1).strip()
                        if NAMES_NO_CONDITION.match(reason):
                            continue
                        wanted = the_terms_of(reason)
                        if not wanted or any(wanted & terms for terms in before):
                            continue
                        at = (visit.get("metadata") or {}).get("event_index")
                        yield (f"{mrn} visit {at} .{field} says {found.group(0).strip()!r}, "
                               f"which no earlier visit of its chart was for [{cohort}]")


def test_a_named_reason_is_one_an_earlier_visit_was_for(charts):
    """A note counts back to a visit that was for what the note says it was for."""
    adrift = sorted(a_reason_no_earlier_visit_was_for(charts))
    assert not adrift, "\n".join(adrift)


def test_the_guard_checks_a_population(charts):
    """Past references to an earlier visit's reason are still written, so the guard is live."""
    checked = 0
    for _cohort, patients in charts.items():
        for _mrn, visits in patients.items():
            for position, visit in enumerate(visits):
                if position == 0:
                    continue
                for _field, written in the_passages_of(visit):
                    for found in AN_EARLIER_VISIT_FOR.finditer(written):
                        if A_RETURN_PRECAUTION.search(written[:found.start()]):
                            continue
                        if not NAMES_NO_CONDITION.match(found.group(1).strip()):
                            checked += 1
    assert checked, "no note names what an earlier visit was for, so this guard checks nothing"
