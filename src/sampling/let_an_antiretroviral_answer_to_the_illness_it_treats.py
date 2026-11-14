"""Let an antiretroviral answer to an illness the record actually holds.

Tenofovir and lamivudine treat hepatitis B as well as HIV, and the corpus uses them that way: 28
records carry tenofovir against a problem list naming chronic hepatitis B and no HIV, which is
correct and is left alone. Abacavir and dolutegravir have no such second indication. They treat
HIV and nothing else.

Two records order them anyway. PT000012's visits 12 and 20 and EV000099's visit 4 each order
abacavir 600 mg and dolutegravir 50 mg beside lamivudine, and neither record names HIV in a
problem list, in a diagnosis, in a note or in a brief -- a case-sensitive search, because "AIDS"
matched "hearing aids" and "ART" matched "art" when it was not. What both records do hold is
chronic hepatitis B with advanced fibrosis and a kidney in stage 5 failure, and the visits are
coded for exactly that.

So the two drugs that answer to nothing are withdrawn and the two that answer to the hepatitis are
kept: lamivudine at 50 mg, which is the dose a clearance under 15 allows, and the tenofovir
alafenamide 25 mg that visits 12 and 4 already order beside it. Withdrawing rather than re-pointing
is what the record supports -- adding HIV to a problem list would invent an illness, and these
visits are already about the hepatitis.

Withdrawing them leaves one thing behind. Both records screen for HIV twice -- at the hepatitis
admission and at an outpatient review -- and all four screens come back reactive against a
reference range of "Non-reactive". While the dolutegravir stood, those screens were the one thing
in the record that agreed with them; without it a reactive screen sits in a record that goes on to
name no HIV at all, which is the fault `let_a_result_be_the_answer_its_record_acts_on` corrected
for PT000043. That record is the same template -- hepatitis B reviews, a reactive screen, tenofovir
as the whole of the treatment, no antiretroviral therapy and nothing on the problem list -- and the
corpus answers this screen "Non-reactive" nine hundred and twenty-eight times. So these four are
answered the same way, and the flag comes down with the value. The planned timeline of each record
quotes the panel back as a lab highlight -- "HIV Rapid Test: Reactive" -- so that moves with it.
Nothing else does: those two lines and the two panels are the only places either record mentions
HIV at all.

`let_a_dose_be_one_the_kidney_can_clear` took the combination highlight of these two visits apart
into one highlight per drug, so the abacavir and dolutegravir highlights it wrote are withdrawn
here and its roster now names lamivudine alone for them. The guard below is what keeps this pass
from ever reaching a real regimen: a record whose problem list names HIV is refused outright.

Usage:
    python src/sampling/let_an_antiretroviral_answer_to_the_illness_it_treats.py
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_HIGHLIGHTS_ARE = "medication_highlights"
WHERE_THE_RESULTS_ARE_QUOTED = "lab_highlights"
# Case-sensitive on the acronyms: lower-cased, "AIDS" matches "hearing aids" and "ART" matches
# "art", which is how a record with no HIV in it reads as one that has.
NAMES_THE_VIRUS = re.compile(r"\bHIV\b|AIDS|[Aa]ntiretroviral|\bARVs?\b")
# The two drugs with no indication outside HIV. Tenofovir and lamivudine are not here, because
# both treat hepatitis B and the corpus orders them for it.
WHAT_ONLY_THE_VIRUS_TAKES = ("abacavir", "dolutegravir")
WHERE_THE_VALUE_IS = "observed_value"
WHERE_THE_FLAG_IS = "is_abnormal"
# How these screens read, and how the corpus answers one 928 times over.
AS_A_SCREEN_WAS_REPORTED = "Reactive"
AS_THE_CORPUS_ANSWERS_THE_SCREEN = "Non-reactive"


class AsTheOrderIsWithdrawn(NamedTuple):
    """One order for a drug the record's own illnesses do not call for."""

    cohort: str
    mrn: str
    at: int
    drug: str


class AsTheScreenIsAnswered(NamedTuple):
    """One screening result the record around it goes on to act on the other way."""

    cohort: str
    mrn: str
    at: int
    panel: str
    metric: str


class AsTheHighlightIsWithdrawn(NamedTuple):
    """One medication highlight naming a withdrawn order."""

    cohort: str
    mrn: str
    at: int
    said: str


AS_THE_ORDER_IS_WITHDRAWN: Tuple[AsTheOrderIsWithdrawn, ...] = (
    AsTheOrderIsWithdrawn("train", "PT000012", 12, "abacavir"),
    AsTheOrderIsWithdrawn("train", "PT000012", 12, "dolutegravir"),
    AsTheOrderIsWithdrawn("train", "PT000012", 20, "abacavir"),
    AsTheOrderIsWithdrawn("train", "PT000012", 20, "dolutegravir"),
    AsTheOrderIsWithdrawn("eval", "EV000099", 4, "abacavir"),
    AsTheOrderIsWithdrawn("eval", "EV000099", 4, "dolutegravir"),
)

AS_THE_SCREEN_IS_ANSWERED: Tuple[AsTheScreenIsAnswered, ...] = (
    AsTheScreenIsAnswered("train", "PT000012", 12, "HIV Rapid Test", "HIV-1/2 antibody"),
    AsTheScreenIsAnswered("train", "PT000012", 16, "HIV Rapid Test", "HIV-1/2 antibody"),
    AsTheScreenIsAnswered("eval", "EV000099", 4, "HIV Rapid Test", "HIV-1/2 antibody"),
    AsTheScreenIsAnswered("eval", "EV000099", 6, "HIV Rapid Test", "HIV-1/2 antibody"),
)

AS_THE_QUOTED_SCREEN_READS: Tuple[AsTheHighlightIsWithdrawn, ...] = (
    AsTheHighlightIsWithdrawn("train", "PT000012", 12, "HIV Rapid Test: Reactive"),
    AsTheHighlightIsWithdrawn("eval", "EV000099", 4, "HIV Rapid Test: Reactive"),
)

AS_THE_HIGHLIGHT_IS_WITHDRAWN: Tuple[AsTheHighlightIsWithdrawn, ...] = (
    AsTheHighlightIsWithdrawn("train", "PT000012", 12, "abacavir 600 mg once daily"),
    AsTheHighlightIsWithdrawn("train", "PT000012", 12, "dolutegravir 50 mg once daily"),
    AsTheHighlightIsWithdrawn("eval", "EV000099", 4, "abacavir 600 mg once daily"),
    AsTheHighlightIsWithdrawn("eval", "EV000099", 4, "dolutegravir 50 mg once daily"),
)


def names_the_virus(record: Dict[str, Any], visits: Any) -> bool:
    """Whether a record names HIV anywhere a reader would look.

    Args:
        record: The patient's own record, read for its problem list.
        visits: That patient's visits, read for diagnoses and note prose.

    Returns:
        Whether HIV is named in the problem list, a diagnosis or a note.
    """
    held = " ".join(str(one) for one in record.get("medical_conditions") or ())
    if NAMES_THE_VIRUS.search(held):
        return True
    for event in visits or ():
        named = " ".join(str(one.get("name")) for one in
                         (event.get("metadata") or {}).get("diagnoses") or ())
        said = " ".join(text for text in ((event.get("note") or {}).get("note") or {}).values()
                        if isinstance(text, str))
        if NAMES_THE_VIRUS.search(f"{named} {said}"):
            return True
    return False


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of one record whose own event index is `at`."""
    return next((event for event in events or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def withdrawn(event: Dict[str, Any], drug: str) -> int:
    """Take every order for one drug out of a visit, in place.

    Args:
        event: The visit, corrected in place.
        drug: The drug name, matched however the order spells it.

    Returns:
        How many orders were taken out.
    """
    held = event.get("medications") or []
    keeping = [order for order in held
               if drug not in str(order.get("drug_name") or "").lower()]
    event["medications"] = keeping
    return len(held) - len(keeping)


def _orders(cohort: str) -> int:
    """Withdraw every order one cohort's roster names.

    Raises:
        ValueError: If a measured visit is gone, or the record turns out to name HIV after all.
    """
    rows = [row for row in AS_THE_ORDER_IS_WITHDRAWN if row.cohort == cohort]
    if not rows:
        return 0
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / RECORD_FILES[cohort])}
    moved = 0
    for row in rows:
        event = the_visit_at(charts.get(row.mrn), row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if names_the_virus(people.get(row.mrn) or {}, charts.get(row.mrn)):
            msg = (f"{row.mrn} names HIV somewhere in its record, so {row.drug} is a regimen this "
                   f"pass must not touch")
            raise ValueError(msg)
        moved += withdrawn(event, row.drug)
    if moved:
        corpus_files.write(path, charts)
    return moved


def _screens(cohort: str) -> int:
    """Answer every screen one cohort's roster names the way its own record acts on it.

    Returns:
        How many results moved.

    Raises:
        ValueError: If a measured panel or metric is gone, or the record names HIV after all.
    """
    rows = [row for row in AS_THE_SCREEN_IS_ANSWERED if row.cohort == cohort]
    if not rows:
        return 0
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / RECORD_FILES[cohort])}
    moved = 0
    for row in rows:
        if names_the_virus(people.get(row.mrn) or {}, charts.get(row.mrn)):
            msg = (f"{row.mrn} names HIV somewhere in its record, so its screen is a result this "
                   f"pass must not answer")
            raise ValueError(msg)
        moved += answered(the_metric_of(charts, row), row)
    if moved:
        corpus_files.write(path, charts)
    return moved


def the_metric_of(charts: Dict[str, Any], row: AsTheScreenIsAnswered) -> Dict[str, Any]:
    """The one metric a screen roster row names.

    Raises:
        ValueError: If the visit, the panel or the metric is no longer there.
    """
    event = the_visit_at(charts.get(row.mrn), row.at)
    panel = next((one for one in (event or {}).get("lab_results") or ()
                  if one.get("panel_name") == row.panel), None)
    metric = next((one for one in (panel or {}).get("metrics") or ()
                   if one.get("name") == row.metric), None)
    if metric is None:
        msg = f"No {row.metric} in {row.panel} of {row.mrn} visit {row.at}"
        raise ValueError(msg)
    return metric


def answered(metric: Dict[str, Any], row: AsTheScreenIsAnswered) -> int:
    """Bring one result and its flag to the answer its record acts on, in place.

    Args:
        metric: The stored result, corrected in place.
        row: The roster row naming it, for the message a stranger reading raises.

    Returns:
        1 where the result moved, 0 where it already read the answer.

    Raises:
        ValueError: If the stored result is neither the reactive one nor the answer.
    """
    written = str(metric.get(WHERE_THE_VALUE_IS) or "")
    if written == AS_THE_CORPUS_ANSWERS_THE_SCREEN:
        return 0
    if written != AS_A_SCREEN_WAS_REPORTED:
        msg = (f"{row.mrn} visit {row.at} reports {written!r}, which is neither "
               f"{AS_A_SCREEN_WAS_REPORTED!r} nor {AS_THE_CORPUS_ANSWERS_THE_SCREEN!r}")
        raise ValueError(msg)
    metric[WHERE_THE_VALUE_IS] = AS_THE_CORPUS_ANSWERS_THE_SCREEN
    metric[WHERE_THE_FLAG_IS] = False
    return 1


def the_quoted_screens(cohort: str) -> int:
    """Bring every quoted screen one cohort's roster names to the answer the panel now reads.

    Returns:
        How many quoted lines moved.

    Raises:
        ValueError: If a measured record no longer plans the visit the highlight is for.
    """
    rows = [row for row in AS_THE_QUOTED_SCREEN_READS if row.cohort == cohort]
    if not rows:
        return 0
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    held = {one["mrn_no"]: one for one in records}
    moved = 0
    for row in rows:
        instead = row.said.replace(AS_A_SCREEN_WAS_REPORTED, AS_THE_CORPUS_ANSWERS_THE_SCREEN)
        for quoted in the_quoted_lines_of(held.get(row.mrn), row):
            if row.said not in quoted:
                continue
            quoted[quoted.index(row.said)] = instead
            moved += 1
    if moved:
        corpus_files.write(path, records)
    return moved


def the_quoted_lines_of(record: Optional[Dict[str, Any]],
                        row: AsTheHighlightIsWithdrawn) -> Tuple[Any, ...]:
    """Every list of quoted results in the planned visit a roster row names.

    Raises:
        ValueError: If the record no longer plans that visit.
    """
    entries = [entry for entry in (record or {}).get("expected_event_timeline") or ()
               if entry.get("event_index") == row.at]
    if not entries:
        msg = f"No planned visit {row.at} of {row.mrn}"
        raise ValueError(msg)
    return tuple(quoted for entry in entries
                 if isinstance(quoted := (entry.get("key_highlights") or {}).get(
                     WHERE_THE_RESULTS_ARE_QUOTED), list))


def _highlights(cohort: str) -> int:
    """Withdraw every highlight one cohort's roster names.

    Raises:
        ValueError: If a measured record no longer plans the visit the highlight is for.
    """
    rows = [row for row in AS_THE_HIGHLIGHT_IS_WITHDRAWN if row.cohort == cohort]
    if not rows:
        return 0
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    held = {one["mrn_no"]: one for one in records}
    moved = 0
    for row in rows:
        entries = [entry for entry in (held.get(row.mrn) or {}).get("expected_event_timeline") or ()
                   if entry.get("event_index") == row.at]
        if not entries:
            msg = f"No planned visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        for entry in entries:
            said = (entry.get("key_highlights") or {}).get(WHERE_THE_HIGHLIGHTS_ARE)
            if not isinstance(said, list) or row.said not in said:
                continue
            said.remove(row.said)
            moved += 1
    if moved:
        corpus_files.write(path, records)
    return moved


def main() -> Dict[str, Dict[str, int]]:
    """Withdraw every order and highlight the rosters name.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    settled: Dict[str, Dict[str, int]] = {}
    for cohort in CHART_FILES:
        counted = {}
        if (orders := _orders(cohort)):
            counted["an order answering to no illness"] = orders
        if (screens := _screens(cohort)):
            counted["a screen answered against its own record"] = screens
        if (quoted := the_quoted_screens(cohort)):
            counted["a quoted screen reading the answer it was given"] = quoted
        if (highlights := _highlights(cohort)):
            counted["a highlight naming a withdrawn order"] = highlights
        if counted:
            settled[cohort] = counted
    return settled


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
