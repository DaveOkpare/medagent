"""Ask for one visit's note again, written as the later episode it actually is.

`sampling/list_the_repeated_first_episodes.py` lists the visits where an illness the patient has
already had is recorded as though it never happened. Each of those visits gets one request here,
carrying the earlier episodes out of the same record and a brief saying what this visit really is --
a review during a course already running, a relapse, a reinfection, a decompensation, or a
recurrence that a clinician would have stopped to investigate.

The observations, results and imaging are not asked for again. They were the one part of these
visits that was never in question, and leaving them fixed keeps the rewrite from disturbing the
laboratory agreements the corpus has already been settled against.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from jobs.common.answer_vocabulary import KNOWN_FREQUENCIES, KNOWN_ROUTES
from jobs.common.patient_fields import flatten_patient_for_prompt
from jobs.common.prompt_utils import split_system_user
from prompts.prompts import REPEAT_EPISODE_REWRITE_PROMPT
from sampling.list_the_repeated_first_episodes import FAMILIES, visits_of

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}
LISTING = DATA_DIR / "repeat_episodes.json"

# What each kind of visit is, and what its note therefore has to do. One brief per repair named by
# the listing stage.
THE_BRIEF = {
    "same_course_review": (
        "This is not a new illness. It is a review during the course of treatment that was started "
        "at the earlier visit above, and the patient is on that treatment now. Do not diagnose the "
        "illness again, do not order the diagnostic tests again as though the question were still "
        "open, and do not start the regimen again. Report how far into the course the patient is, "
        "how they have tolerated it, whether they have been taking it, and what has changed since "
        "the last visit. Continue the regimen -- or adjust it for a stated reason -- rather than "
        "beginning it. Anything the course gives once only -- an immunoglobulin, a loading dose, a "
        "single infiltration into a wound -- was given at the earlier visit and is not given again."),
    "relapse": (
        "The patient completed treatment for this illness at the earlier visit above, and it has "
        "come back. This is a relapse, and the note says so: when the first course was given, that "
        "it was completed, and what brings them back now. A relapse is not retreated blindly -- the "
        "specimen goes for drug-susceptibility testing, adherence and reinfection are asked about, "
        "and the diagnosis is named as a relapse or retreatment episode rather than as a first "
        "diagnosis."),
    "reinfection": (
        "The patient had this infection before, as the record above shows, and has caught it again. "
        "Immunity after an episode is partial and wanes, so a second episode is possible -- but the "
        "note has to say that this is a second one, ask what exposed them again (the household water "
        "source, a renewed outbreak, a funeral or a journey), and address that as well as the "
        "illness. Vaccination status belongs in the plan."),
    "recurrence_with_workup": (
        "This is at least the second episode of meningitis in this patient. A second episode is not "
        "bad luck; it is a reason to look for why. Treat the episode, and investigate the cause of "
        "recurrence in the plan: complement and terminal-pathway deficiency, asplenia or sickle cell "
        "disease, a skull-base defect or cerebrospinal fluid leak after head injury, HIV status, and "
        "immunisation history. The note names the earlier episode and says what is being looked for "
        "and why."),
    "second_incident": (
        "This is a second, separate incident of the same kind, well after the first was dealt with. "
        "It is perfectly possible to have one -- but the note has to show the clinician knew about "
        "the first: when it was, what was given then, and what that means for what is given now. A "
        "course already completed changes the treatment this time, and the note says how."),
    "decompensation": (
        "A true thyroid storm this soon after the last one is not credible, and the record already "
        "holds the earlier ones. Unless the observations above genuinely show a storm -- a very high "
        "temperature with an altered mental state and cardiovascular collapse together -- write this "
        "as a decompensation of thyrotoxicosis that is not under control, not as a fresh storm, and "
        "name the diagnosis accordingly. Say what let it slip: tablets stopped or run out, an "
        "infection, a dose never titrated. The plan addresses control for good -- definitive therapy "
        "discussed, not simply another course of the same tablets."),
}


def _load(cohort: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """One cohort's patients, keyed by MRN, and its EMR."""
    patients_file, emr_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    return {entry["mrn_no"]: entry for entry in patients}, emr


def _visit(encounters: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """One visit of a record, by the index it carries."""
    return next(encounter for encounter in encounters
                if (encounter.get("metadata") or {}).get("event_index") == event_index)


def earlier_episodes(encounters: List[Dict[str, Any]], family: str,
                     event_index: int) -> str:
    """What the record already holds about this illness, before this visit.

    Args:
        encounters: The patient's whole record.
        family: The illness, keyed into `FAMILIES`.
        event_index: The visit being rewritten, which ends the summary.

    Returns:
        One line per earlier visit: when it was, what was diagnosed, and what was given.
    """
    lines = []
    for encounter in visits_of(encounters, family):
        metadata = encounter.get("metadata") or {}
        if metadata.get("event_index") == event_index:
            break
        diagnoses = ", ".join(str(item.get("name") or "") for item in metadata.get("diagnoses") or [])
        given = ", ".join(f"{drug.get('drug_name')} for {drug.get('duration')}"
                          for drug in encounter.get("medications") or [])
        lines.append(f"- {metadata.get('date_offset')} ({metadata.get('setting')}): {diagnoses}."
                     f" Treated with: {given or 'nothing recorded'}.")
    return "\n".join(lines) or "- none recorded"


def _recorded_findings(encounter: Dict[str, Any]) -> str:
    """The measurements of a visit, which the rewrite may read but not change."""
    return json.dumps({"vitals": encounter.get("vitals") or {},
                       "lab_results": encounter.get("lab_results") or [],
                       "imaging_results": encounter.get("imaging_results") or []},
                      ensure_ascii=False)


def targets(cohort: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """Every visit of one cohort still to be rewritten.

    Args:
        cohort: `train` or `eval`.

    Yields:
        (patient, the visit, the listing row that says what is wrong with it).
    """
    patients, emr = _load(cohort)
    listing = json.loads(LISTING.read_text(encoding="utf-8")).get(cohort) or []
    for row in listing:
        patient, encounters = patients.get(row["mrn_no"]), emr.get(row["mrn_no"])
        if patient is None or not encounters:
            continue
        yield patient, _visit(encounters, row["event_index"]), row


def request_for(patient: Dict[str, Any], encounter: Dict[str, Any], row: Dict[str, Any],
                encounters: List[Dict[str, Any]], cohort: str) -> Dict[str, Any]:
    """The batch request that rewrites one visit.

    Args:
        patient: The patient's biodata entry.
        encounter: The visit being rewritten.
        row: The listing row, carrying the illness and the repair it needs.
        encounters: The patient's whole record, read for the earlier episodes.
        cohort: `train` or `eval`, carried in the request id so the answer knows where to go.

    Returns:
        One request, as `write_input` wants it.
    """
    system_prompt, user_template = split_system_user(REPEAT_EPISODE_REWRITE_PROMPT)
    metadata = encounter.get("metadata") or {}
    fields = dict(flatten_patient_for_prompt(patient))
    fields.update(illness=row["family"],
                  visit_offset=str(metadata.get("date_offset") or "").lstrip("-"),
                  setting=metadata.get("setting"),
                  severity=metadata.get("severity"),
                  earlier_episodes=earlier_episodes(encounters, row["family"], row["event_index"]),
                  repair_brief=THE_BRIEF[row["repair"]],
                  recorded_findings_json=_recorded_findings(encounter),
                  current_note_json=json.dumps((encounter.get("note") or {}).get("note") or {},
                                               ensure_ascii=False),
                  current_diagnoses_json=json.dumps(metadata.get("diagnoses") or [], ensure_ascii=False),
                  current_medications_json=json.dumps(encounter.get("medications") or [],
                                                      ensure_ascii=False),
                  known_frequencies=", ".join(sorted(KNOWN_FREQUENCIES)),
                  known_routes=", ".join(sorted(KNOWN_ROUTES)))
    return {"custom_id": f"{cohort}:{patient['mrn_no']}:{row['event_index']}",
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user_template.format(**fields)}]}


def requests_for(cohort: str) -> Iterator[Dict[str, Any]]:
    """Every rewrite request for one cohort."""
    _, emr = _load(cohort)
    for patient, encounter, row in targets(cohort):
        yield request_for(patient, encounter, row, emr[row["mrn_no"]], cohort)


__all__ = ["COHORTS", "FAMILIES", "THE_BRIEF", "earlier_episodes", "requests_for", "targets"]
