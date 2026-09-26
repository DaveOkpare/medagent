"""Rewrite the EMR notes that repeat an earlier note for the same patient.

`viz.semantic_checks.check_duplicate_notes` finds encounters whose note is a near copy of one written
earlier for the same patient. The clinical facts in those notes are sound; what is missing is that two
visits months apart were written by the same hand from the same sentences. This builds one tailored
rewrite request per repeat, sends them through the Together batch API, and puts the answers back.

The clinical content is fixed: the vitals, laboratory results, imaging, orders and diagnoses are given
to the model and must survive unchanged. What varies is how the visit is documented -- its structure,
the scenario that brought the patient in, what the note foregrounds, and the clinician's habits.

Stages, run in order:

    build     write the batch input and the index that maps each request back to its encounter
    submit    upload the input and start the batch job
    status    report how far the job has got
    collect   download the answers, check them, and write them into the EMR
"""

import argparse
import json
import os
import re
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

import semantic_checks as checks

DATA_DIR = ROOT / "data"
WORK_DIR = Path(os.environ.get("NOTE_DIVERSITY_DIR") or "/tmp/note_diversity")
COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}

MODEL = "openai/gpt-oss-120b"
# A copied note is a failure of invention, so the sampler is given room to invent.
TEMPERATURE = 0.9
TOP_P = 0.95
# gpt-oss-120b thinks before it answers and both halves come out of this budget, so the cap has to
# cover the reasoning as well as the note: around 550 tokens of thought and 500 of note, with room.
MAX_TOKENS = 4000
BATCH_ENDPOINT = "/v1/chat/completions"

# How much of a neighbouring note to quote as something this one must not sound like.
OPENING_CHARS = 140
MAX_OPENINGS = 12
# How much of a chat segment's brief to carry, which is long and mostly instructions to the actors.
SEGMENT_CHARS = 320

STRUCTURES = (
    "flowing narrative prose, no lists",
    "problem-oriented, each problem numbered and carried through to its own plan",
    "short headed paragraphs inside each field",
    "terse clinical shorthand, abbreviations and sentence fragments",
    "a chronological account of the interval, dated step by step",
)
SCENARIOS = (
    "a first presentation of this complaint, taken from the beginning",
    "an interval review since the last visit, built around what has changed",
    "a review called because the investigations came back",
    "an unscheduled return because the symptoms got worse",
    "a routine follow-up in which a second, unrelated issue surfaces",
    "a visit driven by a problem getting the medicine: a refill, a stock-out, or the cost",
    "a visit the family insisted on, the patient less convinced",
    "a check after a recent discharge",
    "opportunistic attention to this problem during a visit booked for something else",
)
EMPHASES = (
    "what the patient can and cannot do at home and at work",
    "adherence, and what actually gets in the way of it",
    "cost, transport and the distance to the facility",
    "who in the household decides and who came along",
    "the herbal or traditional remedies already tried, named plainly",
    "the patient's own explanation of what is wrong, quoted",
    "the red flags taught and how they were checked for understanding",
    "the differential weighed out loud, and why each alternative was kept or dropped",
    "feeding, appetite and weight",
    "the effect on school, work or income",
)
VOICES = (
    "a busy registrar who documents the minimum that is defensible",
    "a consultant who writes out the reasoning in full",
    "a nurse-led review, strongest on observations and on what was explained",
    "a teaching note that names the differential for the benefit of a student",
    "plain language a referring health worker could act on",
    "a clinician who records the patient's own words and the interpreter's",
)


@dataclass(frozen=True)
class NoteTask:
    """One note to rewrite, with everything the request needs."""

    cohort: str
    mrn: str
    event_index: int
    patient: Dict[str, Any]
    event: Dict[str, Any]
    openings: Tuple[str, ...]
    segments: Tuple[str, ...]
    style: Tuple[str, str, str, str]

    @property
    def custom_id(self) -> str:
        """The identifier that carries this task through the batch and back."""
        return f"{self.cohort}:{self.mrn}:{self.event_index}"

    @property
    def fields(self) -> Tuple[str, ...]:
        """The note's field names, which the rewrite must return unchanged."""
        return tuple((self.event.get("note") or {}).get("note") or {})


def duplicate_targets(cohort: str) -> List[Tuple[str, int]]:
    """The encounters whose note repeats an earlier one, as the cohort checks see them.

    Args:
        cohort: `train` or `eval`.

    Returns:
        (mrn, event_index) pairs, in cohort order.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    context = checks.cohort_context(patients, emr)
    targets = []
    for patient in patients:
        mrn = patient["mrn_no"]
        record = checks.build_record(patient, emr.get(mrn) or [], seeds.get(mrn) or {})
        for finding in checks.semantic_findings(record, context):
            if finding.code == "duplicate_note":
                targets.append((mrn, int(finding.nodes[1].split(":X")[1])))
    return targets


def _first_sentence(text: str) -> str:
    """The opening of a note field, as much of it as identifies the formula it was written to."""
    return re.sub(r"\s+", " ", text).strip()[:OPENING_CHARS]


def _openings(events: List[Dict[str, Any]], event_index: int) -> Tuple[str, ...]:
    """How this patient's other notes begin, so the rewrite can avoid sounding like them."""
    seen = []
    for event in events:
        if event["metadata"]["event_index"] == event_index:
            continue
        note = (event.get("note") or {}).get("note") or {}
        opening = next((value for value in note.values() if isinstance(value, str) and value.strip()), "")
        if opening:
            seen.append(_first_sentence(opening))
    return tuple(dict.fromkeys(seen))[:MAX_OPENINGS]


def _segments_for(seed: Dict[str, Any], event_index: int) -> Tuple[str, ...]:
    """What the patient discussed in chat about this visit, and what else they came to talk about."""
    linked, other = [], []
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            brief = (f"[{segment.get('discussion_type')}] {segment.get('specific_condition_name')}: "
                     f"{re.sub(r'\\s+', ' ', str(segment.get('details') or ''))[:SEGMENT_CHARS]}")
            target = linked if event_index in (segment.get("linked_emr_event_indices") or []) else other
            target.append(brief)
    return tuple(linked + other[:2])


def _style_for(mrn: str, position: int) -> Tuple[str, str, str, str]:
    """A documentation style for the n-th rewrite of one patient, different from that patient's others.

    Args:
        mrn: The patient's medical record number, which seeds the choice.
        position: Which of this patient's rewrites this is.

    Returns:
        (structure, scenario, emphasis, voice). The strides are coprime with each axis, so a patient's
        rewrites walk the axes independently rather than repeating a combination.
    """
    seed = zlib.crc32(mrn.encode())
    return (STRUCTURES[(seed + position) % len(STRUCTURES)],
            SCENARIOS[(seed + 2 * position + 1) % len(SCENARIOS)],
            EMPHASES[(seed + 3 * position + 2) % len(EMPHASES)],
            VOICES[(seed + 5 * position + 3) % len(VOICES)])


def tasks_for(cohort: str) -> Iterator[NoteTask]:
    """Every rewrite this cohort needs, with its context assembled.

    Args:
        cohort: `train` or `eval`.

    Yields:
        One task per repeated note.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = {entry["mrn_no"]: entry for entry in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    position: Dict[str, int] = {}
    for mrn, event_index in duplicate_targets(cohort):
        events = emr.get(mrn) or []
        event = next((entry for entry in events if entry["metadata"]["event_index"] == event_index), None)
        if event is None:
            continue
        position[mrn] = position.get(mrn, -1) + 1
        yield NoteTask(cohort=cohort, mrn=mrn, event_index=event_index, patient=patients[mrn], event=event,
                       openings=_openings(events, event_index), segments=_segments_for(seeds.get(mrn) or {}, event_index),
                       style=_style_for(mrn, position[mrn]))


SYSTEM_PROMPT = (
    "You are an experienced clinician in an African health system, writing up a visit in the patient's "
    "record. You write the way a real clinician writes: for the next person who will read the chart, in "
    "that facility's register, without boilerplate. Two visits months apart are never written in the "
    "same sentences. Reply with one JSON object and nothing else: no prose around it, no code fence."
)

CONSTRAINTS = (
    "Rules that cannot be broken:",
    "1. Return exactly the JSON keys listed under FIELDS, every value a string. No other keys.",
    "2. Every vital sign, laboratory value, imaging finding, diagnosis and medication order given below "
    "must appear in the note with its value unchanged. Invent no drug, no test, no measurement.",
    "3. State every order's drug, dose, unit, route, frequency and duration. In a numbered plan write "
    "it as '<drug> <dose> <unit> <route> <frequency>, <duration>'; in flowing prose write it as prose, "
    "once, without repeating it in brackets.",
    "4. Never write that a friend, colleague, neighbour or co-worker attended.",
    "5. Name no past or background condition that is not in this patient's problem list.",
    "6. Keep British clinical spelling: haemorrhage, oedema, paracetamol, anaemia.",
    "7. Do not open with, or paraphrase, any of the openings under ALREADY USED.",
    "8. Write as much as the visit warrants, at least as full as the note being replaced.",
    "9. State a gestational age only if one is given above. The patient being pregnant is not a "
    "licence to decide how many weeks along, which the rest of the record already dates.",
)


def _patient_block(task: NoteTask) -> str:
    """Who the patient is, in the terms the record holds them."""
    patient, social = task.patient, task.patient.get("sociocultural") or {}
    return json.dumps({
        "name": patient.get("name"), "age": patient.get("age"), "sex": patient.get("sex"),
        "nationality": patient.get("nationality"), "language": patient.get("language"),
        "occupation": patient.get("occupation"), "address": patient.get("address"),
        "marital_status": patient.get("marital_status"), "has_insurance": patient.get("has_insurance"),
        "health_literacy": patient.get("health_literacy"), "disposition": patient.get("disposition"),
        "who_is_consulting": patient.get("consultation_type"), "proxy_details": patient.get("proxy_details"),
        "problem_list": patient.get("medical_conditions"), "pregnancy_status": patient.get("pregnancy_status"),
        "weight_kg": patient.get("weight_kg"), "height_cm": patient.get("height_cm"),
        "education": social.get("education_level"), "income": social.get("socioeconomic_status"),
        "residence": social.get("residence_type"), "km_to_facility": social.get("distance_to_nearest_facility_km"),
        "household": social.get("household_structure"), "decision_maker": social.get("health_decision_maker"),
        "traditional_medicine": social.get("traditional_medicine_use"), "religion": social.get("religion"),
    }, ensure_ascii=False, indent=1)


def _encounter_block(task: NoteTask) -> str:
    """The visit's fixed clinical record: what was found, ordered and recorded."""
    event, note = task.event, task.event.get("note") or {}
    return json.dumps({
        "when": event["metadata"].get("date_offset"), "setting": event["metadata"].get("setting"),
        "severity": event["metadata"].get("severity"), "acuity": event["metadata"].get("acuity"),
        "condition": event["metadata"].get("linked_condition"), "diagnoses": event["metadata"].get("diagnoses"),
        "note_type": note.get("note_type"), "clinician": note.get("author_role"),
        "vitals": event.get("vitals"), "laboratory": event.get("lab_results"),
        "imaging": event.get("imaging_results"), "orders": event.get("medications"),
    }, ensure_ascii=False, indent=1)


def request_for(task: NoteTask) -> Dict[str, Any]:
    """The batch request that rewrites one note.

    Args:
        task: The note to rewrite and its context.

    Returns:
        One line of the batch input file.
    """
    structure, scenario, emphasis, voice = task.style
    prompt = "\n\n".join((
        "PATIENT\n" + _patient_block(task),
        "THIS VISIT (clinical facts are fixed)\n" + _encounter_block(task),
        "FIELDS (return exactly these keys)\n" + json.dumps(list(task.fields)),
        "THE NOTE BEING REPLACED (it repeats an earlier note; keep its clinical content, discard its "
        "wording)\n" + json.dumps((task.event.get("note") or {}).get("note") or {}, ensure_ascii=False, indent=1),
        "ALREADY USED by this patient's other notes -- do not sound like these\n"
        + "\n".join(f"- {opening}" for opening in task.openings),
        "WHAT THIS PATIENT DISCUSSED IN THE CLINIC'S CHAT SERVICE (context, not to be quoted)\n"
        + "\n".join(f"- {segment}" for segment in task.segments),
        "HOW TO WRITE THIS ONE\n"
        f"- structure: {structure}\n- the visit is: {scenario}\n"
        f"- foreground: {emphasis}\n- documented by: {voice}",
        "\n".join(CONSTRAINTS),
    ))
    return {"custom_id": task.custom_id,
            "body": {"model": MODEL, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
                     "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": prompt}]}}


INPUT_FILE = "note_rewrites.jsonl"
INDEX_FILE = "note_rewrites_index.json"
JOB_FILE = "note_rewrites_job.json"
OUTPUT_FILE = "note_rewrites_out.jsonl"
REPORT_FILE = "note_rewrites_report.json"

FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.S)
COMPANION = re.compile(r"attended with (?:a|his|her|their) (?:friend|colleague|neighbou?r|co-?worker|roommate)", re.I)
# A rewrite that loses this much of the original has dropped clinical content rather than reworded it.
MIN_LENGTH_RATIO = 0.6
# The corpus writes clinical text with typographic hyphens and thin spaces, so a drug name may be
# spelled "co-trimoxazole" in the order and "co‑trimoxazole" in the note. Comparisons fold them; the
# note keeps them, because that is how the rest of the corpus reads.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})
# A field the original left as nothing, or as "None", is not a field the rewrite has to fill.
UNFILLED = {"", "none", "n/a", "nil"}


def _folded(text: str) -> str:
    """Text with typographic hyphens and thin spaces folded to their plain forms, for comparing."""
    return text.translate(TYPOGRAPHY).lower()


def _stored(written: Any, original: Any) -> str:
    """What to keep for one field: the rewrite, or the original where the rewrite left it unfilled."""
    return str(written).strip() if not _unfilled(written) else str(original if original is not None else "")


def _names_for(drug: str) -> Tuple[str, ...]:
    """The ways a note may legitimately name one order.

    A combination product is written either whole or by its components, so any component counts as
    having recorded it.

    Args:
        drug: The order's drug name.

    Returns:
        The acceptable spellings, folded for comparing.
    """
    head = _folded(drug).split()[0] if drug.strip() else ""
    return tuple(dict.fromkeys(part for part in (head, *head.split("/")) if len(part) > 3))


def _unfilled(value: Any) -> bool:
    """Whether a note field holds nothing worth keeping."""
    return str(value or "").strip().lower() in UNFILLED


def build() -> int:
    """Write the batch input and the index that maps each request back to its encounter.

    Returns:
        How many requests were written.
    """
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    index, written = {}, 0
    with (WORK_DIR / INPUT_FILE).open("w", encoding="utf-8") as handle:
        for cohort in COHORT_FILES:
            for task in tasks_for(cohort):
                handle.write(json.dumps(request_for(task), ensure_ascii=False) + "\n")
                index[task.custom_id] = {"cohort": task.cohort, "mrn": task.mrn,
                                         "event_index": task.event_index, "fields": list(task.fields),
                                         "style": list(task.style)}
                written += 1
    (WORK_DIR / INDEX_FILE).write_text(json.dumps(index, indent=1), encoding="utf-8")
    return written


def _client():
    """The Together client, which reads its key from the environment."""
    import together

    key = os.environ.get("TOGETHER_API_KEY")
    if not key:
        msg = "TOGETHER_API_KEY is not set"
        raise RuntimeError(msg)
    return together.Together(api_key=key)


def submit() -> str:
    """Upload the batch input and start the job.

    Returns:
        The batch job id.
    """
    client = _client()
    uploaded = client.files.upload(file=WORK_DIR / INPUT_FILE, purpose="batch-api", check=False)
    created = client.batches.create(endpoint=BATCH_ENDPOINT, input_file_id=uploaded.id)
    job_id = created.job.id
    (WORK_DIR / JOB_FILE).write_text(json.dumps({"input_file_id": uploaded.id, "job_id": job_id}), encoding="utf-8")
    return job_id


def status() -> Dict[str, Any]:
    """How far the batch job has got.

    Returns:
        The job's status, progress and output file, if it has one yet.
    """
    job_id = json.loads((WORK_DIR / JOB_FILE).read_text(encoding="utf-8"))["job_id"]
    job = _client().batches.retrieve(job_id)
    return {"status": job.status, "progress": job.progress, "output_file_id": job.output_file_id,
            "error": job.error, "error_file_id": job.error_file_id}


def download() -> int:
    """Fetch the finished batch's answers.

    Returns:
        How many answer lines were written.
    """
    reported = status()
    if not reported["output_file_id"]:
        msg = f"batch has no output yet: {reported}"
        raise RuntimeError(msg)
    downloaded = _client().files.content(reported["output_file_id"])
    (WORK_DIR / OUTPUT_FILE).write_bytes(downloaded.read())
    return sum(1 for _ in (WORK_DIR / OUTPUT_FILE).open(encoding="utf-8"))


def _completion_text(answer: Dict[str, Any]) -> str:
    """The model's reply, wherever the batch envelope put it."""
    for holder in (answer.get("response") or {}, answer):
        body = holder.get("body") if isinstance(holder.get("body"), dict) else holder
        choices = (body or {}).get("choices") or []
        if choices:
            return (choices[0].get("message") or {}).get("content") or ""
    return ""


def _parsed(text: str) -> Optional[Dict[str, str]]:
    """The JSON object in a reply, or `None` when there is not one."""
    stripped = FENCE.sub("", text).strip()
    opening = stripped.find("{")
    if opening < 0:
        return None
    try:
        parsed = json.loads(stripped[opening: stripped.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _rejection(rewrite: Dict[str, str], entry: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """Why this rewrite cannot be trusted into the record, or `None` when it can.

    Args:
        rewrite: The model's proposed note.
        entry: The index entry, which holds the fields the note must have.
        event: The encounter being rewritten.

    Returns:
        A short reason, or `None`.
    """
    original = (event.get("note") or {}).get("note") or {}
    if set(rewrite) != set(entry["fields"]):
        return "fields differ"
    if any(_unfilled(rewrite[field]) and not _unfilled(original.get(field)) for field in entry["fields"]):
        return "empties a field the original had filled"
    written = " ".join(str(value) for value in rewrite.values())
    if len(written) < MIN_LENGTH_RATIO * len(" ".join(str(value) for value in original.values())):
        return "much shorter than the note it replaces"
    if COMPANION.search(written):
        return "reintroduces a companion from the chat"
    folded = _folded(written)
    missing = [str(order.get("drug_name")) for order in event.get("medications") or []
               if not any(name in folded for name in _names_for(str(order.get("drug_name") or "")))]
    return f"drops the order for {missing[0]}" if missing else None


def collect() -> Dict[str, Any]:
    """Check the batch's answers and write the ones that hold up into the EMR.

    Returns:
        Counts of notes replaced and of answers refused, by reason.
    """
    index = json.loads((WORK_DIR / INDEX_FILE).read_text(encoding="utf-8"))
    emr = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
           for cohort, files in COHORT_FILES.items()}
    # The corpus can move while a batch runs, so a note is only replaced while it is still a copy.
    still_copies = {f"{cohort}:{mrn}:{index_}" for cohort in COHORT_FILES
                    for mrn, index_ in duplicate_targets(cohort)}
    replaced, refused = 0, {}
    for line in (WORK_DIR / OUTPUT_FILE).open(encoding="utf-8"):
        answer = json.loads(line)
        entry = index.get(answer.get("custom_id"))
        if entry is None:
            refused["unknown request"] = refused.get("unknown request", 0) + 1
            continue
        event = next((candidate for candidate in emr[entry["cohort"]].get(entry["mrn"]) or []
                      if candidate["metadata"]["event_index"] == entry["event_index"]), None)
        rewrite = _parsed(_completion_text(answer))
        reason = ("no longer a copy" if answer["custom_id"] not in still_copies else
                  "no JSON in reply" if rewrite is None else
                  "encounter is gone" if event is None else _rejection(rewrite, entry, event))
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            continue
        previous = (event.get("note") or {}).get("note") or {}
        event["note"]["note"] = {field: _stored(rewrite[field], previous.get(field)) for field in entry["fields"]}
        replaced += 1
    for cohort, files in COHORT_FILES.items():
        (DATA_DIR / files[1]).write_text(json.dumps(emr[cohort], indent=2, ensure_ascii=False), encoding="utf-8")
    report = {"replaced": replaced, "refused": refused}
    (WORK_DIR / REPORT_FILE).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


STAGES = {"build": lambda: {"requests": build()}, "submit": lambda: {"job_id": submit()},
          "status": status, "download": lambda: {"lines": download()}, "collect": collect}


def main() -> None:
    """Run one stage of the rewrite, named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(STAGES))
    print(json.dumps(STAGES[parser.parse_args().stage](), indent=1, default=str))


if __name__ == "__main__":
    main()
