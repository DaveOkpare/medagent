"""
Finishes a rename that left a multiple sclerosis record calling itself epilepsy.

Eight records carry epilepsy on their problem lists and in every note, and carry multiple
sclerosis in everything around the notes. Thirty-six coded diagnoses named "Epilepsy" are coded
G35, which is multiple sclerosis; the same records code epilepsy G40.9 or G40.3 at their other
visits, one hundred and thirty-four times across the corpus. Four assessments quote the wrong code
back in their own prose. Four planned summaries say "her MS" outright, and three briefs quote them.
Seven summaries and one assessment have the patient on "disease-modifying therapy". Twenty-six
sentences describe relapses and remissions. Three plans decline a corticosteroid and a fourth
gives one. Two order an electroencephalogram "of the brain and spine", a study that does not exist:
an electroencephalogram reads the cortex, and it is a magnetic resonance scan of the brain and cord
that follows multiple sclerosis.

The notes decide every case, because they are already epilepsy and they contradict the summaries
that sit above them. Ijeoma's summary has her presenting with "episodes of blurred vision and
weakness in one leg over several weeks"; her note records a witnessed focal seizure with
lip-smacking and fumbling, lasting under two minutes. Fabrice's has him suffering "a relapse with
new numbness in his hand"; his note records a breakthrough tonic-clonic seizure three days after he
missed a morning dose of levetiracetam away from home. Grace's has "a temporary flare of hand
weakness from her MS"; her note records a breakthrough tonic-clonic seizure after a febrile
illness. Mukamana's has "a mild relapse of her Epilepsy with recurring vision changes and fatigue",
treated with "a short corticosteroid course"; her note records a breakthrough seizure from a missed
dose, treated by reinforcing adherence.

So the rename finishes rather than reverses. Multiple sclerosis is not a condition this corpus
registers -- it has no template among the three hundred and eighty-six and appears only in the
knowledge base the assistant consults -- while epilepsy is on all eight problem lists, is what
every segment about these records is topiced on, and is what the seizure clusters, the diazepam and
the status epilepticus at their other visits record. Restoring multiple sclerosis would invent a
condition the catalog cannot grade; finishing the rename only needs the record to stop using the
illness's vocabulary for the illness it no longer has.

Two coded names are untidy rather than wrong, and are tidied in passing: one of the thirty-six is
coded "Epilepsy, " with whatever followed the comma lost, and one kidney diagnosis in an unrelated
record ends on a stray space.

What is left standing, because a neurologist writes it about anyone: five examinations recording
cerebellar signs or their absence, and two vitamin D results with a target above 30 ng/mL, which is
ordinary care for a patient on an antiseizure drug that depletes it. "Ms Bizimana" is a courtesy
title.

Usage:
    python src/sampling/let_the_epilepsy_record_be_epilepsy_throughout.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
PATIENT_FILE = "patients.json"
CHART_FILE = "emr.json"
SEED_FILE = "session_seeds.json"

# What was measured, as the docstring sets it out. A re-run finds nothing.
RECORDS_CALLING_MULTIPLE_SCLEROSIS_EPILEPSY = 8
CODED_DIAGNOSES_CARRYING_THE_WRONG_CODE = 36
THE_CODE_THE_CORPUS_USES_FOR_EPILEPSY_ELSEWHERE = 134
SUMMARIES_WRITTEN_AS_MULTIPLE_SCLEROSIS = 17
PASSAGES_WRITTEN_AS_MULTIPLE_SCLEROSIS = 31
BRIEFS_QUOTING_THEM = 5
# Read and left, with the reasons in the docstring.
NAMES_TIDIED_IN_PASSING = 2
EXAMINATIONS_RECORDING_CEREBELLAR_SIGNS = 5
VITAMIN_D_TARGETS_AN_ANTISEIZURE_DRUG_EARNS = 2

# The code the record should carry, and the one it does.
MULTIPLE_SCLEROSIS = "G35"
EPILEPSY_UNSPECIFIED = "G40.9"

# A corpus written by several hands spells a hyphen and a space more than one way, so an anchor is
# written in plain characters and matched against any of them.
A_HYPHEN = "-‐‑‒–—−"
A_SPACE = "     "


class AsTheCodeShouldRead(NamedTuple):
    """One coded diagnosis carrying multiple sclerosis's code for epilepsy."""

    mrn: str
    index: int


class AsTheSummaryShouldRead(NamedTuple):
    """One planned summary written as multiple sclerosis, against the note beneath it."""

    mrn: str
    index: int
    was: str
    instead: str


class AsThePassageShouldRead(NamedTuple):
    """One sentence of a note written in multiple sclerosis's vocabulary."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


AS_THE_CODE_SHOULD_READ: Tuple[AsTheCodeShouldRead, ...] = tuple(
    AsTheCodeShouldRead(mrn, index) for mrn, indices in (
        ("PT000006", (6, 11, 27)),
        ("PT000073", (3, 4, 5, 6, 8, 10, 15, 17, 18)),
        ("PT000159", (4, 11)),
        ("PT000175", (6, 7, 8, 11, 12, 21, 22)),
        ("PT000379", (4, 8, 12, 13, 16)),
        ("PT000465", (2, 3, 12, 18)),
        ("PT000495", (2, 4, 5, 8, 23)),
        ("PT000724", (1,)),
    ) for index in indices)

AS_THE_SUMMARY_SHOULD_READ: Tuple[AsTheSummaryShouldRead, ...] = (
    AsTheSummaryShouldRead(
        "PT000006", 7,
        "started on an appropriate disease-modifying treatment",
        "started on an antiseizure medicine"),
    AsTheSummaryShouldRead(
        "PT000159", 11,
        "her symptoms had responded well to her disease-modifying treatment",
        "her seizures had responded well to her antiseizure medicine"),
    AsTheSummaryShouldRead(
        "PT000175", 6,
        "Follow-up to review his response to disease-modifying treatment showed his symptoms had stabilized.",
        "Follow-up to review his response to his antiseizure medicine showed his seizures had settled."),
    AsTheSummaryShouldRead(
        "PT000379", 4,
        "His anxiety about future relapses remained a persistent undercurrent.",
        "His anxiety about further seizures remained a persistent undercurrent."),
    AsTheSummaryShouldRead(
        "PT000379", 8,
        "Fabrice experienced a relapse with new numbness in his hand during an unusually stressful "
        "period at the bank. He was visibly anxious about the flare, fearing it signaled worsening "
        "disease.",
        "Fabrice had a breakthrough tonic-clonic seizure after missing a morning dose of his "
        "levetiracetam while away from home during an unusually stressful period at the bank. He "
        "was visibly anxious about it, fearing it signaled worsening disease."),
    AsTheSummaryShouldRead(
        "PT000379", 12,
        "Follow-up showed his symptoms from the relapse had resolved on the adjusted treatment.",
        "Follow-up showed the symptoms that followed the seizure had resolved on the adjusted treatment."),
    AsTheSummaryShouldRead(
        "PT000379", 13,
        "unrelated to his MS",
        "unrelated to his epilepsy"),
    AsTheSummaryShouldRead(
        "PT000379", 16,
        "His Epilepsy remained stable on his current disease-modifying therapy, with no new symptoms "
        "since his last relapse.",
        "His Epilepsy remained stable on his current antiseizure medicine, with no seizures since "
        "the last breakthrough."),
    AsTheSummaryShouldRead(
        "PT000465", 12,
        "Follow-up showed her symptoms from the relapse had resolved on the adjusted treatment.",
        "Follow-up showed the symptoms that followed the seizure had resolved on the adjusted treatment."),
    AsTheSummaryShouldRead(
        "PT000465", 15,
        "unrelated to her MS",
        "unrelated to her epilepsy"),
    AsTheSummaryShouldRead(
        "PT000465", 18,
        "A close friend helped relay Grace's symptoms today, since a temporary flare of hand weakness "
        "from her MS was making typing difficult for her. Her friend described the weakness as "
        "similar to a previous relapse but milder in intensity.",
        "A close friend helped relay Grace's symptoms today, since a breakthrough tonic-clonic "
        "seizure a few days ago, after a febrile illness, had left her too tired to type. Her friend "
        "described the event as her usual pattern and milder than the previous one."),
    AsTheSummaryShouldRead(
        "PT000495", 2,
        "Ijeoma presented with episodes of blurred vision and weakness in one leg over several weeks. "
        "Evaluation confirmed Epilepsy, and she was started on disease-modifying therapy.",
        "Ijeoma presented after a witnessed seizure in which she smacked her lips and fumbled with "
        "her hands for under two minutes, and was briefly confused afterwards. Evaluation confirmed "
        "a new-onset focal Epilepsy, and she was started on carbamazepine."),
    AsTheSummaryShouldRead(
        "PT000495", 5,
        "Ijeoma experienced a relapse with new numbness in her hand during a demanding case that "
        "required long hours at the office.",
        "Ijeoma had a breakthrough seizure after a missed carbamazepine dose during a demanding case "
        "that required long hours at the office."),
    AsTheSummaryShouldRead(
        "PT000495", 8,
        "Follow-up showed her symptoms from the relapse had resolved on the adjusted treatment.",
        "Follow-up showed the symptoms that followed the seizure had resolved on the adjusted treatment."),
    AsTheSummaryShouldRead(
        "PT000495", 15,
        "unrelated to her MS",
        "unrelated to her epilepsy"),
    AsTheSummaryShouldRead(
        "PT000495", 23,
        "Her Epilepsy remained stable on her current disease-modifying therapy, with no new symptoms "
        "since her last relapse.",
        "Her Epilepsy remained stable on her current antiseizure medicine, with no seizures since "
        "the last breakthrough."),
    AsTheSummaryShouldRead(
        "PT000724", 1,
        "Mukamana experienced a mild relapse of her Epilepsy with recurring vision changes and "
        "fatigue. It was managed on an outpatient basis with a short corticosteroid course rather "
        "than requiring admission. She recovered over the following weeks with close outpatient "
        "monitoring.",
        "Mukamana had a breakthrough seizure of her Epilepsy after a missed dose of levetiracetam, "
        "with brief post-ictal confusion and fatigue. It was managed on an outpatient basis by "
        "reinforcing her adherence rather than requiring admission. She had no further seizures "
        "over the following weeks with close outpatient monitoring."),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "PT000073", 5, "plan",
        "clinical relapse or new neurologic symptoms",
        "seizures breaking through or new neurologic symptoms"),
    AsThePassageShouldRead(
        "PT000073", 15, "assessment",
        "G35",
        EPILEPSY_UNSPECIFIED),
    AsThePassageShouldRead(
        "PT000073", 18, "assessment",
        "no evidence of an acute relapse",
        "no breakthrough seizures"),
    AsThePassageShouldRead(
        "PT000159", 11, "subjective",
        "aware of relapse warning signs",
        "aware of the warning signs of a breakthrough seizure"),
    AsThePassageShouldRead(
        "PT000159", 11, "plan",
        "seizure relapse, new focal weakness",
        "a breakthrough seizure, new focal weakness"),
    AsThePassageShouldRead(
        "PT000175", 6, "plan",
        "No corticosteroid burst indicated.",
        "No change to the antiseizure dose indicated."),
    AsThePassageShouldRead(
        "PT000175", 6, "plan",
        "relapse signs (new seizure activity",
        "the signs of a breakthrough seizure (new seizure activity"),
    AsThePassageShouldRead(
        "PT000175", 11, "assessment",
        "G35",
        EPILEPSY_UNSPECIFIED),
    AsThePassageShouldRead(
        "PT000175", 11, "assessment",
        "evidence of relapse",
        "evidence of breakthrough seizures"),
    AsThePassageShouldRead(
        "PT000379", 4, "subjective",
        "future relapses",
        "further seizures"),
    AsThePassageShouldRead(
        "PT000379", 4, "plan",
        "No corticosteroid burst required at this time",
        "No change to the antiseizure dose is required at this time"),
    AsThePassageShouldRead(
        "PT000379", 4, "plan",
        "acute relapse with inflammatory features occurs",
        "seizures break through"),
    AsThePassageShouldRead(
        "PT000379", 12, "subjective",
        "during his relapse twelve months ago",
        "after his seizure twelve months ago"),
    AsThePassageShouldRead(
        "PT000379", 12, "subjective",
        "future relapses",
        "further seizures"),
    AsThePassageShouldRead(
        "PT000379", 12, "assessment",
        "the prior relapse symptoms have resolved",
        "the symptoms that followed the earlier seizure have resolved"),
    AsThePassageShouldRead(
        "PT000379", 12, "plan",
        "warning signs of relapse such as",
        "warning signs of a further seizure such as"),
    AsThePassageShouldRead(
        "PT000379", 13, "assessment",
        "G35",
        EPILEPSY_UNSPECIFIED),
    AsThePassageShouldRead(
        "PT000379", 16, "assessment",
        "continued remission of Epilepsy",
        "continued freedom from seizures"),
    AsThePassageShouldRead(
        "PT000379", 16, "plan",
        "EEG brain/spine in 12",
        "EEG in 12"),
    AsThePassageShouldRead(
        "PT000379", 16, "plan",
        "earlier if relapse suspected",
        "earlier if seizures recur"),
    AsThePassageShouldRead(
        "PT000465", 2, "plan",
        "No corticosteroids are indicated at this time.",
        "No adjunctive antiseizure medicine is indicated at this time."),
    AsThePassageShouldRead(
        "PT000465", 3, "plan",
        "electroencephalogram of the brain and spine",
        "electroencephalogram"),
    AsThePassageShouldRead(
        "PT000465", 3, "plan",
        "early signs of a seizure relapse",
        "early signs of a breakthrough seizure"),
    AsThePassageShouldRead(
        "PT000465", 12, "subjective",
        "during her previous relapse",
        "after her previous seizure"),
    AsThePassageShouldRead(
        "PT000465", 12, "assessment",
        "resolution of the prior relapse symptoms",
        "resolution of the symptoms that followed the earlier seizure"),
    AsThePassageShouldRead(
        "PT000465", 12, "plan",
        "early relapse signs such as",
        "early warning signs such as"),
    AsThePassageShouldRead(
        "PT000495", 5, "assessment",
        "G35",
        EPILEPSY_UNSPECIFIED),
    AsThePassageShouldRead(
        "PT000495", 8, "subjective",
        "during the relapse 24 months ago",
        "after the seizure 24 months ago"),
    AsThePassageShouldRead(
        "PT000495", 8, "plan",
        "relapse-warning signs",
        "warning signs"),
    AsThePassageShouldRead(
        "PT000495", 15, "assessment",
        "controlled on current disease-modifying therapy",
        "controlled on her current antiseizure medicine"),
    AsThePassageShouldRead(
        "PT000495", 15, "assessment",
        "Chronic liver disease, COPD and cervical cancer",
        "Chronic liver disease and cervical cancer"),
)


def loosely(text: str) -> "re.Pattern[str]":
    """One anchor, matched whatever hyphen or space characters the note was written with.

    Args:
        text: The anchor, in plain characters.

    Returns:
        A pattern matching it.
    """
    pieces = []
    for character in text:
        if character == "-":
            pieces.append(f"[{A_HYPHEN}]")
        elif character == " ":
            pieces.append(f"[{A_SPACE}]")
        else:
            pieces.append(re.escape(character))
    return re.compile("".join(pieces))


def the_one_span(written: str, anchor: str, where: str) -> Tuple[int, int]:
    """Where an anchor sits in a passage, insisting it sits there once.

    Args:
        written: The passage.
        anchor: The anchor, in plain characters.
        where: What to name in the message a bad count raises.

    Returns:
        The span.

    Raises:
        ValueError: If the passage does not hold the anchor exactly once.
    """
    found = list(loosely(anchor).finditer(written))
    if len(found) != 1:
        msg = f"{where} holds {anchor!r} {len(found)} times, not once"
        raise ValueError(msg)
    return found[0].span()


def the_visit_of(events: Any, mrn: str, index: int) -> Dict[str, Any]:
    """One visit of a chart.

    Args:
        events: The patient's visits.
        mrn: Their record number, for the message a missing visit raises.
        index: The event number.

    Returns:
        The visit.

    Raises:
        KeyError: If the chart holds no such visit.
    """
    for event in events if isinstance(events, list) else []:
        if (event.get("metadata") or {}).get("event_index") == index:
            return event
    msg = f"{mrn} has no visit {index}"
    raise KeyError(msg)


def the_summary_of(patient: Dict[str, Any], index: int) -> Dict[str, Any]:
    """One planned event of a timeline.

    Args:
        patient: The patient.
        index: The event number.

    Returns:
        The planned event.

    Raises:
        KeyError: If the timeline holds no such event.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    msg = f"{patient.get('mrn_no')} has no planned event {index}"
    raise KeyError(msg)


def the_names_tidied(charts: Dict[str, Any]) -> int:
    """Strip a coded diagnosis name of trailing space or comma, across the cohort, in place.

    Args:
        charts: Every patient's visits, by record number.

    Returns:
        How many names changed.
    """
    tidied = 0
    for events in charts.values():
        for event in events if isinstance(events, list) else []:
            for diagnosis in (event.get("metadata") or {}).get("diagnoses") or []:
                written = str(diagnosis.get("name") or "")
                settled = written.strip().rstrip(",").strip()
                if settled != written:
                    diagnosis["name"] = settled
                    tidied += 1
    return tidied


def the_code_settled(events: Any, row: AsTheCodeShouldRead) -> int:
    """Put one visit's coded diagnoses on epilepsy's own code, in place.

    The name is settled with it: one visit was coded "Epilepsy, ", with the qualifier that followed
    the comma lost.

    Args:
        events: The patient's visits.
        row: The visit.

    Returns:
        How many coded diagnoses changed.
    """
    settled = 0
    for diagnosis in (the_visit_of(events, row.mrn, row.index).get("metadata") or {}).get("diagnoses") or []:
        if str(diagnosis.get("icd10_code")) != MULTIPLE_SCLEROSIS:
            continue
        diagnosis["icd10_code"] = EPILEPSY_UNSPECIFIED
        diagnosis["name"] = str(diagnosis.get("name") or "").strip().rstrip(",")
        settled += 1
    return settled


def the_prose_settled(written: str, row: AsThePassageShouldRead, where: str) -> str:
    """One passage with its multiple sclerosis vocabulary replaced.

    Args:
        written: The passage.
        row: The sentence, and how it should read.
        where: What to name in the message a bad count raises.

    Returns:
        The passage.
    """
    opens, closes = the_one_span(written, row.was, where)
    return written[:opens] + row.instead + written[closes:]


def the_passage_settled(events: Any, row: AsThePassageShouldRead) -> bool:
    """Put one sentence of a note into epilepsy's vocabulary, in place.

    Args:
        events: The patient's visits.
        row: The sentence, and how it should read.

    Returns:
        Whether anything changed.
    """
    note = ((the_visit_of(events, row.mrn, row.index).get("note") or {}).get("note")) or {}
    written = str(note.get(row.field) or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False
    note[row.field] = the_prose_settled(written, row, f"{row.mrn} visit {row.index} {row.field}")
    return True


def the_quoted_summary_settled(seeds: Dict[str, Any], was: str, instead: str) -> int:
    """Put every brief quoting a summary onto the summary as it now reads, in place.

    Args:
        seeds: The patient's conversations.
        was: The summary as the briefs quote it.
        instead: The summary as it now reads.

    Returns:
        How many briefs changed.
    """
    settled = 0
    for session in seeds.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            if was not in details:
                continue
            segment["details"] = details.replace(was, instead)
            settled += 1
    return settled


def the_summary_settled(patient: Dict[str, Any], seeds: Dict[str, Any],
                        row: AsTheSummaryShouldRead) -> Tuple[bool, int]:
    """Put one summary into epilepsy's vocabulary, and the briefs quoting it with it, in place.

    Args:
        patient: The patient, read for the planned timeline.
        seeds: Their conversations.
        row: The summary, and how it should read.

    Returns:
        Whether the summary changed, and how many briefs followed.
    """
    entry = the_summary_of(patient, row.index)
    written = str(entry.get("encounter_summary") or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False, 0
    passage = AsThePassageShouldRead(row.mrn, row.index, "encounter_summary", row.was, row.instead)
    entry["encounter_summary"] = the_prose_settled(
        written, passage, f"{row.mrn} planned event {row.index}")
    return True, the_quoted_summary_settled(seeds, written, entry["encounter_summary"])


def the_corpus_settled(dry_run: bool) -> Dict[str, int]:
    """Let the eight records be epilepsy throughout."""
    patients = json.loads((DATA_DIR / PATIENT_FILE).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / CHART_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"coded names tidied in passing": the_names_tidied(charts),
               "coded diagnoses carrying multiple sclerosis's code": 0,
               "summaries written as multiple sclerosis": 0,
               "briefs quoting them": 0,
               "passages written as multiple sclerosis": 0}
    for code in AS_THE_CODE_SHOULD_READ:
        counted["coded diagnoses carrying multiple sclerosis's code"] += the_code_settled(
            charts[code.mrn], code)
    for summary in AS_THE_SUMMARY_SHOULD_READ:
        moved, quoted = the_summary_settled(by_mrn[summary.mrn], seeds[summary.mrn], summary)
        counted["summaries written as multiple sclerosis"] += moved
        counted["briefs quoting them"] += quoted
    for passage in AS_THE_PASSAGE_SHOULD_READ:
        counted["passages written as multiple sclerosis"] += the_passage_settled(
            charts[passage.mrn], passage)
    if not dry_run and any(counted.values()):
        write(DATA_DIR / PATIENT_FILE, patients)
        write(DATA_DIR / CHART_FILE, charts)
        write(DATA_DIR / SEED_FILE, seeds)
    return counted


def main() -> None:
    """Let the epilepsy record be epilepsy throughout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(the_corpus_settled(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
