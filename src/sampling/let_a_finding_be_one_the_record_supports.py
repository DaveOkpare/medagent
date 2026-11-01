"""Let a finding be one the record supports.

PT000298 has been named a major fault in six review rounds and twice marked for deletion, and ten
passes have already edited it. Reading it against the corpus, it is not a uniquely broken record:
it is the intersection of six small classes, and it holds a part of five of them. Faith Akpan is
twenty-two, carries hepatitis B, hepatitis C, the cirrhosis they have given her and an HIV
infection suppressed on treatment, and the spine of her record -- three years of monitoring ending
in a first decompensation a fortnight ago -- is coherent. What is wrong is six findings that
contradict something else the record already says.

The six, each measured across both cohorts:

    A sign the count beside it refutes (four visits in three records). Fifteen visits describe
    extensive oral or oesophageal candidiasis. Eleven name a CD4 below two hundred and one names
    forty-one, which is where that illness happens. Three name four hundred and eighty-six, and
    they are the three that `let_the_symptom_burden_name_the_disease_it_causes_it` re-pointed away
    from HIV: it argued the cause and said in as many words that it kept "its morphine, its
    loperamide and its fluconazole", and the fluconazole's own indication is the one finding only
    the discarded cause explains. So each takes the oral finding its new disease gives -- the
    angular stomatitis and smooth atrophic tongue of malnutrition in a failing liver, the uraemic
    fetor of a stage 5 kidney -- and the fourth visit, which named no count, follows the three.

    A discovery narrated at a visit that is not the discovery (six summaries in five records).
    Nineteen planned summaries open with a hepatitis C antibody "found at blood donation"; thirteen
    are the record's first hepatitis C visit and are what that template is for. Six are not:
    PT000285's comes at the tenth hepatitis C visit of a six-year record, and four records narrate
    the same discovery twice, twenty-five to sixty-one days apart. Each takes an opener its own
    record supports.

    A donation nobody of that age gives (one scene). Of the fifteen records, two were over
    sixty-five at the donation the scene dates. PT000285's is removed by the row above; PT000936
    was sixty-seven and a half, and her hepatitis C is found at a routine health screening, which
    is how the corpus finds PT000285's.

    A course length the note denies (four summaries). Twenty summaries state a hepatitis C course;
    sixteen agree with their note and ten notes state none. Four say twenty-four weeks where their
    own note orders twelve.

    An examination its own record denies (one visit). Forty-one visits record no stigmata of
    chronic liver disease. Reading the rest of each record for signs that are affirmed rather than
    denied leaves one: PT000298's hepatitis B review calls the liver and spleen non-palpable five
    months after two admissions found a firm nodular liver edge and splenomegaly, and a fortnight
    ago a third found them again.

    A reason the note denies (four summaries). Four read "tenofovir started given elevated ALT and
    viral load" above a note that puts the ALT within normal limits. All four notes give the reason
    they actually have, which is that the WHO criteria are met.

Refuted on the way, and recorded so the same ground is not walked twice:

    A palliative visit followed by routine life. Fifteen of the nineteen visits that link a
    home-based palliative team are followed by stable or mild ones. Symptom-focused care alongside
    chronic disease is this corpus's pattern and good practice, not a prognosis it then breaks.

    Near-identical planned summaries. One thousand and fifty-nine pairs in four hundred and
    ninety-seven records score above 0.90 once figures and durations are taken out. That is the
    generator's template, not a copied visit.

    A later visit claiming a shorter duration than an earlier one. Two hundred and ninety pairs in
    two hundred and twenty-eight records, counting only pairs inside one episode. Each visit's
    duration is drafted on its own.

    "Decompensated" without its signs re-affirmed. Sixty-four of a hundred and thirty-two. The
    label stands once earned, and three of the four visits that deny a sign are cardiac, where
    "no ascites" is an incidental negative.

    A redundant HIV antibody screen. Thirty-eight visits in twenty records run one on a patient
    already on antiretroviral therapy, and not one presents it as news. A reactive antibody in a
    known positive is a true result.

Usage:
    python src/sampling/let_a_finding_be_one_the_record_supports.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# Where a reading sits: the planned summary, one of the planned note highlights, or a field of the
# visit's own note.
THE_SUMMARY = "the planned summary"
THE_NOTE_HIGHLIGHTS = "the planned note highlights"


class AReadingTheRecordDenies(NamedTuple):
    """One reading something else in its own record contradicts, and what it says instead."""

    mrn: str
    at: int
    where: str
    was: str
    instead: str


# A sign the count beside it refutes. The shared sentence is written into the planned summary and
# the planned note highlights alike, and the briefs quote the summary, so
# `let_the_recap_quote_the_visit_it_cites` carries it the rest of the way.
A_WASTING_MOUTH_IN_A_FAILING_LIVER = (
    "Marked muscle wasting, angular stomatitis and a smooth atrophic tongue, sacral pressure area "
    "at risk, alert and oriented")
A_WASTING_MOUTH_IN_A_FAILING_KIDNEY = (
    "Marked muscle wasting, uraemic fetor with angular stomatitis, sacral pressure area at risk, "
    "alert and oriented")
AS_THE_SENTENCE_WAS_WRITTEN = (
    "Marked muscle wasting, extensive oral candidiasis, sacral pressure area at risk, alert and "
    "oriented")

A_SIGN_THE_COUNT_REFUTES: Tuple[AReadingTheRecordDenies, ...] = (
    AReadingTheRecordDenies("PT000298", 6, "objective",
                            "extensive oral candidiasis covering buccal mucosa",
                            "angular stomatitis and a smooth atrophic tongue"),
    AReadingTheRecordDenies("PT000298", 6, "assessment",
                            "pain, diarrhoea and oral candidiasis",
                            "pain, diarrhoea and a painful stomatitis"),
    AReadingTheRecordDenies("PT000298", 6, "plan",
                            "reassess oral candidiasis after course",
                            "reassess the stomatitis after course"),
    AReadingTheRecordDenies("PT000298", 6, THE_SUMMARY,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000298", 6, THE_NOTE_HIGHLIGHTS,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000054", 14, "objective",
                            "Marked muscle wasting, extensive oral candidiasis, sacral skin area",
                            "Marked muscle wasting, angular stomatitis and a smooth atrophic "
                            "tongue, sacral skin area"),
    AReadingTheRecordDenies("PT000054", 14, "plan",
                            "for 14 days for oral candidiasis.",
                            "for 14 days for angular stomatitis."),
    AReadingTheRecordDenies("PT000054", 14, THE_SUMMARY,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000054", 14, THE_NOTE_HIGHLIGHTS,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000054", 19, "objective",
                            "there is extensive oral candidiasis and",
                            "there is angular stomatitis with a smooth atrophic tongue and"),
    AReadingTheRecordDenies("PT000054", 19, "assessment",
                            "early satiety, oral candidiasis, chronic diarrhoea",
                            "early satiety, a painful stomatitis, chronic diarrhoea"),
    AReadingTheRecordDenies("PT000054", 19, "plan",
                            "treat the oral candidiasis as already prescribed",
                            "treat the stomatitis as already prescribed"),
    AReadingTheRecordDenies("PT000054", 19, THE_SUMMARY,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000054", 19, THE_NOTE_HIGHLIGHTS,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_LIVER),
    AReadingTheRecordDenies("PT000718", 3, "objective",
                            "marked muscle wasting, extensive oral candidiasis, a sacral pressure "
                            "area at risk",
                            "marked muscle wasting, uraemic fetor with angular stomatitis, a "
                            "sacral pressure area at risk"),
    AReadingTheRecordDenies("PT000718", 3, "plan",
                            "for a total of 14 days for oral candidiasis.",
                            "for a total of 14 days for angular stomatitis."),
    AReadingTheRecordDenies("PT000718", 3, THE_SUMMARY,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_KIDNEY),
    AReadingTheRecordDenies("PT000718", 3, THE_NOTE_HIGHLIGHTS,
                            AS_THE_SENTENCE_WAS_WRITTEN, A_WASTING_MOUTH_IN_A_FAILING_KIDNEY),
)

# A discovery narrated at a visit that is not the discovery. Each opener says what its own record
# says the visit is: a staging admission after years of monitoring, a review on treatment, or a
# review of an infection the chart has carried since its first visit.
A_SCENE_AT_THE_WRONG_VISIT: Tuple[AReadingTheRecordDenies, ...] = (
    AReadingTheRecordDenies("PT000298", 9, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 3 "
                            "months ago, with mild tiredness.",
                            "for staging of the chronic hepatitis C she has been monitored for "
                            "over three years, with mild tiredness."),
    AReadingTheRecordDenies("PT000298", 11, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 3 "
                            "months ago, with mild tiredness.",
                            "nine weeks into treatment for her chronic hepatitis C, with mild "
                            "tiredness."),
    AReadingTheRecordDenies("PT000273", 11, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 2 "
                            "months ago, with mild tiredness.",
                            "for review a month into treatment for his chronic hepatitis C, with "
                            "mild tiredness."),
    AReadingTheRecordDenies("PT000273", 11, "subjective",
                            "Patient reports that a screening test performed during a blood "
                            "donation two months ago was positive for hepatitis C antibodies.",
                            "Patient reports he is a month into the twelve-week course started "
                            "when his hepatitis C was found three months ago."),
    AReadingTheRecordDenies("PT000285", 13, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 3 "
                            "months ago, with mild tiredness.",
                            "for review of the chronic hepatitis C he has been monitored for over "
                            "six years, with mild tiredness."),
    AReadingTheRecordDenies("PT000862", 2, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 2 "
                            "months ago, with mild tiredness.",
                            "for review a month into treatment for her chronic hepatitis C, with "
                            "mild tiredness."),
    AReadingTheRecordDenies("PT000936", 2, THE_SUMMARY,
                            "with a positive hepatitis C antibody found at blood donation 3 "
                            "months ago, with mild tiredness.",
                            "for review a month into treatment for her chronic hepatitis C, with "
                            "mild tiredness."),
)

# A donation nobody of that age gives, and the route the corpus finds the same infection by.
A_DONATION_ABOVE_THE_DONOR_AGE: Tuple[AReadingTheRecordDenies, ...] = (
    AReadingTheRecordDenies("PT000936", 1, THE_SUMMARY,
                            "found at blood donation 6 weeks ago",
                            "found at a routine health screening 6 weeks ago"),
)

# A course length the note denies. Each note orders the twelve weeks a pangenotypic regimen runs.
A_COURSE_ITS_NOTE_DENIES: Tuple[AReadingTheRecordDenies, ...] = tuple(
    AReadingTheRecordDenies(mrn, at, THE_SUMMARY,
                            "sofosbuvir/daclatasvir for 24 weeks given cirrhosis",
                            "sofosbuvir/daclatasvir for 12 weeks given cirrhosis")
    for mrn, at in (("PT000298", 9), ("PT000298", 11), ("PT000862", 2), ("PT001108", 1)))

# An examination its own record denies, and the assessment that now argues from what is there.
AN_EXAMINATION_ITS_RECORD_DENIES: Tuple[AReadingTheRecordDenies, ...] = (
    AReadingTheRecordDenies("PT000298", 12, "objective",
                            "No scleral icterus, no stigmata of chronic liver disease. Liver and "
                            "spleen non‑palpable.",
                            "No scleral icterus. Palmar erythema and spider naevi unchanged from "
                            "her admissions, with a firm liver edge and the spleen palpable 2 cm "
                            "below the costal margin."),
    AReadingTheRecordDenies("PT000298", 12, "assessment",
                            "ALT within normal limits. Patient meets WHO criteria for antiviral "
                            "therapy.",
                            "ALT within normal limits. The cirrhosis recorded at her two "
                            "admissions meets the WHO criterion for antiviral therapy whatever "
                            "the ALT."),
    AReadingTheRecordDenies("PT000298", 12, THE_SUMMARY,
                            "No jaundice or stigmata of chronic liver disease, liver and spleen "
                            "not palpable.",
                            "No jaundice; palmar erythema and spider naevi unchanged, firm liver "
                            "edge and spleen palpable."),
    AReadingTheRecordDenies("PT000298", 12, THE_NOTE_HIGHLIGHTS,
                            "No jaundice or stigmata of chronic liver disease, liver and spleen "
                            "not palpable",
                            "No jaundice; palmar erythema and spider naevi unchanged, firm liver "
                            "edge and spleen palpable"),
)

# A reason the note denies. The clause is one template, written into four records.
A_REASON_ITS_NOTE_DENIES: Tuple[AReadingTheRecordDenies, ...] = tuple(
    AReadingTheRecordDenies(mrn, at, THE_SUMMARY,
                            "tenofovir started given elevated ALT and viral load,",
                            "tenofovir started as the WHO criteria are met,")
    for mrn, at in (("PT000043", 8), ("PT000043", 10), ("PT000298", 12), ("PT000480", 2)))

EVERY_READING: Tuple[Tuple[str, Tuple[AReadingTheRecordDenies, ...]], ...] = (
    ("a sign the count beside it refutes", A_SIGN_THE_COUNT_REFUTES),
    ("a discovery narrated at the wrong visit", A_SCENE_AT_THE_WRONG_VISIT),
    ("a donation nobody of that age gives", A_DONATION_ABOVE_THE_DONOR_AGE),
    ("a course length its note denies", A_COURSE_ITS_NOTE_DENIES),
    ("an examination its own record denies", AN_EXAMINATION_ITS_RECORD_DENIES),
    ("a reason its note denies", A_REASON_ITS_NOTE_DENIES),
)


# The signs of chronic liver disease a note records, and the words that deny them. A denial runs
# to the end of its own sentence and carries its commas with it, so "No jaundice, hepatomegaly or
# splenomegaly" denies all three -- which is what cost two of the five candidates this pass first
# found. A contrastive word after the denial hands the sentence back: "no ascites but marked
# palmar erythema" affirms the erythema.
A_SIGN_OF_A_FAILING_LIVER = re.compile(
    r"spider naevi|spider angiomas|palmar erythema|nodular liver|liver edge nodular|"
    r"splenomegaly|spleen palpable", re.I)
A_DENIAL = re.compile(r"\b(?:no|not|without|denies|absent|free of|negative for)\b", re.I)
AS_THE_SENTENCE_TURNS = re.compile(r"\b(?:but|however|though|although|whereas|with)\b", re.I)
A_SENTENCE_ENDS = re.compile(r"[.;:]|\\n")


def the_signs_affirmed_in(said: str) -> List[str]:
    """Which signs of a failing liver a passage records, as opposed to denying.

    Args:
        said: One passage of a note or a planned summary.

    Returns:
        Each sign the passage affirms, in the order it names them.
    """
    affirmed = []
    for sentence in A_SENTENCE_ENDS.split(said):
        for found in A_SIGN_OF_A_FAILING_LIVER.finditer(sentence):
            before = sentence[:found.start()]
            denials = list(A_DENIAL.finditer(before))
            if not denials or AS_THE_SENTENCE_TURNS.search(before[denials[-1].end():]):
                affirmed.append(found.group(0))
    return affirmed


def the_plan_entry_at(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One visit's entry in the planned timeline, which is not stored at its own index."""
    return next((entry for entry in patient.get("expected_event_timeline") or ()
                 if entry.get("event_index") == at), None)


def the_visit_at(encounters: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a record, found by the event index it names itself with."""
    return next((one for one in encounters if one["metadata"]["event_index"] == at), None)


def the_summary_settled(entry: Dict[str, Any], row: AReadingTheRecordDenies) -> Optional[bool]:
    """Settle one planned summary, or report that it already reads that way."""
    said = str(entry.get("encounter_summary") or "")
    if row.was in said:
        entry["encounter_summary"] = said.replace(row.was, row.instead)
        return True
    return None if row.instead in said else False


def the_highlights_settled(entry: Dict[str, Any], row: AReadingTheRecordDenies) -> Optional[bool]:
    """Settle one planned note highlight, or report that it already reads that way."""
    held = (entry.get("key_highlights") or {}).get("note_highlights") or []
    settled = [one.replace(row.was, row.instead) if row.was in str(one) else one for one in held]
    if settled != held:
        entry["key_highlights"]["note_highlights"] = settled
        return True
    return None if any(row.instead in str(one) for one in held) else False


def the_note_settled(visit: Dict[str, Any], row: AReadingTheRecordDenies) -> Optional[bool]:
    """Settle one field of a visit's own note, or report that it already reads that way."""
    written = visit["note"]["note"]
    said = str(written.get(row.where) or "")
    if row.was in said:
        written[row.where] = said.replace(row.was, row.instead)
        return True
    return None if row.instead in said else False


def the_reading_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                        row: AReadingTheRecordDenies) -> Optional[bool]:
    """Settle one reading wherever its record keeps it.

    Args:
        patient: The patient, whose planned timeline is corrected in place.
        encounters: Their visits, corrected in place.
        row: The reading and what it says instead.

    Returns:
        `True` when it was settled, `None` when it already reads that way, `False` when the
        reading is nowhere in the place it was measured in.
    """
    if row.where == THE_SUMMARY:
        entry = the_plan_entry_at(patient, row.at)
        return None if entry is None else the_summary_settled(entry, row)
    if row.where == THE_NOTE_HIGHLIGHTS:
        entry = the_plan_entry_at(patient, row.at)
        return None if entry is None else the_highlights_settled(entry, row)
    visit = the_visit_at(encounters, row.at)
    return None if visit is None else the_note_settled(visit, row)


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's readings, counting them by the fault each belongs to."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    held = {str(patient["mrn_no"]): patient for patient in patients}
    for fault, rows in EVERY_READING:
        for row in rows:
            patient = held.get(row.mrn)
            if patient is None:
                continue
            settled = the_reading_settled(patient, emr.get(row.mrn) or [], row)
            if settled is None:
                continue
            name = fault if settled else f"NOT FOUND: {fault}"
            counted[name] = counted.get(name, 0) + 1
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Settle both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
