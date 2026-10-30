"""
Makes a therapeutic drug level measure the drug the patient is actually on.

Ninety-one panels in the corpus monitor a named drug in a patient's serum. Eleven of them, across
three records, measure a drug that record never prescribes. All eleven sit on a visit that gives
levetiracetam, and seven measure carbamazepine while four measure phenobarbital. The prose follows
the number where it finds one, sixteen sentences of it: Tapiwa's breakthrough seizure is "likely related to sub-therapeutic
phenobarbital level (8 µg/mL)" on a visit that gives him levetiracetam and has given him nothing
else for eight years, and Akosua's assessment is reassured that "concurrent carbamazepine therapy
is within target range" when there is no carbamazepine therapy to be concurrent with.

Akosua's record carries the invention further than a panel. One of her admissions is coded
"Carbamazepine toxicity in treated epilepsy", and its planned summary and diagnosis highlight say
the same, while the discharge summary beneath them says "Levetiracetam toxicity in treated epilepsy
(severe)" in its admission diagnosis, its discharge diagnosis and its narrative -- "after a recent
increase in levetiracetam dose", "levetiracetam was reduced to 250 mg twice daily". The note is the
authority and the code answers to it, which also moves the code off iminostilbene poisoning and
onto the entry that covers the other antiepileptics.

Each level becomes a levetiracetam level, with levetiracetam's reference range of 12 to 46 and a
value carrying the meaning the prose gave the old one: therapeutic where the assessment called it
therapeutic, and below range at the one visit where a breakthrough seizure was argued from a level
that was low. The panel keeps its own spelling of the unit, which is micrograms per millilitre in
two records and the same quantity written "mcg/mL" in the third.

One more sentence names a drug nobody prescribed: a home medicine list has Beatrice "on
levothyroxine for hypothyroidism, amlodipine for hypertension and phenobarbital for epilepsy", and
her own record treats her epilepsy with carbamazepine and her status epilepticus with phenytoin.

A first census read the drug against the whole record, and that gate was too loose: a record that
prescribed carbamazepine at any visit let a carbamazepine level through at every visit. Read against
the visit itself -- the drugs that visit gives -- three more panels appear, and two are real.
Yemisi's carbamazepine level is drawn three weeks ago, five months after Stevens-Johnson syndrome
took her off it and put her on levetiracetam. Hawa's lithium level and her thyroid test "for lithium
therapy" are drawn thirty-one days ago, twenty-three months after her lithium stopped and nine
visits into quetiapine and lamotrigine; the lithium result comes out of the panel and the thyroid
test is re-indicated to the monitoring that past lithium does earn. The third is Kwame's, and it is
correct: an emergency visit for an ongoing seizure draws a carbamazepine level precisely to "assess
anti-epileptic drug level due to suspected non-adherence", and it comes back at 3.

Two indications name a drug no visit gives at all. One monitors renal function "due to long-term
levetiracetam therapy" in a bipolar record that prescribes levetiracetam nowhere, and one monitors
it "while on carbamazepine" at the visit whose own plan switches the carbamazepine away, "because
carbamazepine lowers the rivaroxaban he is anticoagulated with".

Read and left: six sentences that raise the drug conditionally -- "consider loading phenobarbital
if seizures persist", "have phenobarbital ready if needed", "consider addition of phenobarbitone if
required" -- which are contingencies and not claims that anybody took it. And one home medicine
list naming phenobarbital in a record that holds epilepsy on its problem list and prescribes no
antiseizure drug at either of its two visits, so nothing in it contradicts the drug.

Four more indications are read and left because their own tense acquits them: one is "baseline
haematology prior to methotrexate therapy" at a visit that also starts the folic acid methotrexate
is given with, and three monitor a thyroid "after her years on lithium", which is what past lithium
earns.

Usage:
    python src/sampling/let_a_drug_level_measure_the_drug_prescribed.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import loosely, the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What was measured, as the docstring sets it out. A re-run finds nothing.
PANELS_MONITORING_A_NAMED_DRUG = 91
# One fewer once settled: a lithium result came out of a metabolic panel, so that panel no longer
# monitors a named drug at all.
PANELS_MONITORING_A_NAMED_DRUG_ONCE_SETTLED = 90
PANELS_MEASURING_A_DRUG_NOBODY_PRESCRIBED = 11
RECORDS_THEY_SIT_IN = 3
OF_THOSE_MEASURING_CARBAMAZEPINE = 7
OF_THOSE_MEASURING_PHENOBARBITAL = 4
PASSAGES_ARGUING_FROM_THEM = 16
A_HISTORY_RECITAL_NAMING_IT = 1
A_TOXICITY_CODED_FOR_THE_WRONG_DRUG = 1
BRIEFS_QUOTING_IT = 1
HOME_LISTS_NAMING_A_DRUG_THE_RECORD_REFUSES = 1
# Read and left, with the reasons in the docstring.
PANELS_THE_VISIT_ITSELF_DENIES = 3
OF_THOSE_REAL = 2
# The eleven the record-level gate found, plus the one the visit-level gate added.
PANELS_ON_THE_ROSTER = 12
RECORDS_THE_PASS_TOUCHES = 7
INDICATIONS_NAMING_A_DRUG_NO_VISIT_GIVES = 2
SENTENCES_RAISING_THE_DRUG_CONDITIONALLY = 6
INDICATIONS_THEIR_OWN_TENSE_ACQUITS = 4
AN_ADHERENCE_CHECK_ON_A_HOME_DRUG = 1
HOME_LISTS_NOTHING_CONTRADICTS = 1

# Levetiracetam's own therapeutic range, which is what these panels should have been reading.
A_LEVETIRACETAM_RANGE = "12-46"

A_LEVETIRACETAM_TOXICITY = "Levetiracetam toxicity in treated epilepsy"
POISONING_BY_THE_OTHER_ANTIEPILEPTICS = "T42.6"


class AsThePanelShouldRead(NamedTuple):
    """One serum level, and the drug its own visit prescribes."""

    cohort: str
    mrn: str
    index: int
    was_panel: str
    instead_panel: str
    was_metric: str
    instead_metric: str
    value: str
    unit: str
    low: bool
    indication: str


class AsThePassageShouldRead(NamedTuple):
    """One sentence arguing from a level of a drug nobody prescribed."""

    cohort: str
    mrn: str
    index: int
    field: str
    was: str
    instead: str


AS_THE_PANEL_SHOULD_READ: Tuple[AsThePanelShouldRead, ...] = (
    AsThePanelShouldRead(
        "train", "PT000297", 1, "Carbamazepine Serum Level", "Levetiracetam Serum Level",
        "Carbamazepine", "Levetiracetam", "22", "\u00b5g/mL", False,
        "Therapeutic drug monitoring to assess levetiracetam exposure in the context of epilepsy management."),
    AsThePanelShouldRead(
        "train", "PT000297", 2, "Anti-Seizure Medication Level (Carbamazepine)",
        "Anti-Seizure Medication Level (Levetiracetam)",
        "Carbamazepine", "Levetiracetam", "27", "\u00b5g/mL", False,
        "Therapeutic drug monitoring for anti\u2011seizure medication efficacy and safety"),
    AsThePanelShouldRead(
        "train", "PT000297", 3, "Carbamazepine Level", "Levetiracetam Level",
        "Carbamazepine", "Levetiracetam", "31", "\u00b5g/mL", False,
        "Therapeutic drug monitoring for seizure control"),
    AsThePanelShouldRead(
        "train", "PT000297", 9, "Phenobarbital Serum Level", "Levetiracetam Serum Level",
        "Phenobarbital level", "Levetiracetam level", "28", "\u00b5g/mL", False,
        "Therapeutic drug monitoring for levetiracetam as part of epilepsy management."),
    AsThePanelShouldRead(
        "train", "PT000297", 19, "Phenobarbital Serum Level", "Levetiracetam Serum Level",
        "Phenobarbital", "Levetiracetam", "7", "\u00b5g/mL", True,
        "Therapeutic drug monitoring for seizure control"),
    AsThePanelShouldRead(
        "train", "PT000297", 23, "Carbamazepine Serum Level", "Levetiracetam Serum Level",
        "Carbamazepine", "Levetiracetam", "26", "\u00b5g/mL", False,
        "Therapeutic drug monitoring for antiepileptic medication"),
    AsThePanelShouldRead(
        "train", "PT000297", 24, "Phenobarbital Level", "Levetiracetam Level",
        "Phenobarbital", "Levetiracetam", "31", "\u00b5g/mL", False,
        "monitor antiepileptic drug level due to reported breakthrough seizure"),
    AsThePanelShouldRead(
        "train", "PT000367", 25, "Phenobarbital Level", "Levetiracetam Level",
        "Phenobarbital", "Levetiracetam", "24", "\u00b5g/mL", False,
        "Serum levetiracetam level ordered to evaluate therapeutic status after a breakthrough seizure."),
    AsThePanelShouldRead(
        "train", "PT000367", 28, "Carbamazepine Level", "Levetiracetam Level",
        "Carbamazepine", "Levetiracetam", "29", "\u00b5g/mL", False,
        "Therapeutic drug monitoring of levetiracetam"),
    AsThePanelShouldRead(
        "eval", "EV000118", 1, "Drug Level Monitoring", "Drug Level Monitoring",
        "Carbamazepine level", "Levetiracetam level", "27", "mcg/mL", False,
        "Therapeutic drug monitoring to confirm levetiracetam remains within target range."),
    AsThePanelShouldRead(
        "eval", "EV000118", 2, "Drug Level Monitoring", "Drug Level Monitoring",
        "Carbamazepine level", "Levetiracetam level", "29", "mcg/mL", False,
        "Therapeutic drug monitoring to assess adherence and optimise anti\u2011epileptic regimen."),
    AsThePanelShouldRead(
        "eval", "EV000118", 5, "Drug Level Monitoring", "Drug Level Monitoring",
        "Carbamazepine level", "Levetiracetam level", "32", "mcg/mL", False,
        "Therapeutic drug monitoring to confirm the levetiracetam level is within target range."),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "train", "PT000297", 1, "assessment",
        "The most recent levetiracetam level, although not directly measured, is inferred to be "
        "low\u2011normal based on the carbamazepine level and the recent missed dose, making",
        "The levetiracetam level measured today is low\u2011normal, which with the recent missed "
        "dose makes"),
    AsThePassageShouldRead(
        "train", "PT000297", 2, "objective",
        "anti\u2011seizure medication level (carbamazepine) 6.5 \u00b5g/mL (therapeutic)",
        "anti\u2011seizure medication level (levetiracetam) 27 \u00b5g/mL (therapeutic)"),
    AsThePassageShouldRead(
        "train", "PT000297", 3, "objective",
        "A carbamazepine level drawn previously returned 8 \u00b5g/mL",
        "A levetiracetam level drawn previously returned 31 \u00b5g/mL"),
    AsThePassageShouldRead(
        "train", "PT000297", 9, "objective",
        "Phenobarbital serum level previously recorded within therapeutic range.",
        "Levetiracetam serum level previously recorded within therapeutic range."),
    AsThePassageShouldRead(
        "train", "PT000297", 9, "assessment",
        "Serum phenobarbital level therapeutic (20 \u00b5g/mL, reference 15\u201130 \u00b5g/mL).",
        "Serum levetiracetam level therapeutic (28 \u00b5g/mL, reference 12\u201146 \u00b5g/mL)."),
    AsThePassageShouldRead(
        "train", "PT000297", 9, "plan",
        "Repeat phenobarbital level in 6 months",
        "Repeat levetiracetam level in 6 months"),
    AsThePassageShouldRead(
        "train", "PT000297", 19, "objective",
        "Phenobarbital serum level 8 \u00b5g/mL (reference 10\u201120 \u00b5g/mL) \u2013 low.",
        "Levetiracetam serum level 7 \u00b5g/mL (reference 12\u201146 \u00b5g/mL) \u2013 low."),
    AsThePassageShouldRead(
        "train", "PT000297", 19, "assessment",
        "sub\u2011therapeutic phenobarbital level (8 \u00b5g/mL)",
        "sub\u2011therapeutic levetiracetam level (7 \u00b5g/mL)"),
    AsThePassageShouldRead(
        "train", "PT000297", 19, "plan",
        "Repeat phenobarbital serum level in 2 weeks",
        "Repeat levetiracetam serum level in 2 weeks"),
    AsThePassageShouldRead(
        "train", "PT000297", 24, "objective",
        "Phenobarbital level 15 \u00b5g/mL (therapeutic range 10\u201120 \u00b5g/mL).",
        "Levetiracetam level 31 \u00b5g/mL (therapeutic range 12\u201146 \u00b5g/mL)."),
    AsThePassageShouldRead(
        "train", "PT000297", 24, "assessment",
        "given therapeutic phenobarbital level",
        "given a therapeutic levetiracetam level"),
    AsThePassageShouldRead(
        "train", "PT000297", 24, "plan",
        "repeat phenobarbital level",
        "repeat levetiracetam level"),
    AsThePassageShouldRead(
        "eval", "EV000118", 1, "assessment",
        "The therapeutic carbamazepine level (8.1 mcg/mL) reassures that concurrent carbamazepine "
        "therapy is within target range, reducing the likelihood of drug\u2011interaction\u2011mediated "
        "breakthrough seizures.",
        "The therapeutic levetiracetam level (27 mcg/mL) reassures that her exposure is within "
        "target range, reducing the likelihood of a sub\u2011therapeutic level behind breakthrough "
        "seizures."),
    AsThePassageShouldRead(
        "eval", "EV000118", 2, "assessment",
        "Therapeutic carbamazepine level (7.7 mcg/mL) confirms adherence.",
        "Therapeutic levetiracetam level (29 mcg/mL) confirms adherence."),
    AsThePassageShouldRead(
        "eval", "EV000118", 5, "assessment",
        "Therapeutic carbamazepine level (8.0 mcg/mL) and appropriate levetiracetam dose.",
        "Therapeutic levetiracetam level (32 mcg/mL) at an appropriate dose."),
    AsThePassageShouldRead(
        "eval", "EV000118", 5, "plan",
        "No change to carbamazepine regimen",
        "No change to the levetiracetam regimen"),
    AsThePassageShouldRead(
        "eval", "EV000118", 12, "subjective",
        "carbamazepine toxicity (\u221215 months)",
        "levetiracetam toxicity (\u221215 months)"),
    AsThePassageShouldRead(
        "train", "PT000088", 7, "subjective",
        "amlodipine for hypertension and phenobarbital for epilepsy",
        "amlodipine for hypertension and carbamazepine for epilepsy"),
)


class AsTheToxicityShouldRead(NamedTuple):
    """One coded toxicity, the summary and highlight reciting it, against the note beneath them."""

    cohort: str
    mrn: str
    index: int
    was_name: str
    was_code: str
    was_summary: str
    instead_summary: str


AS_THE_TOXICITY_SHOULD_READ: Tuple[AsTheToxicityShouldRead, ...] = (
    AsTheToxicityShouldRead(
        "eval", "EV000118", 8,
        "Carbamazepine toxicity in treated epilepsy", "T42.1",
        "Diagnosed with Carbamazepine toxicity in treated epilepsy; carbamazepine dose reduced for "
        "toxicity, sodium and full blood count checked, cautious retitration.",
        "Diagnosed with Levetiracetam toxicity in treated epilepsy; levetiracetam dose reduced for "
        "toxicity, sodium and full blood count checked, cautious retitration."),
)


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


def the_panel_settled(events: Any, row: AsThePanelShouldRead) -> bool:
    """Put one serum level onto the drug its visit prescribes, in place.

    Args:
        events: The patient's visits.
        row: The panel, and the drug and value it should carry.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If the visit does not hold that panel measuring that drug exactly once.
    """
    held = [panel for panel in the_visit_of(events, row.mrn, row.index).get("lab_results") or []
            if any(str(metric.get("name")) in (row.was_metric, row.instead_metric)
                   for metric in panel.get("metrics") or [])]
    if len(held) != 1:
        msg = f"{row.mrn} visit {row.index} holds {len(held)} panels measuring {row.was_metric!r}"
        raise ValueError(msg)
    panel = held[0]
    if all(str(metric.get("name")) == row.instead_metric for metric in panel["metrics"]):
        return False
    panel["panel_name"] = row.instead_panel
    panel["indication"] = row.indication
    panel["metrics"] = [{"name": row.instead_metric,
                         "observed_value": f"{row.value} {row.unit}",
                         "reference_range": f"{A_LEVETIRACETAM_RANGE} {row.unit}",
                         "is_abnormal": row.low}]
    return True


def the_passage_settled(events: Any, row: AsThePassageShouldRead) -> bool:
    """Put one sentence onto the drug its visit prescribes, in place.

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
    opens, closes = the_one_span(written, row.was, f"{row.mrn} visit {row.index} {row.field}")
    note[row.field] = written[:opens] + row.instead + written[closes:]
    return True


def the_toxicity_settled(patient: Dict[str, Any], events: Any, seeds: Dict[str, Any],
                         row: AsTheToxicityShouldRead) -> Dict[str, int]:
    """Put one coded toxicity, its summary and its highlight onto the note's own drug, in place.

    Args:
        patient: The patient, read for the planned timeline.
        events: Their visits.
        seeds: Their conversations.
        row: The toxicity, and how its summary should read.

    Returns:
        How many codes, summaries, highlights and briefs changed.
    """
    counted = {"codes": 0, "summaries": 0, "highlights": 0, "briefs": 0}
    metadata = the_visit_of(events, row.mrn, row.index).get("metadata") or {}
    for diagnosis in metadata.get("diagnoses") or []:
        if str(diagnosis.get("name")) != row.was_name:
            continue
        diagnosis["name"] = A_LEVETIRACETAM_TOXICITY
        diagnosis["icd10_code"] = POISONING_BY_THE_OTHER_ANTIEPILEPTICS
        counted["codes"] += 1
    entry = the_summary_of(patient, row.index)
    written = str(entry.get("encounter_summary") or "")
    if row.was_summary in written:
        entry["encounter_summary"] = written.replace(row.was_summary, row.instead_summary)
        counted["summaries"] += 1
        for session in seeds.get("sessions") or []:
            for segment in session.get("segments") or []:
                details = str(segment.get("details") or "")
                if written in details:
                    segment["details"] = details.replace(written, entry["encounter_summary"])
                    counted["briefs"] += 1
    highlights = (entry.get("key_highlights") or {}).get("diagnosis_highlights") or []
    for where, highlight in enumerate(highlights):
        if str(highlight) == row.was_name:
            highlights[where] = A_LEVETIRACETAM_TOXICITY
            counted["highlights"] += 1
    return counted


class AsTheIndicationShouldRead(NamedTuple):
    """One panel indication naming a drug its own visit does not give."""

    cohort: str
    mrn: str
    index: int
    panel: str
    was: str
    instead: str


class AsTheMetricShouldGo(NamedTuple):
    """One result inside a panel, measuring a drug stopped long before the visit."""

    cohort: str
    mrn: str
    index: int
    panel: str
    metric: str


AS_THE_INDICATION_SHOULD_READ: Tuple[AsTheIndicationShouldRead, ...] = (
    AsTheIndicationShouldRead(
        "train", "PT000248", 15, "Comprehensive Metabolic Panel",
        "monitor lithium therapy and organ function",
        "monitor organ function on quetiapine and lamotrigine"),
    AsTheIndicationShouldRead(
        "train", "PT000248", 15, "Thyroid Function Test",
        "baseline thyroid monitoring for lithium therapy",
        "thyroid monitoring after her years on lithium"),
    AsTheIndicationShouldRead(
        "train", "PT000463", 12, "Electrolytes and Renal Function",
        "due to long\u2011term levetiracetam therapy and mood stabiliser use",
        "due to long\u2011term mood stabiliser use"),
    AsTheIndicationShouldRead(
        "train", "PT000274", 3, "Electrolytes and Renal Function",
        "monitor renal function while on carbamazepine",
        "monitor renal function as the carbamazepine is switched away"),
)

AS_THE_METRIC_SHOULD_GO: Tuple[AsTheMetricShouldGo, ...] = (
    AsTheMetricShouldGo("train", "PT000248", 15, "Comprehensive Metabolic Panel",
                        "Lithium level (serum)"),
)


def the_panel_named(events: Any, mrn: str, index: int, panel: str) -> Dict[str, Any]:
    """The one panel of a visit with a given name.

    Args:
        events: The patient's visits.
        mrn: Their record number.
        index: The event number.
        panel: The panel's name.

    Returns:
        The panel.

    Raises:
        ValueError: If the visit does not hold exactly one panel of that name.
    """
    held = [found for found in the_visit_of(events, mrn, index).get("lab_results") or []
            if str(found.get("panel_name")) == panel]
    if len(held) != 1:
        msg = f"{mrn} visit {index} holds {len(held)} panels named {panel!r}"
        raise ValueError(msg)
    return held[0]


def the_indication_settled(events: Any, row: AsTheIndicationShouldRead) -> bool:
    """Put one panel's indication onto a drug the visit gives, in place.

    Args:
        events: The patient's visits.
        row: The indication, and how it should read.

    Returns:
        Whether anything changed.
    """
    panel = the_panel_named(events, row.mrn, row.index, row.panel)
    written = str(panel.get("indication") or "")
    if row.instead in written and not loosely(row.was).search(written):
        return False
    opens, closes = the_one_span(written, row.was, f"{row.mrn} visit {row.index} {row.panel}")
    panel["indication"] = written[:opens] + row.instead + written[closes:]
    return True


def the_metric_removed(events: Any, row: AsTheMetricShouldGo) -> bool:
    """Take one result out of a panel, in place.

    Args:
        events: The patient's visits.
        row: The panel and the result.

    Returns:
        Whether anything changed.

    Raises:
        ValueError: If removing it would leave the panel with no results.
    """
    panel = the_panel_named(events, row.mrn, row.index, row.panel)
    kept = [metric for metric in panel.get("metrics") or []
            if str(metric.get("name")) != row.metric]
    if len(kept) == len(panel.get("metrics") or []):
        return False
    if not kept:
        msg = f"{row.mrn} visit {row.index} {row.panel} would be left with no results"
        raise ValueError(msg)
    panel["metrics"] = kept
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's drug levels measure the drugs prescribed."""
    patient_file, chart_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"levels measuring a drug nobody prescribed": 0,
               "passages arguing from them": 0,
               "indications naming a drug no visit gives": 0,
               "results measuring a drug stopped long before": 0,
               "toxicities coded for the wrong drug": 0,
               "summaries and highlights reciting one": 0,
               "briefs quoting them": 0}
    for panel in AS_THE_PANEL_SHOULD_READ:
        if panel.cohort == cohort:
            counted["levels measuring a drug nobody prescribed"] += the_panel_settled(
                charts[panel.mrn], panel)
    for passage in AS_THE_PASSAGE_SHOULD_READ:
        if passage.cohort == cohort:
            counted["passages arguing from them"] += the_passage_settled(
                charts[passage.mrn], passage)
    for indication in AS_THE_INDICATION_SHOULD_READ:
        if indication.cohort == cohort:
            counted["indications naming a drug no visit gives"] += the_indication_settled(
                charts[indication.mrn], indication)
    for metric in AS_THE_METRIC_SHOULD_GO:
        if metric.cohort == cohort:
            counted["results measuring a drug stopped long before"] += the_metric_removed(
                charts[metric.mrn], metric)
    for toxicity in AS_THE_TOXICITY_SHOULD_READ:
        if toxicity.cohort != cohort:
            continue
        settled = the_toxicity_settled(by_mrn[toxicity.mrn], charts[toxicity.mrn],
                                       seeds[toxicity.mrn], toxicity)
        counted["toxicities coded for the wrong drug"] += settled["codes"]
        counted["summaries and highlights reciting one"] += settled["summaries"] + settled["highlights"]
        counted["briefs quoting them"] += settled["briefs"]
    if not dry_run and any(counted.values()):
        write(DATA_DIR / patient_file, patients)
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let a drug level measure the drug prescribed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
