"""Let a positive test follow the record that holds the disease, and not stand alone on a visit.

A malaria rapid test is filed positive at a hydrocele review whose note, diagnoses, orders and
plan never say malaria. A stool antigen for Helicobacter pylori is positive at a wasp-sting
anaphylaxis, a GeneXpert is detected at an insomnia visit, an IgM for hepatitis A is positive at
a stress incontinence review. Nobody treats any of them, nobody mentions them, and the visit goes
on as if the test had come back negative -- which is what the record says, by what it does.

The corpus answers each of these screens negative far more often than positive, and the house
answer for a record that goes on to treat its patient as free of the disease is already written.
So the repair is derived, not argued, as `let_the_record_agree_on_the_hiv_result` did for five
HIV screens: a positive result stands on a visit only when the record behind it holds the disease.

A result is kept, and not moved, when any of these is true:

    - the visit itself says the disease, or names a drug that treats it;
    - the patient's problem list names it, for a disease the body keeps -- HIV, hepatitis B and C,
      a treponemal antibody, a filarial antigen, trypanosomiasis -- or another visit of the same
      record names it within the time the test can go on reading positive: two weeks for cholera
      and dengue, a month for malaria, typhoid and leptospirosis, three months for hepatitis A,
      six months for brucellosis and for a H. pylori antigen that outlasts its ulcer, nine for
      a tuberculosis a course of treatment has not yet cleared.

Otherwise the result is the template's and it moves to the answer the corpus gives that test when
it is not positive -- the figure it prints most often as a normal result, counted rather than
chosen. The flag follows the answer. A planned timeline highlight that quoted the old answer
follows it too.

Measured, in both cohorts: 95 positive results in 91 visits sit on a visit that never says the
disease. 27 results in 26 visits move. 68 results in 65 visits stay, because the record holds the
disease -- the patient's own malaria a fortnight before, a tuberculosis course running, an HIV that
the problem list carries -- so the visit is the one the disease turned up at and the result is the
patient's.

Not moved, and not the class: a result the visit does not mention that is nevertheless the
patient's known disease. PT000418's HIV confirmatory panels sit on a malaria review and a minor
injury, and the same record carries advanced HIV disease on antiretrovirals.

Usage:
    python src/sampling/let_a_result_follow_the_disease_its_record_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# How long a test can go on reading positive after the visit that names its disease.
FOR_LIFE = None


class Disease(NamedTuple):
    """One infection a qualitative test looks for.

    Attributes:
        name: What the record calls the disease.
        tested_by: What the panel and the metric are called, matched against both together.
        named_by: How a note, a diagnosis or an order says the disease or its treatment.
        reads_positive_for_days: How long after a visit naming it the test can still be positive,
            or `FOR_LIFE` where the body keeps the marker.
    """

    name: str
    tested_by: re.Pattern
    named_by: re.Pattern
    reads_positive_for_days: Optional[int]


def _diseases() -> Tuple[Disease, ...]:
    """The infections these tests look for, written once."""
    def i(pattern: str) -> re.Pattern:
        return re.compile(pattern, re.I)

    return (
        Disease("malaria", i(r"malaria|plasmodium|falciparum"),
                i(r"malaria|plasmod|falciparum|artem|lumefantrine|artesunate|quinine|"
                  r"antimalarial|\bRDT\b|parasit(?:a)?emia|primaquine"), 30),
        Disease("cholera", i(r"cholera|vibrio"), i(r"cholera|vibrio|rice[- ]water"), 14),
        Disease("tuberculosis", i(r"genexpert|\bMTB\b|mycobacter|\bIGRA\b|interferon gamma"),
                i(r"tubercul|\bTB\b|\bMTB\b|genexpert|pott|isoniazid|rifamp|\bAFB\b|mycobacter"),
                270),
        Disease("hepatitis B", i(r"hepatitis b|\bHBs?Ag\b|\bHBeAg\b|anti[-‑ ]?HBe|anti[-‑ ]?HBc"),
                i(r"hepatitis b|\bHBV\b|\bHBsAg\b|tenofovir|entecavir"), FOR_LIFE),
        Disease("hepatitis A", i(r"hepatitis a|anti[-‑ ]?HAV"),
                i(r"hepatitis a\b|\bHAV\b|acute (?:viral )?hepatitis|jaundice"), 90),
        Disease("hepatitis C", i(r"hepatitis c|anti[-‑ ]?HCV"),
                i(r"hepatitis c|\bHCV\b|sofosbuvir|direct[- ]acting"), FOR_LIFE),
        Disease("hepatitis E", i(r"\bHEV\b|anti[-‑ ]?HEV"),
                i(r"hepatitis e\b|\bHEV\b|acute (?:viral )?hepatitis|jaundice"), 90),
        Disease("H. pylori", i(r"pylori"),
                i(r"pylori|peptic ulcer|gastritis|dyspepsi|clarithromycin|triple therapy|"
                  r"eradication"), 180),
        Disease("HIV", i(r"\bHIV\b"),
                i(r"\bHIV\b|\bAIDS\b|antiretroviral|\bART\b|tenofovir|dolutegravir|efavirenz|"
                  r"lamivudine|PMTCT"), FOR_LIFE),
        Disease("intestinal parasite", i(r"histolytica|giardia|ova and parasites|taenia"),
                i(r"amoeb|ameb|histolytica|giardia|parasit|worm|helminth|taenia|cysticerc|"
                  r"metronidazole|tinidazole|albendazole|praziquantel|mebendazole"), 90),
        Disease("schistosomiasis", i(r"schistosoma"), i(r"schisto|bilharz|praziquantel"), 180),
        Disease("filariasis", i(r"filarial|bancrofti|microfilari"),
                i(r"filaria|lymphoedema|lymphedema|elephantiasis|hydrocele|diethylcarbamazine|"
                  r"microfilari"), FOR_LIFE),
        Disease("brucellosis", i(r"brucella"), i(r"brucell"), 180),
        Disease("chlamydia or gonorrhoea", i(r"chlamydia|gonorrh|trachomatis"),
                i(r"chlamydia|gonorrh|\bSTI\b|\bSTD\b|urethritis|cervicitis|pelvic inflammatory|"
                  r"\bPID\b"), 60),
        Disease("syphilis", i(r"syphilis|treponem"), i(r"syphil|benzathine|\bVDRL\b|\bRPR\b"),
                FOR_LIFE),
        Disease("dengue", i(r"dengue"), i(r"dengue"), 14),
        Disease("leptospirosis", i(r"leptospira"), i(r"leptospir|weil"), 30),
        Disease("trypanosomiasis", i(r"trypanos|\bCATT\b"), i(r"trypanosom|sleeping sickness"),
                FOR_LIFE),
        Disease("chikungunya", i(r"chikungunya"), i(r"chikungunya"), 60),
        Disease("rubella", i(r"rubella"), i(r"rubella|german measles"), 60),
        Disease("Marburg virus disease", i(r"marburg"), i(r"marburg"), 30),
        Disease("herpes simplex", i(r"\bHSV\b"), i(r"herpes|\bHSV\b|encephalitis|aciclovir|acyclovir"),
                30),
        Disease("typhoid", i(r"salmonella|typhi"), i(r"typhoid|enteric|salmonella"), 30),
        Disease("influenza or COVID-19", i(r"influenza|sars"),
                i(r"influenza|\bflu\b|covid|sars|corona"), 14),
        Disease("anthrax", i(r"anthracis"), i(r"anthrax|bacillus"), 30),
        Disease("scabies", i(r"sarcoptes"), i(r"scabies|sarcoptes|permethrin"), 30),
    )


DISEASES = _diseases()
# An immune response is not an infection: a positive surface antibody is the vaccine working.
AN_IMMUNITY = re.compile(r"anti[-‑ ]?HBs\b", re.I)
A_POSITIVE_ANSWER = re.compile(
    r"^\s*(?:positive|reactive|detected|present|seen|isolated|growth)\b", re.I)
# How many times the corpus must give a test one non-positive answer for it to be the house's.
A_HOUSE_ANSWER_NEEDS = 3
# What was measured, so that a test can hold the corpus to it.
RESULTS_ON_A_VISIT_THAT_NEVER_SAYS_THE_DISEASE = 95
RESULTS_MOVED = 27
RESULTS_THE_RECORD_HOLDS = 68


class AsTheResultIsMoved(NamedTuple):
    """One positive result no part of its record holds the disease for."""

    mrn: str
    index: int
    disease: str
    panel: str
    metric: str
    was: str
    now: str


def _a_visit_says(visit: Dict[str, Any], planned: Optional[Dict[str, Any]],
                  named_by: re.Pattern) -> bool:
    """Whether a visit's note, diagnoses, orders or planned entry name a disease."""
    metadata = visit.get("metadata") or {}
    return bool(named_by.search(json.dumps(
        {"note": visit.get("note"), "diagnoses": metadata.get("diagnoses"),
         "linked": metadata.get("linked_condition"), "orders": visit.get("medications"),
         "planned": planned}, ensure_ascii=False)))


def the_days_ago(visit: Dict[str, Any]) -> Optional[float]:
    """How long before today one visit is dated, or `None` where its offset is not one.

    Args:
        visit: The visit.

    Returns:
        The days, or `None`.
    """
    return parse_date_offset_days_ago((visit.get("metadata") or {}).get("date_offset"))


def the_record_holds(patient: Dict[str, Any], visits: List[Dict[str, Any]],
                     visit: Dict[str, Any], disease: Disease) -> bool:
    """Whether a record, and not only this visit, holds the disease a test looks for.

    Args:
        patient: The patient, read for the problem list and the planned timeline.
        visits: Every visit of the record.
        visit: The visit the result sits on.
        disease: The infection.

    Returns:
        `True` where the visit says it, where the problem list says it for a disease the body
        keeps, or where another visit says it within the time the test can still read positive.
    """
    planned_by = {entry.get("event_index"): entry
                  for entry in patient.get("expected_event_timeline") or []}

    def says(other: Dict[str, Any]) -> bool:
        index = (other.get("metadata") or {}).get("event_index")
        return _a_visit_says(other, planned_by.get(index), disease.named_by)

    if says(visit):
        return True
    if disease.reads_positive_for_days is FOR_LIFE:
        listed = " ; ".join(str(one) for one in patient.get("medical_conditions") or [])
        return bool(disease.named_by.search(listed)) or any(says(other) for other in visits)
    here = the_days_ago(visit)
    if here is None:
        return False
    return any(says(other) and the_days_ago(other) is not None
               and abs(the_days_ago(other) - here) <= disease.reads_positive_for_days
               for other in visits if other is not visit)


def the_disease_a_result_looks_for(panel: Dict[str, Any], metric: Dict[str, Any]) -> Optional[Disease]:
    """The infection a positive qualitative result is evidence of, or `None`.

    Args:
        panel: The report holding the result.
        metric: The result.

    Returns:
        The disease, or `None` for a result that is not a positive finding of an infection. An
        answer that names its organism is read as that one, so a stool slide filed under parasites
        that reports Vibrio cholerae is a cholera result.
    """
    if not A_POSITIVE_ANSWER.match(str(metric.get("observed_value") or "")):
        return None
    if AN_IMMUNITY.search(str(metric.get("name") or "")):
        return None
    key = f"{panel.get('panel_name') or ''} {metric.get('name') or ''}"
    named_by_the_answer = next((disease for disease in DISEASES
                                if disease.tested_by.search(str(metric.get("observed_value")))), None)
    return named_by_the_answer or next(
        (disease for disease in DISEASES if disease.tested_by.search(key)), None)


def the_house_answers(charts: Iterator[Dict[str, Any]]) -> Dict[Tuple[str, str], str]:
    """What the corpus answers each test when the answer is not positive, counted.

    Args:
        charts: Each cohort's chart, by record number.

    Returns:
        The commonest non-positive answer per panel and metric name, for every test with enough.
    """
    counted: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for chart in charts:
        for visits in chart.values():
            for visit in visits:
                for panel in visit.get("lab_results") or []:
                    for metric in panel.get("metrics") or []:
                        answer = str(metric.get("observed_value") or "").strip()
                        if answer and not A_POSITIVE_ANSWER.match(answer) \
                                and not metric.get("is_abnormal") and not re.search(r"\d", answer):
                            key = (str(panel.get("panel_name") or ""), str(metric.get("name") or ""))
                            counted[key][answer] += 1
    return {key: answers.most_common(1)[0][0] for key, answers in counted.items()
            if sum(answers.values()) >= A_HOUSE_ANSWER_NEEDS}


def the_negative_answer(panel: Dict[str, Any], metric: Dict[str, Any],
                        answers: Dict[Tuple[str, str], str]) -> Optional[str]:
    """What a test answers when it is not positive: the house answer, or else its own range.

    Args:
        panel: The report holding the result.
        metric: The result.
        answers: The house answer per test.

    Returns:
        The answer, or `None` where the test has neither a house answer nor a range that is a word.
    """
    house = answers.get((str(panel.get("panel_name") or ""), str(metric.get("name") or "")))
    if house is not None:
        return house
    written = str(metric.get("reference_range") or "").strip()
    return written if written and not re.search(r"\d|not applicable|not stated", written, re.I) else None


def the_results_to_move(patient: Dict[str, Any], visits: List[Dict[str, Any]],
                        answers: Dict[Tuple[str, str], str]) -> List[AsTheResultIsMoved]:
    """Every positive result of one record that nothing in the record holds the disease for.

    Args:
        patient: The patient.
        visits: Their chart.
        answers: The house answer per test.

    Returns:
        One row per result.
    """
    rows = []
    for visit in visits:
        for panel in visit.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                disease = the_disease_a_result_looks_for(panel, metric)
                now = the_negative_answer(panel, metric, answers)
                if disease is None or now is None or the_record_holds(patient, visits, visit, disease):
                    continue
                rows.append(AsTheResultIsMoved(
                    patient["mrn_no"], (visit.get("metadata") or {}).get("event_index"),
                    disease.name, str(panel.get("panel_name") or ""), str(metric.get("name") or ""),
                    str(metric.get("observed_value") or ""), now))
    return rows


def the_result_moved(patient: Dict[str, Any], visit: Dict[str, Any], row: AsTheResultIsMoved) -> int:
    """Write the house answer over one positive result, and follow it into the planned entry.

    Args:
        patient: The patient, whose planned timeline quotes the visit's results.
        visit: The visit, whose report is changed in place.
        row: The result and the answer it should read.

    Returns:
        How many places changed: the result, and each highlight that quoted it.
    """
    changed = 0
    for panel in visit.get("lab_results") or []:
        if str(panel.get("panel_name") or "") != row.panel:
            continue
        for metric in panel.get("metrics") or []:
            if metric.get("name") == row.metric and metric.get("observed_value") == row.was:
                metric["observed_value"] = row.now
                metric["is_abnormal"] = False
                changed += 1
    planned = next((entry for entry in patient.get("expected_event_timeline") or []
                    if entry.get("event_index") == row.index), None)
    highlights = ((planned or {}).get("key_highlights") or {}).get("lab_highlights") or []
    for position, text in enumerate(highlights):
        if row.metric in text and text.rstrip().endswith(row.was):
            highlights[position] = text[:len(text.rstrip()) - len(row.was)] + row.now
            changed += 1
    return changed


def _the_record_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]],
                        answers: Dict[Tuple[str, str], str]) -> Counter:
    """Move every result of one record that nothing in it holds the disease for, in place."""
    tally: Counter = Counter()
    by_index = {(visit.get("metadata") or {}).get("event_index"): visit for visit in visits}
    for row in the_results_to_move(patient, visits, answers):
        if the_result_moved(patient, by_index[row.index], row):
            tally[row.disease] += 1
            tally["results moved"] += 1
    return tally


def _cohort(cohort: str, answers: Dict[Tuple[str, str], str], dry_run: bool) -> Counter:
    """Settle one cohort."""
    patients_file, chart_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    charts = read(DATA_DIR / chart_file)
    tally: Counter = Counter()
    for patient in patients:
        tally += _the_record_settled(patient, charts.get(patient["mrn_no"]) or [], answers)
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Let a positive test follow the record that holds the disease."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    answers = the_house_answers(read(DATA_DIR / chart) for _, chart in COHORT_FILES.values())
    report: Dict[str, Any] = {cohort: dict(_cohort(cohort, answers, arguments.dry_run))
                              for cohort in COHORT_FILES}
    report["pilot extract"] = follow_into_the_pilot_extract(
        lambda patient, visits: sum(_the_record_settled(patient, visits, answers).values()),
        arguments.dry_run)
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
