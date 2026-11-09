"""Let a dose answer the milligrams-per-kilogram its own note quotes.

A note that writes its own rule beside its own order is a closed system, and thirteen of them
disagree with themselves. The clearest is a two-year-old at sixteen kilograms admitted twice with
bacterial meningitis: "ceftriaxone 2 g IV once daily (~100 mg/kg/day)" is 124 mg/kg, and
"diazepam 10 mg IV for seizures lasting >5 min" is 0.62 mg/kg against a paediatric 0.2-0.3. One
order contradicts the arithmetic the sentence holding it states; the other is an adult's ampoule.

The rest split three ways.

Two write the figure and the unit the wrong way round. An artesunate reads "226.8 mg/kg (~226 mg)"
for a man of ninety-four kilograms, which is the right dose and the wrong unit, and a morphine for
a two-year-old reads "0.1 mg/kg intravenously" in the plan beside a five-milligram order, four
times what the plan asked for.

Three quote a rule their own arithmetic does not reach: 120 mg of amoxicillin twice daily at 4.7 kg
is 51 mg/kg/day and not the 80 the plan claims; 360 mg twice daily at 14.2 kg is 51 and not 30; 2 g
of ceftriaxone at 36 kg is 56 and not 80. In each the order is a dose the drug is dispensed in and
sits inside its own paediatric band, so the parenthetical is what moves.

Two carry a paediatric rule into an adult's record. Both notes for sporadic meningococcal
meningitis quote "ceftriaxone 100 mg/kg IM or IV for 5 days" -- nine grams for one of them -- beside
the two grams an adult is actually given. The rule takes the adult figure.

Two gentamicins are a template's figure rather than the body's. Three notes order "gentamicin
320 mg once daily" at a rule each of them states as five milligrams per kilogram, which is the dose
of a body of sixty-four kilograms. PT001247 weighs 63.3 and keeps it; PT001057 and PT001068 weigh
53.2 and 55.9, where the rule gives 266 and 280, and their own orders already hold 260 and 280. So
the order is the record and the figure the sentence states is what moves -- the other way round
from the rows above, where the parenthetical was the stale side.

Four give an adult a praziquantel the note itself calls forty milligrams per kilogram and the scale
does not support: 2400 mg is the corpus's own adult dose and right for the fifty-five to seventy
kilograms most of these patients weigh, but these four weigh seventy-eight to ninety-two. The
corpus already writes 3000 mg for a patient of seventy-eight and seventy-nine, so the heavier two
take the next whole tablet above it.

A figure has three homes -- the order, the sentence that states it, and the timeline's medication
highlight -- and a dose changed in one of them is a dose the record states two ways, so each row
carries all three.

Measured and left alone:

* **Twelve adults prescribed a single 600 mg praziquantel tablet**, which is eight to ten
  milligrams per kilogram against a guideline of forty. None of their notes quotes a rule, so the
  figure is not decidable from inside the record the way these thirteen are; it is a dose class of
  its own and wants its own census.
* **Fourteen azithromycins at twenty milligrams per kilogram.** That is the trachoma regimen, not
  an overdose, and the corpus writes it consistently in nine records.
* **A cloxacillin at fifty milligrams per kilogram** for a neonate in early sepsis, which is the
  top of the 25-50 band and what its own note orders.
* **An aciclovir at 6.5 mg/kg** for a man of 107 kg whose note quotes ten: an intravenous aciclovir
  is dosed on ideal body weight, so the quoted rule and the order are both right.

Usage:
    python src/sampling/let_a_dose_answer_the_rule_its_own_note_quotes.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_highlight_name_the_drug_the_visit_ordered import the_order_as_a_highlight

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
WHERE_THE_PLAN_SUMS_IT_UP = "encounter_summary"
WHERE_THE_DRUGS_ARE_LISTED = "medication_highlights"


class ADoseRewritten(NamedTuple):
    """One order whose figure the note's own rule contradicts."""

    mrn: str
    at: int
    drug: str
    dosage: Optional[float]
    unit: Optional[str]


class APassageRewritten(NamedTuple):
    """One sentence, timeline summary or highlight stating a figure that moved."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# The orders. A row with no dosage leaves the order alone and moves only the prose.
A_DOSE_REWRITTEN: Tuple[ADoseRewritten, ...] = (
    # 100 mg/kg/day, which the plan's own parenthetical asks for: 16.1 kg at the first admission
    # and the 18.0 a year of growth gives her at the second, which
    # let_a_summary_restate_the_visit_it_sums_up puts in her chart.
    ADoseRewritten("PT001141", 1, "ceftriaxone", 1.6, "g"),
    ADoseRewritten("PT001141", 2, "ceftriaxone", 1.8, "g"),
    # 0.3 mg/kg is the top of the paediatric intravenous band: 4.8 mg at 16.1 kg.
    ADoseRewritten("PT001141", 1, "diazepam", 5.0, "mg"),
    ADoseRewritten("PT001141", 2, "diazepam", 5.0, "mg"),
    # The plan asks for 0.1 mg/kg and the child weighs twelve kilograms.
    ADoseRewritten("PT000744", 1, "morphine", 1.2, "mg"),
    # Forty milligrams per kilogram, in whole 600 mg tablets, for the four heaviest.
    ADoseRewritten("PT000049", 17, "praziquantel", 3600.0, "mg"),
    ADoseRewritten("PT000052", 15, "praziquantel", 3000.0, "mg"),
    ADoseRewritten("PT000373", 10, "praziquantel", 3000.0, "mg"),
    ADoseRewritten("EV000072", 9, "praziquantel", 3600.0, "mg"),
)

# The sentences, summaries and highlights. Highlights that name a drug and a dose are rebuilt from
# the order instead, so only prose and a summary appear here.
A_PASSAGE_REWRITTEN: Tuple[APassageRewritten, ...] = (
    APassageRewritten("PT001141", 1, "plan",
                      "ceftriaxone 2 g IV once daily (≈100 mg/kg/day)",
                      "ceftriaxone 1.6 g IV once daily (≈100 mg/kg/day)"),
    APassageRewritten("PT001141", 1, "plan",
                      "diazepam 10 mg IV for seizures", "diazepam 5 mg IV for seizures"),
    APassageRewritten("PT001141", 2, "plan",
                      "ceftriaxone 2 g once daily", "ceftriaxone 1.8 g once daily"),
    APassageRewritten("PT001141", 2, "plan",
                      "intravenous diazepam 10 mg as needed",
                      "intravenous diazepam 5 mg as needed"),
    APassageRewritten("PT001141", 1, WHERE_THE_PLAN_SUMS_IT_UP,
                      "IV ceftriaxone 100 mg/kg/day for 10 days",
                      "IV ceftriaxone 1.6 g once daily for 10 days"),
    # Her second admission's summary is not restated here: it was the first admission's word for
    # word, and let_a_summary_restate_the_visit_it_sums_up writes it from her second note.
    APassageRewritten("PT000744", 1, "plan",
                      "morphine 0.1 mg/kg intravenously",
                      "morphine 1.2 mg intravenously (0.1 mg/kg)"),
    # The unit and the figure the wrong way round, in the one place that states them.
    # The parenthetical goes rather than being corrected: a dose per kilogram is how a child is
    # prescribed for, and `let_the_care_suit_the_patients_years` takes one off an adult's order.
    # He is seventy-seven, and 226.8 mg is the whole of what he is given.
    APassageRewritten("PT000441", 23, "plan",
                      "artesunate 226.8 mg/kg (≈226 mg) loading dose",
                      "artesunate 226.8 mg loading dose"),
    # A quoted rule the order's own arithmetic does not reach.
    APassageRewritten("PT000019", 3, "plan",
                      "Amoxicillin 120 mg orally twice daily for 5 days "
                      "(≈80 mg/kg/day)",
                      "Amoxicillin 120 mg orally twice daily for 5 days "
                      "(≈50 mg/kg/day)"),
    APassageRewritten("PT000196", 16, "plan",
                      "Amoxicillin 360 mg orally twice daily for 10 days "
                      "(≈30 mg/kg/day divided BID)",
                      "Amoxicillin 360 mg orally twice daily for 10 days "
                      "(≈50 mg/kg/day divided BID)"),
    APassageRewritten("PT000929", 1, "plan",
                      "ceftriaxone 2 g IV once daily (≈80 mg/kg)",
                      "ceftriaxone 2 g IV once daily (≈55 mg/kg)"),
    # A paediatric rule in an adult's record, beside the two grams the adult is given.
    APassageRewritten("PT000005", 23, "reason",
                      "ceftriaxone 100 mg/kg IM/IV for 5 days",
                      "ceftriaxone 2 g IM/IV once daily for 5 days"),
    APassageRewritten("EV000137", 5, "reason",
                      "ceftriaxone 100 mg/kg IM or IV for 5 days",
                      "ceftriaxone 2 g IM or IV once daily for 5 days"),
    # The praziquantel prose, one sentence each.
    APassageRewritten("PT000049", 17, "hospital_course_narrative",
                      "Praziquantel 2400 mg was given", "Praziquantel 3600 mg was given"),
    APassageRewritten("PT000052", 15, "hospital_course_narrative",
                      "praziquantel 2400 mg was administered",
                      "praziquantel 3000 mg was administered"),
    APassageRewritten("PT000373", 10, "hospital_course_narrative",
                      "praziquantel 2400 mg orally", "praziquantel 3000 mg orally"),
    APassageRewritten("EV000072", 9, "plan",
                      "praziquantel 2400 mg (approximately 40 mg/kg)",
                      "praziquantel 3600 mg (approximately 40 mg/kg)"),
    # Three notes order "gentamicin 320 mg once daily" at five milligrams per kilogram, which is
    # the dose of a body of sixty-four kilograms. One patient weighs that and keeps it; the other
    # two weigh 53.2 and 55.9 kg, where the rule gives 266 and 280, and their orders already hold
    # 260 and 280. The figure the sentence states is the one that moves.
    APassageRewritten("PT001057", 1, "plan",
                      "Gentamicin 320 mg IV once daily",
                      "Gentamicin 260 mg IV once daily"),
    APassageRewritten("PT001068", 1, "plan",
                      "gentamicin 320 mg once daily",
                      "gentamicin 280 mg once daily"),
)


def the_order_at(visit: Dict, drug: str) -> Optional[Dict]:
    """One visit's order for a drug.

    Args:
        visit: The encounter.
        drug: The drug name, as the order spells it.

    Returns:
        The order, or `None` where the visit has none for that drug.
    """
    for order in visit.get("medications") or []:
        if drug in str(order.get("drug_name") or "").lower():
            return order
    return None


def the_dose_rewritten(visit: Dict, row: ADoseRewritten) -> bool:
    """Write one order at the dose its own note's rule gives.

    Args:
        visit: The encounter holding the order.
        row: The order and its new figure.

    Returns:
        `True` where the order moved.
    """
    order = the_order_at(visit, row.drug)
    if order is None or row.dosage is None:
        return False
    if order.get("dosage") == row.dosage and order.get("dosage_unit") == row.unit:
        return False
    order["dosage"] = row.dosage
    order["dosage_unit"] = row.unit
    return True


# The corpus writes a narrow no-break space between a figure and its unit and an ordinary space
# elsewhere in the same sentence, so an anchor typed with the wrong one matches nothing. Every
# roster string is written with plain spaces and read against a passage flattened the same way.
# Each of these is a single character, so a position found in the flattened text is the position
# in the real one.
A_SPACE_BY_ANOTHER_NAME = str.maketrans(dict.fromkeys("    ⁠", " "))


def where_the_reading_sits(passage: str, reading: str) -> int:
    """Where a reading starts in a passage, whatever spaces either of them uses.

    Args:
        passage: The note's text.
        reading: The reading to look for, written with plain spaces.

    Returns:
        The index it starts at, or -1 where the passage does not hold it.
    """
    return passage.translate(A_SPACE_BY_ANOTHER_NAME).find(reading)


def the_passage_rewritten(visit: Dict, row: APassageRewritten) -> bool:
    """Write one sentence the way the corrected order has it.

    Args:
        visit: The encounter holding the sentence.
        row: The passage and the two readings of it.

    Returns:
        `True` where the passage moved.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict) or row.field not in note:
        return False
    passage = note[row.field]
    if where_the_reading_sits(passage, row.instead) >= 0:
        return False
    at = where_the_reading_sits(passage, row.was)
    if at < 0:
        msg = f"{row.mrn} E{row.at} [{row.field}] does not read {row.was!r}"
        raise ValueError(msg)
    note[row.field] = passage[:at] + row.instead + passage[at + len(row.was):]
    return True


def the_summary_rewritten(entry: Dict, row: APassageRewritten) -> bool:
    """Write one planned summary the way the corrected order has it.

    Args:
        entry: The timeline entry for that visit.
        row: The passage and the two readings of it.

    Returns:
        `True` where the summary moved.
    """
    summary = entry.get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
    at = where_the_reading_sits(summary, row.was)
    if where_the_reading_sits(summary, row.instead) >= 0 or at < 0:
        return False
    entry[WHERE_THE_PLAN_SUMS_IT_UP] = summary[:at] + row.instead + summary[at + len(row.was):]
    return True


def the_highlight_rewritten(entry: Dict, orders: List[Dict], drug: str) -> bool:
    """Name one drug in a timeline's medication highlights at the dose the order now holds.

    Args:
        entry: The timeline entry for that visit.
        orders: The visit's prescriptions.
        drug: The drug whose highlight is restated.

    Returns:
        `True` where the highlight moved.
    """
    highlights = (entry.get("key_highlights") or {}).get(WHERE_THE_DRUGS_ARE_LISTED)
    order = next((one for one in orders if drug in str(one.get("drug_name") or "").lower()), None)
    if not isinstance(highlights, list) or order is None:
        return False
    wanted = the_order_as_a_highlight(order)
    for place, line in enumerate(highlights):
        if drug in str(line).lower() and line != wanted:
            highlights[place] = wanted
            return True
    return False


def the_visit_at(chart: List[Dict], index: int) -> Optional[Dict]:
    """The encounter carrying one event index."""
    for visit in chart:
        if (visit.get("metadata") or {}).get("event_index") == index:
            return visit
    return None


def the_entry_at(record: Dict, index: int) -> Optional[Dict]:
    """The timeline entry carrying one event index."""
    for entry in record.get("expected_event_timeline") or []:
        if entry.get("event_index") == index:
            return entry
    return None


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Bring every disagreeing dose and its copies into line in one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Where true, nothing is written.

    Returns:
        How many orders, passages and highlights moved.
    """
    chart_file, record_file = COHORT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text())
    records = {one["mrn_no"]: one for one in json.loads((DATA_DIR / record_file).read_text())}
    orders_moved, passages_moved, highlights_moved = 0, 0, 0
    for row in A_DOSE_REWRITTEN:
        chart = charts.get(row.mrn)
        visit = the_visit_at(chart, row.at) if chart else None
        if visit is None:
            continue
        if the_dose_rewritten(visit, row):
            orders_moved += 1
        entry = the_entry_at(records.get(row.mrn, {}), row.at)
        if entry and the_highlight_rewritten(entry, visit.get("medications") or [], row.drug):
            highlights_moved += 1
    for row in A_PASSAGE_REWRITTEN:
        chart = charts.get(row.mrn)
        visit = the_visit_at(chart, row.at) if chart else None
        if visit is None:
            continue
        if row.field == WHERE_THE_PLAN_SUMS_IT_UP:
            entry = the_entry_at(records.get(row.mrn, {}), row.at)
            if entry and the_summary_rewritten(entry, row):
                passages_moved += 1
        elif the_passage_rewritten(visit, row):
            passages_moved += 1
    if not dry_run and (orders_moved or passages_moved or highlights_moved):
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / record_file, list(records.values()))
    counted = {"an order written at the rule its note quotes": orders_moved,
               "a passage stating the figure": passages_moved,
               "a highlight naming the drug": highlights_moved}
    return {name: count for name, count in counted.items() if count}


def main() -> None:
    """Bring the disagreeing doses into line in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
