"""Let a chronic dose hold between visits unless a visit says it changed.

A long-term drug is the same prescription at the next review until a clinician changes it, and a change
is written down: "increase lisinopril to 20 mg", "reduce furosemide", "from 80 mg to 40 mg". The chronic
visits of this corpus are built one at a time, each drawing its dose from the drug's pool, so a patient's
chart drifts with nothing said. PT000369's twentieth visit increases lisinopril to 20 mg and its
twenty-second, thirty-one days later, continues 10 mg; PT000296 reads 20 mg and, nine days later, 10;
PT000182's twenty-seventh visit starts atorvastatin 80 mg and its twenty-eighth continues "20 mg daily as
previously prescribed"; PT000156's amlodipine goes 10 to 5 mg and EV000237's from 10 to 5 in a day.
A review of the corpus flagged 50 visits, about eight in ten of them real.

Re-measured: 190 pairs of visits within sixty days order the same long-term drug at two doses. A silent
rise is how the corpus writes a titration (insulin glargine climbs by two at each visit of a dozen
patients) and is left. A silent fall is not: sixty-five pairs fall with no sentence of the later visit's
note, in any field, naming a change of the drug, and each of them is a later visit that continues a dose the
earlier visit had not ordered. The earlier dose is the one that carries on. The later order takes it, and
so does every sentence of the later note, and every planned-timeline line, that quotes the old figure
beside the drug's name.

Visits are read oldest to newest, so a dose that has carried on is the dose the visit after it is compared
with, and a chart that fell in three steps comes back in one. Left alone: the drugs whose dose moves for
reasons the chart does not state in a drug's own sentence (insulin, an eye drop that is a percentage in a
millilitre, epoetin, calcium, the renally dosed antiretrovirals, an inhaler, quetiapine, whose dose is 50 mg for sleep and
300 for a psychosis, aspirin, whose 300 mg is a loading dose beside a daily 75 or 81, folic acid, whose 5 mg and 1 mg
are two indications, a drug whose route or frequency changed between the two visits, and the six visits (PT000034's 17 and 18,
PT000475's 26, 32 and 34, PT000495's 26) whose plan `let_an_aldosterone_antagonist_answer_to_the_kidney` wrote
sentence by sentence at the dose its order held), and any pair where either visit calls the change itself.

Usage:
    python src/sampling/let_a_chronic_dose_hold_between_visits.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.correct_each_record import correct_each_record, rewritten_in_the_visit_and_its_plan, tallied

THE_LONGEST_GAP_A_DOSE_HOLDS_FOR_DAYS = 60.0
A_LONG_TERM_COURSE = re.compile(r"indefinite|long|ongoing|lifelong|continu", re.I)
A_CHANGE_OF_DOSE = re.compile(
    r"increas|decreas|reduc|titrat|adjust|switch|chang|start|initiat|commenc|escalat|up-?titrat|halv|doubl|"
    r"from \d|lower|taper|intensif|resum|restart|new dose|dose (?:was|has been|will be)", re.I)
A_DRUG_WHOSE_DOSE_MOVES_FOR_OTHER_REASONS = re.compile(
    r"insulin|latanoprost|timolol|eye|ophthalm|epoetin|calcium|lamivudine|inhaler|albuterol|salbutamol|quetiapine|"
    r"aspirin|folic", re.I)
# Visits whose plan another pass wrote, sentence for sentence, at the dose its order held then.
THE_VISITS_ANOTHER_PASS_SETTLED = frozenset({("PT000495", 26), ("PT000034", 17), ("PT000034", 18), ("PT000475", 26),
                                             ("PT000475", 32), ("PT000475", 34)})
THE_FIELDS_A_CHANGE_IS_SAID_IN = ("subjective", "objective", "assessment", "plan")
A_SENTENCE_BREAK = re.compile(r"(?<=[a-z\)0-9])\.\s+|\n")


def _name_of(order: Dict[str, Any]) -> Optional[str]:
    """The first word of a drug's name, in lower case, or `None` where it is too short to find in prose."""
    word = re.split(r"[^a-z]", str(order.get("drug_name")).lower())[0]
    return word if len(word) >= 4 else None


def _it_is_the_same_prescription(earlier: Dict[str, Any], later: Dict[str, Any]) -> bool:
    return all(earlier.get(field) == later.get(field) for field in ("dosage_unit", "route", "frequency"))


def _a_change_is_said(visit: Dict[str, Any], name: str) -> bool:
    """Whether any sentence of a visit's note names the drug and a change of dose in the same breath."""
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict):
        return True
    text = " ".join(str(note.get(field) or "") for field in THE_FIELDS_A_CHANGE_IS_SAID_IN)
    return any(name in sentence.lower() and A_CHANGE_OF_DOSE.search(sentence) for sentence in A_SENTENCE_BREAK.split(text))


def _the_dose_quoted_beside_the_drug(name: str, dose: float, unit: str) -> "re.Pattern[str]":
    figure = re.escape(f"{dose:g}")
    return re.compile(rf"(\b{re.escape(name)}\w*[^\d\n.;]{{0,40}}?(?<![\d.])){figure}((?![\d])[   ]?{re.escape(unit)})", re.I)


def _the_single_long_term_orders(visit: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The visit's long-term orders that are the only one of their drug, by the drug's name."""
    names = [_name_of(order) for order in visit.get("medications") or []]
    return {name: order for name, order in zip(names, visit.get("medications") or [])
            if name and names.count(name) == 1 and isinstance(order.get("dosage"), (int, float))
            and A_LONG_TERM_COURSE.search(str(order.get("duration")))
            and not A_DRUG_WHOSE_DOSE_MOVES_FOR_OTHER_REASONS.search(str(order.get("drug_name")))}


def _the_dose_carried_on(patient: Dict[str, Any], visit: Dict[str, Any], name: str, order: Dict[str, Any],
                         earlier: Dict[str, Any]) -> int:
    """Write the earlier visit's dose in a later order and in the passages that quote the later one."""
    now, was = earlier["dosage"], order["dosage"]
    order["dosage"] = now
    pattern = _the_dose_quoted_beside_the_drug(name, was, str(order.get("dosage_unit")))
    return 1 + rewritten_in_the_visit_and_its_plan(
        patient, visit, lambda passage: pattern.sub(lambda found: f"{found.group(1)}{now:g}{found.group(2)}", passage))


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Carry each long-term dose of one record from visit to visit, oldest first, unless a visit changes it.

    Args:
        patient: The patient, whose timeline follows a restated dose.
        visits: The patient's visits, corrected in place.

    Returns:
        How many orders took the earlier dose, and how many passages were restated with them.
    """
    last: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    carried = passages = 0
    chronological = sorted(visits, key=lambda visit: -(days_ago((visit.get("metadata") or {}).get("date_offset") or "-0 days") or 0))
    for visit in chronological:
        metadata = visit.get("metadata") or {}
        settled_elsewhere = (patient.get("mrn_no"), metadata.get("event_index")) in THE_VISITS_ANOTHER_PASS_SETTLED
        days = days_ago((visit.get("metadata") or {}).get("date_offset") or "-0 days") or 0
        for name, order in _the_single_long_term_orders(visit).items():
            if name in last:
                then, earlier = last[name]
                falls = order["dosage"] < earlier["dosage"]
                if (not settled_elsewhere and 0 <= then - days <= THE_LONGEST_GAP_A_DOSE_HOLDS_FOR_DAYS and falls
                        and _it_is_the_same_prescription(earlier, order) and not _a_change_is_said(visit, name)):
                    moved = _the_dose_carried_on(patient, visit, name, order, earlier)
                    carried += 1
                    passages += moved - 1
            last[name] = (days, order)
    return tallied({"orders carrying the earlier dose on": carried, "passages restated with them": passages})


def main() -> None:
    """Let a chronic dose hold between visits unless a visit says it changed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
