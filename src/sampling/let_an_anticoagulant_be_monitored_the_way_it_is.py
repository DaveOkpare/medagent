"""Let an oral anticoagulant be monitored the way that anticoagulant is monitored.

Warfarin is dosed to an INR and a direct oral anticoagulant is not: apixaban is given at a fixed
5 mg twice daily, and what is watched instead is whether the patient takes both doses and whether
the kidney that clears it still can. Five records are on apixaban and nothing else -- twenty,
sixteen, sixteen, eight and six orders of it, every one at its own standard dose -- and all five are
written as though it were warfarin. Thirty-four passages give it a therapeutic INR, target one
between 2.0 and 3.0, check it weekly until stable, or counsel the patient on the importance of
regular INR monitoring. Eleven laboratory panels carry an INR banded 2.0-3.0, one of them spelling
the error out in the band itself: "2.0-3.0 (therapeutic range for AF on apixaban)".

The corpus already knows the rule and says it three times. PT000124's own twenty-first visit reads
"Apixaban is a direct oral anticoagulant and has no INR to monitor, so what is checked instead is
adherence to the twice-daily dose and the renal function the dose depends on"; PT000453's sixteenth
reads "Continue apixaban 5 mg PO twice daily; no INR monitoring required"; PT000118's seventeenth
says the same of a DOAC. So the drug stays -- sixty-six orders say what it is -- and the monitoring
comes to what those three sentences describe.

Three records go wrong the other way. PT000098, PT000056 and PT000118 are each on warfarin and
nothing else, eleven, ten and eight orders of it, and each has a passage calling the drug a direct
oral anticoagulant. PT000118's is the plainest, contradicting itself inside one clause: "continue
warfarin 5 mg PO once daily, titrated to an INR of 2-3; no INR monitoring required for DOAC". The
warfarin half of each is right and the borrowed half is what goes.

Every panel that was ordered to monitor the apixaban is withdrawn, because all eleven visits already
hold the renal panel that does monitor it -- except PT000453's first visit, whose only panel is the
one carrying both, so there the INR is taken out and the creatinine beside it kept.

Four passages naming both drugs as alternatives are left exactly as they are, because naming the
choice is not making the error: "warfarin with INR target 2-3 or a DOAC", "if warfarin is used, or
assess adherence to a DOAC if prescribed", "hold anticoagulation (warfarin/DOAC) pending endoscopy".
So are four coagulation screens banded 0.8-1.2 -- an INR can be measured on apixaban, it is simply
not a target -- and the peri-operative screen that found a coagulopathy before a tracheostomy.

One dose moves with them. PT000288 is ordered apixaban 2.5 mg twice daily at one visit of sixteen
and 5 mg at the other fifteen. The reduced dose needs two of three -- eighty years old, sixty
kilograms or less, creatinine 1.5 mg/dL or more -- and she meets exactly one at every visit of her
record, being seventy-eight at the visit in question. That visit's own plan says 5 mg.

Usage:
    python src/sampling/let_an_anticoagulant_be_monitored_the_way_it_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
EMR_PATH = DATA_DIR / "emr.json"
PATIENTS_PATH = DATA_DIR / "patients.json"

RECORDS_ON_A_DIRECT_ORAL_ANTICOAGULANT = 5
RECORDS_ON_A_VITAMIN_K_ANTAGONIST = 3
PANELS_ORDERED_TO_MONITOR_A_DOAC = 11
PASSAGES_NAMING_BOTH_DRUGS_AND_LEFT = 4
THE_DOSE_HER_OTHER_FIFTEEN_VISITS_ORDER = 5.0
THE_REDUCED_DOSE_SHE_DOES_NOT_QUALIFY_FOR = 2.5

WHOSE_ANTICOAGULANT_IS_A_DOAC: Tuple[str, ...] = ("PT000124", "PT000288", "PT000220",
                                                  "PT000278", "PT000453")
WHOSE_ANTICOAGULANT_IS_A_VITAMIN_K_ANTAGONIST: Tuple[str, ...] = ("PT000098", "PT000056",
                                                                  "PT000118")


class AsThePassageReads(NamedTuple):
    """One passage, and the reading the drug its own visit orders supports."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# Anchors are the shortest span that is unique in its field, so a long sentence is not retyped
# around the clause that is wrong.
AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    # PT000124. Its first visit is before the atrial fibrillation and before any drug is chosen,
    # so it cannot promise the monitoring one of the two drugs needs -- and this record goes on to
    # be given the one that needs none.
    AsThePassageReads("PT000124", 1, "plan",
                      "the necessity for anticoagulation and regular INR monitoring will be "
                      "discussed at that time",
                      "the necessity for anticoagulation, and how it would be monitored, will be "
                      "discussed at that time"),
    AsThePassageReads("PT000124", 3, "assessment",
                      "His anticoagulation with apixaban is therapeutic, reflected by an INR of 2.5,",
                      "His anticoagulation with apixaban is established, with renal function "
                      "adequate for the dose,"),
    AsThePassageReads("PT000124", 3, "plan",
                      "with repeat INR testing in seven days and thereafter monthly if stable",
                      "with renal function rechecked in seven days and thereafter monthly if "
                      "stable"),
    AsThePassageReads("PT000124", 4, "objective",
                      "Laboratory: INR 2.5 (therapeutic range for apixaban), serum creatinine",
                      "Laboratory: serum creatinine"),
    AsThePassageReads("PT000124", 4, "assessment",
                      "and anticoagulated with therapeutic INR.",
                      "and anticoagulated with apixaban at the dose his renal function allows."),
    AsThePassageReads("PT000124", 4, "plan",
                      "Maintain apixaban 5 mg PO twice daily; target INR 2.0–3.0.",
                      "Maintain apixaban 5 mg PO twice daily; a direct oral anticoagulant has no "
                      "INR to target."),
    AsThePassageReads("PT000124", 4, "plan",
                      "Arrange INR check in 4 weeks.",
                      "Arrange renal function check in 4 weeks."),
    AsThePassageReads("PT000124", 5, "plan",
                      "repeat BNP, full metabolic panel, CBC and INR today to quantify congestion "
                      "and ensure safe anticoagulation",
                      "repeat BNP, full metabolic panel and CBC today to quantify congestion and "
                      "confirm the renal function the apixaban dose depends on"),
    AsThePassageReads("PT000124", 5, "plan",
                      "and apixaban 5 mg PO twice daily with INR monitoring.",
                      "and apixaban 5 mg PO twice daily, with adherence and renal function "
                      "watched rather than an INR."),
    AsThePassageReads("PT000124", 7, "assessment",
                      "Laboratory studies show therapeutic INR and a mildly elevated BNP",
                      "Laboratory studies show preserved renal function and a mildly elevated BNP"),
    AsThePassageReads("PT000124", 7, "assessment",
                      "Repeat routine labs (INR, BMP, CBC, BNP) in 4 weeks.",
                      "Repeat routine labs (BMP, CBC, BNP) in 4 weeks."),
    AsThePassageReads("PT000124", 7, "plan",
                      "apixaban dosing as previously titrated (target INR 2.5-3.0).",
                      "apixaban 5 mg PO twice daily, a fixed dose that is not titrated to a "
                      "blood level."),
    AsThePassageReads("PT000124", 7, "plan",
                      "Order repeat INR, BMP, CBC, and BNP;",
                      "Order repeat BMP, CBC, and BNP;"),
    AsThePassageReads("PT000124", 14, "assessment",
                      "anticoagulated with apixaban, INR therapeutic at 2.4.",
                      "anticoagulated with apixaban, renal function adequate for the dose."),
    AsThePassageReads("PT000124", 14, "plan",
                      "Order repeat labs before next visit: CBC, BMP, BNP, INR.",
                      "Order repeat labs before next visit: CBC, BMP, BNP."),
    AsThePassageReads("PT000124", 14, "plan",
                      "Continue apixaban 5 mg PO twice daily; therapeutic INR confirmed at 2.4.",
                      "Continue apixaban 5 mg PO twice daily; adherence confirmed and renal "
                      "function unchanged."),
    AsThePassageReads("PT000124", 22, "assessment",
                      "transitioned to oral therapy pending INR.",
                      "transitioned to oral apixaban, which needs no bridging to a blood level."),
    AsThePassageReads("PT000124", 31, "assessment",
                      "and his INR is within the therapeutic range.",
                      "and his renal function remains adequate for his apixaban dose."),
    AsThePassageReads("PT000124", 31, "plan",
                      "with the next INR check scheduled in four weeks to keep the INR between "
                      "2.0 and 3.0",
                      "with the next renal function check scheduled in four weeks, the dose "
                      "answering to it rather than to an INR"),
    AsThePassageReads("PT000124", 31, "plan",
                      "including a basic metabolic panel, BNP and INR, will be repeated",
                      "including a basic metabolic panel and BNP, will be repeated"),
    # The replacement has to carry enough of its surroundings to be distinctive: a bare full stop
    # is already in every field, so the settled-check would read the row as done before it ran.
    AsThePassageReads("PT000124", 32, "objective",
                      " pg/mL), INR 2.5 (therapeutic range 2.0‑3.0).",
                      " pg/mL)."),
    AsThePassageReads("PT000124", 32, "assessment",
                      "Anticoagulation with apixaban remains therapeutic (INR 2.5).",
                      "Anticoagulation with apixaban continues at the dose his renal function "
                      "allows."),
    AsThePassageReads("PT000124", 32, "assessment",
                      "and apixaban over‑ or under‑anticoagulation (INR >3.5 or <2.0).",
                      "and apixaban taken irregularly or at a dose his renal function no longer "
                      "allows."),
    AsThePassageReads("PT000124", 32, "plan",
                      "and apixaban 5 mg PO twice daily targeting INR 2‑3.",
                      "and apixaban 5 mg PO twice daily, which has no INR to target."),
    AsThePassageReads("PT000124", 32, "plan",
                      "repeat CBC, BMP, BNP and INR in 3 months",
                      "repeat CBC, BMP and BNP in 3 months"),
    # PT000288
    AsThePassageReads("PT000288", 2, "objective",
                      "Laboratory review: INR 2.9 (therapeutic range), serum creatinine",
                      "Laboratory review: serum creatinine"),
    AsThePassageReads("PT000288", 2, "plan",
                      "• Continue apixaban 5 mg PO twice daily; INR therapeutic (2.0‑3.0).",
                      "• Continue apixaban 5 mg PO twice daily; it has no INR to monitor."),
    AsThePassageReads("PT000288", 2, "plan",
                      "Repeat INR in 4 weeks.", "Repeat renal function in 4 weeks."),
    AsThePassageReads("PT000288", 2, "plan",
                      "importance of regular INR monitoring,",
                      "importance of taking both daily doses,"),
    AsThePassageReads("PT000288", 3, "objective",
                      "Laboratory testing shows a therapeutic INR of 2.9, normal renal function",
                      "Laboratory testing shows normal renal function"),
    AsThePassageReads("PT000288", 3, "assessment",
                      "anticoagulation is therapeutic, as reflected by the INR.",
                      "anticoagulation is established, with renal function adequate for the "
                      "apixaban dose."),
    AsThePassageReads("PT000288", 3, "plan",
                      "checking the INR again in four weeks or sooner if her diet, other "
                      "medicines or symptoms change",
                      "checking her renal function again in four weeks; the dose does not answer "
                      "to her diet as a vitamin‑K antagonist would"),
    AsThePassageReads("PT000288", 4, "plan",
                      "- Apixaban 5 mg PO twice daily, target INR 2.0–3.0; check INR weekly "
                      "until stable.",
                      "- Apixaban 5 mg PO twice daily; there is no INR to check."),
    AsThePassageReads("PT000288", 4, "plan",
                      "- Review INR weekly until therapeutic, then monthly.",
                      "- Review renal function at three months, then yearly."),
    AsThePassageReads("PT000288", 7, "plan",
                      "apixaban 5 mg PO twice daily with INR monitoring to maintain therapeutic "
                      "range",
                      "apixaban 5 mg PO twice daily, with adherence and renal function watched "
                      "rather than an INR"),
    AsThePassageReads("PT000288", 7, "plan",
                      "continue routine INR checks as per existing schedule",
                      "continue routine renal function checks as per existing schedule"),
    AsThePassageReads("PT000288", 16, "plan",
                      "apixaban 5 mg PO twice daily were continued with the INR at 2.5.",
                      "apixaban 5 mg PO twice daily were continued."),
    AsThePassageReads("PT000288", 17, "daily_notes",
                      "apixaban maintained with target INR 2‑3.",
                      "apixaban maintained at its usual dose."),
    AsThePassageReads("PT000288", 23, "daily_notes",
                      "She was switched to oral apixaban with a target INR of 2–3 and",
                      "She was switched to oral apixaban and"),
    # PT000220
    AsThePassageReads("PT000220", 5, "objective",
                      "Laboratory: INR 2.9 (therapeutic range 2.0-3.0), Creatinine",
                      "Laboratory: Creatinine"),
    AsThePassageReads("PT000220", 5, "assessment",
                      "Therapeutic anticoagulation on apixaban (INR 2.9) and normal renal "
                      "function.",
                      "Anticoagulation established on apixaban, with normal renal function."),
    AsThePassageReads("PT000220", 5, "plan",
                      "repeat INR in 4 weeks or sooner if symptoms change",
                      "repeat renal function in 4 weeks or sooner if symptoms change"),
    AsThePassageReads("PT000220", 10, "daily_notes",
                      "switch enoxaparin to apixaban (target INR 2‑3).",
                      "switch enoxaparin to apixaban."),
    AsThePassageReads("PT000220", 16, "assessment",
                      "recent INR/DOAC level was within therapeutic range.",
                      "his renal function remains adequate for the dose."),
    AsThePassageReads("PT000220", 16, "plan",
                      "recent INR/DOAC level remains therapeutic.",
                      "renal function remains adequate for the dose."),
    # PT000278
    AsThePassageReads("PT000278", 1, "plan",
                      "If apixaban were considered, an INR would be checked then.",
                      "If apixaban were considered, renal function would decide the dose."),
    AsThePassageReads("PT000278", 2, "assessment",
                      "and anticoagulated, as evidenced by a therapeutic INR.",
                      "and anticoagulated on apixaban, with renal function adequate for the "
                      "dose."),
    AsThePassageReads("PT000278", 2, "plan",
                      "aiming for an INR between 2.0 and 3.0 with the next INR check in four "
                      "weeks",
                      "with the next renal function check in four weeks"),
    # PT000453
    AsThePassageReads("PT000453", 1, "objective",
                      "Laboratory testing shows an INR of 2.3, which is within the therapeutic "
                      "range, and a serum creatinine",
                      "Laboratory testing shows a serum creatinine"),
    AsThePassageReads("PT000453", 1, "assessment",
                      "His INR is therapeutic, confirming adequate anticoagulation with "
                      "apixaban, and his renal function remains normal, supporting the continued "
                      "use of his current regimen.",
                      "His renal function remains normal, supporting the continued use of "
                      "apixaban at its current dose."),
    AsThePassageReads("PT000453", 1, "plan",
                      "with a repeat INR in two weeks to confirm ongoing therapeutic levels",
                      "with renal function rechecked in two weeks"),
    # The three warfarin records, the other way about.
    AsThePassageReads("PT000098", 26, "assessment",
                      "within safe limits for continued direct oral anticoagulant therapy.",
                      "within safe limits for continued warfarin therapy."),
    AsThePassageReads("PT000056", 2, "assessment",
                      "is within acceptable limits for a direct oral anticoagulant.",
                      "is within acceptable limits for warfarin."),
    AsThePassageReads("PT000056", 2, "plan",
                      "to confirm ongoing suitability for the DOAC.",
                      "to confirm ongoing suitability for warfarin."),
    AsThePassageReads("PT000118", 17, "plan",
                      "titrated to an INR of 2-3; no INR monitoring required for DOAC.",
                      "titrated to an INR of 2-3."),
)


class AsThePanelIsOrdered(NamedTuple):
    """One panel ordered to monitor a drug that is not monitored that way."""

    mrn: str
    at: int
    panel: str
    # The metric to take out, where the panel carries something worth keeping beside it.
    keeping: Optional[str]
    renamed: Optional[str]


AS_THE_PANEL_IS_ORDERED: Tuple[AsThePanelIsOrdered, ...] = (
    AsThePanelIsOrdered("PT000124", 3, "Coagulation and Renal Function", None, None),
    AsThePanelIsOrdered("PT000124", 4, "Prothrombin Time / INR", None, None),
    AsThePanelIsOrdered("PT000124", 7, "Coagulation Panel", None, None),
    AsThePanelIsOrdered("PT000124", 14, "Coagulation Study", None, None),
    AsThePanelIsOrdered("PT000124", 31, "Coagulation Panel", None, None),
    AsThePanelIsOrdered("PT000124", 32, "INR", None, None),
    AsThePanelIsOrdered("PT000288", 2, "International Normalized Ratio (INR)", None, None),
    AsThePanelIsOrdered("PT000288", 3, "International Normalized Ratio (INR)", None, None),
    AsThePanelIsOrdered("PT000220", 5, "International Normalized Ratio (INR)", None, None),
    AsThePanelIsOrdered("PT000278", 2, "Coagulation Panel", None, None),
    # The only panel this visit holds, so the creatinine beside the INR is what keeps it.
    AsThePanelIsOrdered("PT000453", 1, "Coagulation and Renal Function Panel",
                        "Serum Creatinine", "Renal Function Panel"),
)

AN_INR_IS_NAMED = ("INR", "International Normalized Ratio (INR)", "International Normalised Ratio")


class AsTheDoseReads(NamedTuple):
    """One order's dose, and the dose the rest of the record gives."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float


AS_THE_DOSE_READS: Tuple[AsTheDoseReads, ...] = (
    AsTheDoseReads("PT000288", 13, "apixaban", THE_REDUCED_DOSE_SHE_DOES_NOT_QUALIFY_FOR,
                   THE_DOSE_HER_OTHER_FIFTEEN_VISITS_ORDER),
)


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Dict[str, Any]:
    """The visit of one chart at an event index.

    Args:
        encounters: The record's whole chart.
        at: The visit's `event_index`.

    Returns:
        The visit.

    Raises:
        ValueError: If the chart has no such index.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] == at:
            return encounter
    msg = f"no visit {at} to correct"
    raise ValueError(msg)


def the_passage_of_the_note_settled(encounters: Sequence[Dict[str, Any]],
                                    row: AsThePassageReads) -> int:
    """Let one passage describe the monitoring its own drug needs.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the two readings.

    Returns:
        1 if the passage moved, 0 if it was already settled.

    Raises:
        ValueError: If the field holds neither reading.
    """
    body = (_the_visit(encounters, row.at).get("note") or {}).get("note")
    if not isinstance(body, dict) or not isinstance(body.get(row.field), str):
        msg = f"{row.mrn} visit {row.at} has no {row.field!r}"
        raise ValueError(msg)
    written = body[row.field]
    if row.instead in written:
        return 0
    settled = the_passage_settled(written, row.was, row.instead)
    if settled == written:
        msg = f"{row.mrn} visit {row.at} {row.field!r} holds neither reading of {row.was[:60]!r}"
        raise ValueError(msg)
    body[row.field] = settled
    return 1


def the_panel_withdrawn(encounters: Sequence[Dict[str, Any]], row: AsThePanelIsOrdered) -> int:
    """Take off one panel that was monitoring a drug it cannot monitor.

    Where the panel carries something worth keeping, only the ratio is taken out and the panel is
    renamed for what is left of it.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the panel and what to keep.

    Returns:
        1 if the panel moved, 0 if it was already settled.
    """
    visit = _the_visit(encounters, row.at)
    panels = visit.get("lab_results") or []
    for position, panel in enumerate(panels):
        if panel.get("panel_name") != row.panel:
            continue
        if row.keeping is None:
            panels.pop(position)
            return 1
        kept = [metric for metric in panel.get("metrics") or []
                if metric.get("name") not in AN_INR_IS_NAMED]
        if len(kept) == len(panel.get("metrics") or []):
            return 0
        panel["metrics"] = kept
        if row.renamed:
            panel["panel_name"] = row.renamed
        panel["indication"] = ("Assess the renal function the anticoagulant dose depends on.")
        return 1
    return 0


def the_dose_settled(encounters: Sequence[Dict[str, Any]], row: AsTheDoseReads) -> int:
    """Let one order carry the dose the rest of the record gives.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the drug and the two doses.

    Returns:
        1 if the dose moved, 0 if it was already settled.
    """
    for order in _the_visit(encounters, row.at).get("medications") or []:
        if row.drug not in (order.get("drug_name") or "").lower():
            continue
        if order.get("dosage") == row.instead:
            return 0
        if order.get("dosage") == row.was:
            order["dosage"] = row.instead
            return 1
    return 0


def the_highlight_settled(patient: Dict[str, Any], at: int) -> int:
    """Let a planned visit's highlights stop quoting a ratio its panel no longer holds.

    Args:
        patient: The patient's header, edited in place.
        at: The visit's `event_index`.

    Returns:
        The number of highlight lines removed or rewritten.
    """
    moved = 0
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != at:
            continue
        for kind, lines in (entry.get("key_highlights") or {}).items():
            if not isinstance(lines, list):
                continue
            kept = [line for line in lines
                    if not (isinstance(line, str) and "INR" in line
                            and ("2.0-3.0" in line or "therapeutic" in line.lower()))]
            if len(kept) != len(lines):
                moved += len(lines) - len(kept)
                entry["key_highlights"][kind] = kept
    return moved


def _run(dry_run: bool) -> Dict[str, int]:
    """Let every oral anticoagulant be monitored the way that drug is monitored.

    Args:
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr = json.loads(EMR_PATH.read_text())
    patients = json.loads(PATIENTS_PATH.read_text())
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for passage in AS_THE_PASSAGE_READS:
        tally("a passage monitoring a drug the way the other drug is monitored",
              the_passage_of_the_note_settled(emr[passage.mrn], passage))
    for panel in AS_THE_PANEL_IS_ORDERED:
        tally("a panel ordered to monitor what it cannot",
              the_panel_withdrawn(emr[panel.mrn], panel))
        if panel.mrn in by_mrn:
            tally("a highlight quoting the ratio that panel reported",
                  the_highlight_settled(by_mrn[panel.mrn], panel.at))
    for dose in AS_THE_DOSE_READS:
        tally("a dose the record's own criteria do not reduce",
              the_dose_settled(emr[dose.mrn], dose))

    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(EMR_PATH, emr)
        write(PATIENTS_PATH, patients)
    return counted


def main() -> None:
    """Let an oral anticoagulant be monitored the way it is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_run(arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
