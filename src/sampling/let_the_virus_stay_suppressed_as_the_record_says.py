"""
Holds one record to the suppressed HIV infection the rest of it describes, on one regimen.

PT000173 has been on antiretroviral therapy for a decade. Her planned timeline says her viral load
"had reached undetectable levels" nine years ago; seven clinic visits since then report it
undetectable with a CD4 count between 500 and 620; her family "confirms strict adherence"; and the
ambulance notes describe her arriving breathless "despite adherence to antiretroviral therapy".
Two emergency visits contradict all of it. At 450 days she has a CD4 of 78 and a viral load of
250,000, and at 180 days a CD4 of 45 and a viral load over a million -- yet the clinic visit one
month after the first reports a CD4 of 620 and an undetectable load, which no recovery from
virological failure does. A CD4 cannot go from 78 to 620 in a month, and it cannot go from 45 to
over 500 in three.

What those two visits actually hold is severe pneumonia, which a ninety-year-old woman with stage 5
kidney disease gets without any help from her virus. The second is already written that way -- a
bacterial septic shock on ceftriaxone and metronidazole -- and only its labels call her HIV
advanced. The first is written as Pneumocystis pneumonia, which needs a CD4 under 200 to be
plausible, and treats it with 825 mg of trimethoprim-sulfamethoxazole every six hours in a woman
whose filtration is 10, a dose that would poison her. It becomes the severe community-acquired
pneumonia its own radiograph, hypoxia and raised lactate dehydrogenase support, treated with
renally dosed ceftriaxone and azithromycin. Both keep a CD4 dip, because an acute illness really
does drop the count for a few weeks, and both keep her load undetectable.

The regimen is the second half of the same problem: fourteen visits name six different
combinations, swapping emtricitabine for lamivudine and dolutegravir for efavirenz and back again
from one visit to the next. Her record supports exactly one history -- the tenofovir, lamivudine
and efavirenz she came in on, the programme switch to dolutegravir nine months later, and then one
change the kidney forces. Tenofovir is not given below a filtration of 30, which hers crosses at
the visit 42 months ago, so abacavir takes its place from there on, and lamivudine, which the
kidney clears, comes down with the filtration: 150 mg while she is in stage 4 and 50 mg once the
admission leaves her in stage 5.

Usage:
    python src/sampling/let_the_virus_stay_suppressed_as_the_record_says.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
WHOSE_RECORD = "PT000173"

# A narrow no-break space and a non-breaking hyphen run through these notes.
_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"

# The visit where her filtration fell below 30, which is where tenofovir has to stop, and the
# visit where it fell below 15, which is where lamivudine comes down again.
THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM = 8
THE_KIDNEY_HALVES_LAMIVUDINE_FROM = 11
A_RENAL_SPARING_BACKBONE = "abacavir"
HOW_MUCH_ABACAVIR = "600 mg"
HOW_MUCH_LAMIVUDINE_IN_STAGE_FOUR = "150 mg"
HOW_MUCH_LAMIVUDINE_IN_STAGE_FIVE = "50 mg"


def how_much_lamivudine(index: int) -> str:
    """The lamivudine dose one visit's filtration allows.

    Args:
        index: The visit's event index.

    Returns:
        The dose, written the way the orders beside it are.
    """
    return (HOW_MUCH_LAMIVUDINE_IN_STAGE_FIVE if index >= THE_KIDNEY_HALVES_LAMIVUDINE_FROM
            else HOW_MUCH_LAMIVUDINE_IN_STAGE_FOUR)


def the_one_regimen_for(index: int) -> Tuple[Tuple[str, str], ...]:
    """The substitutions one visit's drug names need to read as the single regimen she is on.

    Ordered longest first, so that a short pattern cannot eat the dose a long one needs.

    Args:
        index: The visit's event index.

    Returns:
        Case-insensitive pattern and replacement pairs.
    """
    lamivudine = how_much_lamivudine(index)
    return (
        (rf"tenofovir alafenamide{_GAP}25{_GAP}mg", f"{A_RENAL_SPARING_BACKBONE} "
                                                    f"{HOW_MUCH_ABACAVIR}"),
        (rf"tenofovir{_GAP}300{_GAP}mg", f"{A_RENAL_SPARING_BACKBONE} {HOW_MUCH_ABACAVIR}"),
        (r"tenofovir alafenamide", A_RENAL_SPARING_BACKBONE),
        (r"tenofovir", A_RENAL_SPARING_BACKBONE),
        (rf"emtricitabine{_GAP}200{_GAP}mg", f"lamivudine {lamivudine}"),
        (r"emtricitabine", "lamivudine"),
        (rf"lamivudine{_GAP}300{_GAP}mg", f"lamivudine {lamivudine}"),
        (rf"efavirenz{_GAP}600{_GAP}mg", "dolutegravir 50 mg"),
        (r"efavirenz", "dolutegravir"),
    )


# The visits before the kidney forces the switch, where only the two interchangeable partners of
# tenofovir need settling on the one the rest of her record names.
AS_THE_EARLY_VISITS_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    (rf"[Ee]mtricitabine/[Tt]enofovir alafenamide{_GAP}200{_GAP}mg PO daily and",
     "lamivudine 300 mg with tenofovir alafenamide 25 mg PO daily and"),
    (rf"emtricitabine{_GAP}200{_GAP}mg", "lamivudine 300 mg"),
    (r"[Ee]mtricitabine", "lamivudine"),
)

# What a visit orders: the backbone her filtration allows, lamivudine at the dose it allows, and
# the dolutegravir she was switched to, in the shape her other orders are written in.
AN_ORDER_IS_WRITTEN = {"dosage_unit": "mg", "route": "oral", "frequency": "once daily",
                       "duration": "indefinite", "adherence_status_verified": True}
# Every name the swapping regimens reach for, so an order carrying any of them is rewritten.
AN_ANTIRETROVIRAL = re.compile(r"tenofovir|emtricitabine|efavirenz|abacavir|lamivudine|dolutegravir",
                               re.I)
# The visit she came in on efavirenz, which is hers to keep: the programme switched her to
# dolutegravir at the next one, and a legacy regimen is not an inconsistency.
THE_REGIMEN_SHE_CAME_IN_ON = 4
# The sentence that records the switch, which names the drug it stops, so the substitutions that
# replace that name everywhere else have to leave this one line alone.
A_LINE_THAT_NAMES_THE_STOP = "tenofovir is stopped"


def as_it_should_be_ordered(index: int) -> Tuple[Dict[str, Any], ...]:
    """The three agents one visit should order.

    Args:
        index: The visit's event index.

    Returns:
        The orders, written the way her other orders are.
    """
    backbone = ({"drug_name": A_RENAL_SPARING_BACKBONE, "dosage": float(HOW_MUCH_ABACAVIR.split()[0])}
                if index >= THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM
                else {"drug_name": "tenofovir alafenamide", "dosage": 25.0})
    lamivudine = (float(how_much_lamivudine(index).split()[0])
                  if index >= THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM else 300.0)
    return tuple({**AN_ORDER_IS_WRITTEN, **agent} for agent in
                 (backbone, {"drug_name": "lamivudine", "dosage": lamivudine},
                  {"drug_name": "dolutegravir", "dosage": 50.0}))

# Lines the drug-name substitutions cannot reach, by event index.
AS_THE_VISIT_SHOULD_READ: Dict[int, Tuple[Tuple[str, str], ...]] = {
    # The visit the national programme moved her off efavirenz, which her notes record as a
    # regimen she is already on rather than one she changed to.
    5: ((r"Current antiretroviral therapy \(tenofovir alafenamide, lamivudine, dolutegravir\) "
         r"remains effective",
         "Her efavirenz was changed to dolutegravir at this visit under the national transition, "
         "and the rest of her antiretroviral therapy (tenofovir alafenamide and lamivudine) is "
         "unchanged and remains effective"),
        (rf"Continue current ART regimen \(tenofovir", "Continue the new ART regimen (tenofovir")),
    8: ((r"Continue current antiretroviral regimen; no change required\.",
         "Her filtration has fallen below 30 mL/min/1.73 m2, so tenofovir is stopped and abacavir "
         "600 mg once daily substituted, with lamivudine reduced to 150 mg once daily and "
         "dolutegravir unchanged. HLA-B*5701 testing is not available at this facility and the "
         "allele is rare in this population, so the family is counselled on the symptoms of a "
         "hypersensitivity reaction and told to stop the drug and return if any appear."),),
    13: ((rf"\(abacavir{_GAP}600{_GAP}mg, lamivudine{_GAP}50{_GAP}mg, dolutegravir{_GAP}50{_GAP}"
          rf"mg PO daily\)",
          "(abacavir 600 mg, lamivudine 50 mg and dolutegravir 50 mg PO daily, the lamivudine "
          "dose her filtration allows)"),),
    17: ((rf"\(abacavir/lamivudine/dolutegravir\){_GAP}600{_GAP}mg PO daily",
          "(abacavir 600 mg, lamivudine 50 mg and dolutegravir 50 mg PO daily, as single agents "
          "because the fixed-dose combination carries more lamivudine than her kidney allows)"),),
    28: ((r"\(dolutegravir/abacavir/lamivudine\) 1 tablet PO daily",
          "(abacavir 600 mg, lamivudine 50 mg and dolutegravir 50 mg PO daily)"),),
}

# A CD4 count drops for a few weeks in any severe illness, and comes back with it. Hers is written
# as a collapse that the visits on either side of it disprove.
A_REACTIVE_DIP = {17: ("78 cells/µL", "410 cells/µL"), 26: ("45 cells/µL", "365 cells/µL")}
AS_THE_LOAD_READS = {17: ("250,000 copies/mL", "<20 copies/mL"),
                     26: ("High (>1,000,000 copies/mL)", "<20 copies/mL")}

# The first emergency visit, written as an opportunistic infection it has no immunology for, read
# instead as the severe community-acquired pneumonia its own findings describe.
AS_THE_PNEUMONIA_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    (r"Severe Pneumocystis jirovecii pneumonia \(PJP\) in the setting of advanced HIV "
     r"\(CD4 78, unsuppressed viral load\)\.",
     "Severe community-acquired pneumonia with hypoxaemic respiratory failure in a "
     "ninety-year-old woman with stage 5 chronic kidney disease."),
    (r"Ongoing HIV infection, non‑adherent viral suppression\.",
     "HIV infection remains virologically suppressed; the CD4 count is reactively depressed by "
     "the acute illness and should be repeated once she has recovered."),
    (r"Acute hypoxemia secondary to PJP\.", "Acute hypoxaemia secondary to the pneumonia."),
    (r"Findings consistent with Pneumocystis jirovecii pneumonia\.",
     "Findings consistent with a severe bilateral pneumonia."),
    (rf"Diffuse bilateral interstitial infiltrates with a ground{_HYPHEN}glass appearance, no "
     rf"focal consolidation or pleural effusion\.",
     "Patchy bilateral airspace opacification, denser in both lower zones, without pleural "
     "effusion."),
    (rf"Start high{_HYPHEN}dose intravenous trimethoprim{_HYPHEN}sulfamethoxazole 825{_GAP}mg TMP"
     rf"{_GAP}component \(equivalent to 5{_GAP}g SMX\) IV every 6{_GAP}hours for 21{_GAP}days\.",
     "Start intravenous ceftriaxone 1 g once daily with azithromycin 500 mg once daily, both "
     "doses chosen for a filtration of 10 mL/min/1.73 m2, for seven days."),
    # The two-week steroid taper is the protocol for the infection she does not have.
    (rf"Adjunctive prednisone 40{_GAP}mg PO daily for 5{_GAP}days then taper over 2{_GAP}weeks\.",
     "Adjunctive prednisone 40 mg PO daily for 5 days."),
    (r"Pneumocystis jirovecii pneumonia \(PJP\)", "Severe community-acquired pneumonia"),
    (r"Human immunodeficiency virus infection, unsuppressed",
     "Human immunodeficiency virus infection, virologically suppressed on antiretroviral therapy"),
)
WHAT_IT_WAS_TREATED_WITH = "trimethoprim-sulfamethoxazole"
WHAT_A_SEVERE_PNEUMONIA_IS_TREATED_WITH = (
    {"drug_name": "ceftriaxone", "dosage": 1000.0, "dosage_unit": "mg", "route": "intravenous",
     "frequency": "once daily", "duration": "7 days", "adherence_status_verified": True},
    {"drug_name": "azithromycin", "dosage": 500.0, "dosage_unit": "mg", "route": "intravenous",
     "frequency": "once daily", "duration": "7 days", "adherence_status_verified": True},
)

# The second emergency visit, whose treatment is already an ordinary bacterial sepsis and only
# whose labels call her immune system failed.
AS_THE_SEPSIS_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    (r"Septic shock \(A41\.9\) most likely from a presumed pulmonary source \(pneumonia\) in the "
     r"setting of advanced HIV/AIDS with CD4 \d+ cells/µL and high viral load\.",
     "Septic shock (A41.9) most likely from a presumed pulmonary source (pneumonia), in a "
     "ninety-year-old woman with stage 5 chronic kidney disease whose HIV infection is "
     "virologically suppressed on antiretroviral therapy."),
    (r"HIV disease, advanced \(B24\) with severe immunosuppression\.",
     "HIV disease (B20), virologically suppressed on antiretroviral therapy, with a CD4 count "
     "reactively depressed by the sepsis."),
    (r"she has advanced HIV on ART", "she has HIV on antiretroviral therapy"),
    (r"Septic shock secondary to pneumonia in HIV-positive patient",
     "Septic shock secondary to community-acquired pneumonia"),
    (r"Human immunodeficiency virus disease, advanced",
     "Human immunodeficiency virus disease, virologically suppressed on antiretroviral therapy"),
)
AN_ADVANCED_HIV_CODE = "B24"
THE_CODE_FOR_HIV_ON_TREATMENT = "B20"


def _said_case_insensitively(written: str, readings: Tuple[Tuple[str, str], ...]) -> str:
    """One piece of prose with every reading applied, keeping the capitalisation it had.

    Args:
        written: The prose as it stands.
        readings: Pattern and replacement pairs, ordered longest first.

    Returns:
        The corrected prose.
    """
    for pattern, instead in readings:
        written = re.sub(pattern, lambda found: (instead.capitalize() if found.group(0)[:1].isupper()
                                                 else instead), written, flags=re.I)
    return written


def the_prose_settled(held: Any, readings: Tuple[Tuple[str, str], ...],
                      case_insensitively: bool = False) -> int:
    """Apply one set of readings to every piece of prose in a record, in place.

    Args:
        held: Any part of the record, corrected in place.
        readings: Pattern and replacement pairs, ordered longest first.
        case_insensitively: Whether a pattern should match whatever case it finds and the
            replacement follow it, which the drug names need and the sentences do not.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        if case_insensitively:
            if A_LINE_THAT_NAMES_THE_STOP in written:
                continue
            corrected = _said_case_insensitively(written, readings)
        else:
            corrected = written
            for pattern, instead in readings:
                corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_orders_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's antiretroviral orders onto the one regimen her kidney allows, in place.

    An order is only rewritten where one stands: a visit that reports the regimen in prose without
    ordering it keeps ordering nothing.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were replaced.
    """
    orders = encounter.get("medications") or []
    standing = [position for position, order in enumerate(orders)
                if AN_ANTIRETROVIRAL.search(str(order.get("drug_name") or ""))]
    regimen = as_it_should_be_ordered(encounter["metadata"]["event_index"])
    if not standing or [orders[position] for position in standing] == list(regimen):
        return 0
    for position in reversed(standing):
        orders.pop(position)
    orders[standing[0]:standing[0]] = [dict(order) for order in regimen]
    return len(standing)


def the_pneumonia_settled(encounter: Dict[str, Any]) -> int:
    """Replace the opportunistic infection's treatment with the pneumonia's, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were replaced.
    """
    orders = encounter.get("medications") or []
    standing = [position for position, order in enumerate(orders)
                if WHAT_IT_WAS_TREATED_WITH in str(order.get("drug_name") or "").lower()]
    if not standing:
        return 0
    for position in reversed(standing):
        orders.pop(position)
    orders[standing[0]:standing[0]] = [dict(order)
                                       for order in WHAT_A_SEVERE_PNEUMONIA_IS_TREATED_WITH]
    return len(standing)


def the_figures_settled(encounter: Dict[str, Any]) -> int:
    """Put one emergency visit's CD4 and viral load to a reactive dip on suppression, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many figures changed.
    """
    index = encounter["metadata"]["event_index"]
    readings = tuple(reading for reading in (A_REACTIVE_DIP.get(index), AS_THE_LOAD_READS.get(index))
                     if reading)
    if not readings:
        return 0
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for said, instead in readings:
            corrected = corrected.replace(said, instead)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_code_settled(encounter: Dict[str, Any]) -> int:
    """Put an advanced-HIV code onto the one for an infection on treatment, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many codes changed.
    """
    changed = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or []:
        if diagnosis.get("icd10_code") == AN_ADVANCED_HIV_CODE:
            diagnosis["icd10_code"] = THE_CODE_FOR_HIV_ON_TREATMENT
            changed += 1
    return changed


def the_record_settled(encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Hold one record's virus to the suppression the rest of it describes, in place.

    Args:
        encounters: Her visits, corrected in place.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        if index >= THE_KIDNEY_RULES_OUT_TENOFOVIR_FROM:
            tally("a line naming one of the six regimens",
                  the_prose_settled(encounter, the_one_regimen_for(index), True))
        else:
            tally("a partner of tenofovir settled on the one her record names",
                  the_prose_settled(encounter, AS_THE_EARLY_VISITS_SHOULD_READ))
        tally("a line the drug names could not reach",
              the_prose_settled(encounter, AS_THE_VISIT_SHOULD_READ.get(index, ())))
        if index != THE_REGIMEN_SHE_CAME_IN_ON:
            tally("an order now on the one regimen her kidney allows", the_orders_settled(encounter))
        if index in A_REACTIVE_DIP:
            readings = (AS_THE_PNEUMONIA_SHOULD_READ if index == min(A_REACTIVE_DIP)
                        else AS_THE_SEPSIS_SHOULD_READ)
            tally("a line calling her immune system failed", the_prose_settled(encounter, readings))
            tally("an advanced-HIV code on an infection under treatment", the_code_settled(encounter))
            tally("a treatment for the illness she did not have", the_pneumonia_settled(encounter))
        tally("a CD4 or a load that the visits either side of it disprove",
              the_figures_settled(encounter))
    return counted


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let the one record that calls its own suppressed virus failed say what it is."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    counted = the_record_settled(emr.get(WHOSE_RECORD) or [])
    if counted and not dry_run:
        write(DATA_DIR / EMR_FILE, emr)
    return counted


def main() -> None:
    """Let the virus stay suppressed, on one regimen, as the record says it is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
