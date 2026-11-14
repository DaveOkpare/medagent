"""Let a dose be one the kidney the record measures can clear.

A hundred and twelve orders across nineteen records are written at the dose a working kidney
takes, at a visit whose own panel puts the filtration rate below the level that dose needs.
Fifty-seven are lamivudine, thirty-four are emtricitabine, thirteen are a combination tablet, four
are prophylactic enoxaparin 40 mg and four are fluconazole 200 mg maintenance. One more order, a
metformin, looks like the same fault and is not; it is dealt with below.

The cytidine analogue carries the clearest ladder, and the largest count. Lamivudine is given at
300 mg once daily above a clearance of 50, 150 mg between 30 and 49, 100 mg between 15 and 29,
50 mg between 5 and 14 and 25 mg below 5, and every formulary states it. Emtricitabine is
interchangeable with it and has no tablet small enough to follow that ladder, so where the record
is already on emtricitabine and already below 50 the backbone becomes the lamivudine the
programme stocks, at the dose the clearance allows. That removes a second fault in the same edit:
six of these records alternate between the two names from visit to visit, which no ART backbone
does.

Thirteen of the orders name a fixed-dose combination -- abacavir/lamivudine/dolutegravir,
tenofovir alafenamide/emtricitabine/efavirenz, tenofovir alafenamide/emtricitabine/dolutegravir,
tenofovir/lamivudine/dolutegravir. A combination tablet cannot be dose-reduced, so below a
clearance of 50 it is given as its separate components, which is what the plans are changed to
say. One component is exchanged rather than reduced: the disoproxil form of tenofovir is not given
at these clearances, so it separates to the alafenamide form every other record in the corpus is
on.

Twelve passages make a claim the figure beside them refutes, and are retyped: "renal-compatible",
"no dose adjustment needed for renal function", "no dose adjustment required at present", "no
adjustments are required at this time", two plans continuing a "fixed-dose" backbone at a
clearance that forbids one, four naming a combination tablet the orders beneath them have taken
apart, and two reciting a combined "300/200 mg" the ladder leaves behind.

The metformin is not this fault, and is not treated as it. EV000202 is thirty, carries no kidney
diagnosis, and ran a filtration rate of 75 and 63 for years. The 9 is a single reading taken
during a hypertensive emergency four weeks before the visit that re-prescribes the metformin --
an acute injury, not a settled clearance. The visit is a routine diabetes follow-up whose note
mentions the emergency, assesses three other problems and never looks at the kidney again. So that
one is repaired as what it is: the drug is withheld, the recheck is ordered, and the assessment
names the kidney.

What the measurement refuted. Eleven enoxaparin orders sit below a clearance of 30 at 63 to 80 mg
once daily, which looks like the full treatment dose written without adjustment. It is not: a
treatment dose is 1 mg/kg twice daily, and 1 mg/kg once daily is itself the reduced regimen for a
clearance under 30. Only the four written at the 40 mg prophylactic dose are wrong, and they
become 30 mg.

What is measured and left. Tenofovir alafenamide 25 mg is prescribed in five of these records at a
clearance below 15, where it is not recommended; correcting it means moving the backbone to
abacavir, which brings a hypersensitivity screen and a prose trail of its own. Several visits of
PT000167 and PT000376 order an abacavir combination while their prose names a tenofovir regimen,
which is a disagreement about the drug rather than its dose. Both are recorded here rather than
repaired.

Usage:
    python src/sampling/let_a_dose_be_one_the_kidney_can_clear.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_FILTRATION_RATE = re.compile(r"glomerular filtration|eGFR", re.IGNORECASE)
AS_A_FIGURE_IS_WRITTEN = re.compile(r"(\d+(?:\.\d+)?)")
# The corpus joins a figure to its unit with a narrow no-break space as often as a plain one.
A_GAP = r"[\s  ]"

# The clearance each rung of the lamivudine ladder tops out at, and the once-daily dose on it.
THE_LADDER_FOR_THE_ANALOGUE: Tuple[Tuple[float, float], ...] = ((5.0, 25.0), (15.0, 50.0),
                                                                (30.0, 100.0), (50.0, 150.0))
A_WORKING_KIDNEYS_DOSE_OF_THE_ANALOGUE = 300.0
THE_ANALOGUE_THE_PROGRAMME_STOCKS = "Lamivudine"
# Where the ladder starts. Below it the interchangeable analogue has no tablet small enough to
# follow the ladder, and a combination tablet cannot be reduced at all.
THE_LADDER_REACHES_UNDER = 50.0

A_PROPHYLACTIC_ENOXAPARIN = 40.0
A_PROPHYLAXIS_A_FAILING_KIDNEY_TAKES = 30.0
ENOXAPARIN_IS_REDUCED_UNDER = 30.0

A_FULL_FLUCONAZOLE_MAINTENANCE = 200.0
THE_MAINTENANCE_A_FAILING_KIDNEY_TAKES = 100.0
FLUCONAZOLE_IS_HALVED_UNDER = 50.0

# Double-strength cotrimoxazole, and the single-strength tablet a failing kidney takes instead.
A_DOUBLE_STRENGTH_COTRIMOXAZOLE = 960.0
A_SINGLE_STRENGTH_TABLET = 480.0
COTRIMOXAZOLE_IS_HALVED_UNDER = 30.0
# The drug is written five ways across the corpus, with either kind of hyphen.
IT_IS_COTRIMOXAZOLE = (r"(?:trimethoprim[‐-―\-]?sulfamethoxazole"
                       r"|co[‐-―\-]?trimoxazole|cotrimoxazole|TMP[‐-―\-/]?SMX)")

ONCE_DAILY = "once daily"
TWICE_DAILY = "twice daily"
EVERY_TWELVE_HOURS = "every 12 hours"
EVERY_TWENTY_FOUR_HOURS = "every 24 hours"

# A drug whose dose stays and whose interval stretches. Ciprofloxacin is given twelve-hourly to a
# working kidney and twenty-four-hourly below a clearance of thirty; metoclopramide's dose halves
# below fifteen rather than its interval stretching, so it is in the dose table above.
A_SCHEDULE_A_FAILING_KIDNEY_STRETCHES = re.compile(r"^ciprofloxacin$", re.IGNORECASE)
AS_A_SCHEDULE_IS_STRETCHED: Dict[str, str] = {TWICE_DAILY: ONCE_DAILY,
                                              EVERY_TWELVE_HOURS: EVERY_TWENTY_FOUR_HOURS}
A_SCHEDULE_IS_STRETCHED_UNDER = 30.0
# Below this clearance nitrofurantoin does not reach the urine and colchicine accumulates to a
# toxic level. Neither has a reduced dose, only a replacement.
A_DRUG_WITH_NO_REDUCED_DOSE_IS_REPLACED_UNDER = 30.0
# How the stretched schedule reads in prose and in a highlight, which name the drug and then its
# interval a few words later. The span may not cross a sentence or the pattern would reach the
# next drug's schedule.
AS_A_SCHEDULE_IS_WRITTEN: Tuple[Tuple["re.Pattern[str]", str], ...] = (
    (re.compile(r"\b(ciprofloxacin)([^.;\n]{0,34}?)twice daily", re.IGNORECASE),
     r"\g<1>\g<2>once daily"),
    (re.compile(rf"\b(ciprofloxacin)([^.;\n]{{0,34}}?)every 12({A_GAP}*)h", re.IGNORECASE),
     r"\g<1>\g<2>every 24\g<3>h"),
)

A_FULL_METOCLOPRAMIDE = 10.0
THE_METOCLOPRAMIDE_A_FAILING_KIDNEY_TAKES = 5.0
METOCLOPRAMIDE_IS_HALVED_UNDER = 15.0

# How the two analogues are written in prose, with the parenthetical abbreviation the notes
# sometimes put after the name, and the dose a working kidney takes.
AS_THE_ANALOGUE_IS_DOSED = re.compile(
    rf"\b(lamivudine|3TC)({A_GAP}+(?:\((?:3TC|LAM)\){A_GAP}+)?)\d{{2,3}}({A_GAP}*)mg\b",
    re.IGNORECASE)
AS_THE_OTHER_ANALOGUE_IS_DOSED = re.compile(
    rf"\b(emtricitabine|FTC)({A_GAP}+(?:\(FTC\){A_GAP}+)?)\d{{2,3}}({A_GAP}*)mg\b", re.IGNORECASE)
AS_THE_OTHER_ANALOGUE_IS_NAMED = re.compile(r"\b(emtricitabine|FTC)\b", re.IGNORECASE)
# The two drugs given for one episode rather than for life, with the dose a failing kidney takes.
AS_AN_EPISODE_DRUG_IS_DOSED: Tuple[Tuple[str, "re.Pattern[str]", float], ...] = (
    ("fluconazole",
     re.compile(rf"\b(fluconazole)({A_GAP}+){A_FULL_FLUCONAZOLE_MAINTENANCE:g}({A_GAP}*)mg\b",
                re.IGNORECASE),
     THE_MAINTENANCE_A_FAILING_KIDNEY_TAKES),
    ("enoxaparin",
     re.compile(rf"\b(enoxaparin)({A_GAP}+){A_PROPHYLACTIC_ENOXAPARIN:g}({A_GAP}*)mg\b",
                re.IGNORECASE),
     A_PROPHYLAXIS_A_FAILING_KIDNEY_TAKES),
    ("cotrimoxazole",
     re.compile(rf"\b({IT_IS_COTRIMOXAZOLE})({A_GAP}+)"
                rf"{A_DOUBLE_STRENGTH_COTRIMOXAZOLE:g}({A_GAP}*)mg\b", re.IGNORECASE),
     A_SINGLE_STRENGTH_TABLET),
    ("metoclopramide",
     re.compile(rf"\b(metoclopramide)({A_GAP}+){A_FULL_METOCLOPRAMIDE:g}({A_GAP}*)mg\b",
                re.IGNORECASE),
     THE_METOCLOPRAMIDE_A_FAILING_KIDNEY_TAKES),
)
AS_COTRIMOXAZOLE_IS_ORDERED = re.compile(rf"^{IT_IS_COTRIMOXAZOLE}\b", re.IGNORECASE)
# An order the ladder can move names one drug and counts it in milligrams. A combination tablet
# names three and is often counted in tablets, so the ladder would be reading someone else's
# figure; those are separated into their components instead.
IT_IS_ONE_ANALOGUE_ALONE = re.compile(
    r"^(?:lamivudine|3tc|emtricitabine|ftc)(?:\s+(?:oral|po))?$", re.IGNORECASE)
A_DOSE_IN_MILLIGRAMS = re.compile(r"^mg$", re.IGNORECASE)

# A combination tablet cannot be dose-reduced, so below the threshold it becomes its components.
# The analogue's dose is the one the clearance allows, so it is left for the ladder to fill.
THE_ANALOGUE_IN_A_COMBINATION = "the analogue"


class AComponent(NamedTuple):
    """One drug a combination tablet holds, as it reads once the tablet is taken apart.

    A dose of `None` is the analogue's, which the ladder fills from the clearance.
    """

    named: str
    dose: Optional[float]


AS_A_COMBINATION_IS_SEPARATED: Dict[str, Tuple[AComponent, ...]] = {
    "abacavir/lamivudine/dolutegravir": (AComponent("abacavir", 600.0),
                                         AComponent(THE_ANALOGUE_IN_A_COMBINATION, None),
                                         AComponent("dolutegravir", 50.0)),
    "tenofovir alafenamide/emtricitabine/efavirenz": (AComponent("tenofovir alafenamide", 25.0),
                                                      AComponent(THE_ANALOGUE_IN_A_COMBINATION,
                                                                 None),
                                                      AComponent("efavirenz", 600.0)),
    "tenofovir alafenamide/emtricitabine/dolutegravir": (AComponent("tenofovir alafenamide", 25.0),
                                                         AComponent(THE_ANALOGUE_IN_A_COMBINATION,
                                                                    None),
                                                         AComponent("dolutegravir", 50.0)),
    # The disoproxil form is the one this combination holds, and it is not given below a clearance
    # of 50 without stretching its interval. The alafenamide form needs no adjustment there, and is
    # what every other record in the corpus is on, so the component separates to that.
    "tenofovir/lamivudine/dolutegravir (tld)": (AComponent("tenofovir alafenamide", 25.0),
                                                AComponent(THE_ANALOGUE_IN_A_COMBINATION, None),
                                                AComponent("dolutegravir", 50.0)),
}


class AsTheHighlightsRead(NamedTuple):
    """One combination highlight, and the separate drugs the orders beneath it now name."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: Tuple[str, ...]


AS_THE_HIGHLIGHTS_READ: Tuple[AsTheHighlightsRead, ...] = (
    # `let_an_antiretroviral_answer_to_the_illness_it_treats` withdrew the abacavir and
    # the dolutegravir: this record names no HIV, and only the lamivudine answers to the
    # chronic hepatitis B its problem list does name.
    AsTheHighlightsRead("main", "PT000012", 12, "abacavir/lamivudine/dolutegravir 1 tablet "
                        "once daily",
                        ("lamivudine 50 mg once daily",)),
    AsTheHighlightsRead("main", "PT000073", 14, "Continuation of "
                        "tenofovir/lamivudine/dolutegravir",
                        ("abacavir 600 mg once daily", "lamivudine 100 mg once daily",
                         "dolutegravir 50 mg once daily")),
    AsTheHighlightsRead("main", "PT000191", 2, "tenofovir/lamivudine/dolutegravir 300 mg "
                        "once daily",
                        ("tenofovir alafenamide 25 mg once daily",
                         "lamivudine 150 mg once daily", "dolutegravir 50 mg once daily")),
    AsTheHighlightsRead("main", "PT000376", 20, "abacavir/lamivudine/dolutegravir 1 tablet "
                        "once daily",
                        ("abacavir 600 mg once daily", "lamivudine 150 mg once daily",
                         "dolutegravir 50 mg once daily")),
    # `let_an_antiretroviral_answer_to_the_illness_it_treats` withdrew the abacavir and
    # the dolutegravir: this record names no HIV, and only the lamivudine answers to the
    # chronic hepatitis B its problem list does name.
    AsTheHighlightsRead("eval", "EV000099", 4, "abacavir/lamivudine/dolutegravir 1 tablet "
                        "once daily",
                        ("lamivudine 50 mg once daily",)),
)


class AnOrderTheKidneyForbids(NamedTuple):
    """One order a failing kidney does not allow at any dose, and the drug that replaces it."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: Dict[str, Any]


# Nitrofurantoin needs a working kidney to reach the urine at all, and below a clearance of thirty
# it neither treats the infection nor stays out of the nerves. Colchicine is cleared by the kidney
# and accumulates to a toxic level there. Neither has a reduced dose; both have a replacement, and
# both are taken from the drugs these records already use -- cefixime for a cystitis, prednisolone
# for a gout flare.
AS_AN_ORDER_IS_REPLACED: Tuple[AnOrderTheKidneyForbids, ...] = (
    AnOrderTheKidneyForbids("main", "PT000478", 10, "nitrofurantoin",
                            {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": ONCE_DAILY, "duration": "5 days",
                             "adherence_status_verified": True}),
    AnOrderTheKidneyForbids("main", "PT000500", 11, "nitrofurantoin",
                            {"drug_name": "cefixime", "dosage": 200.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": ONCE_DAILY, "duration": "5 days",
                             "adherence_status_verified": True}),
    AnOrderTheKidneyForbids("main", "PT000134", 15, "colchicine",
                            {"drug_name": "prednisolone", "dosage": 30.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": ONCE_DAILY, "duration": "5 days",
                             "adherence_status_verified": True}),
)


def the_order_replaced(encounter: Dict[str, Any],
                       row: AnOrderTheKidneyForbids) -> Optional[bool]:
    """Put the drug a failing kidney allows where the one it forbids was, in place.

    Args:
        encounter: The visit, corrected in place.
        row: The order, and the drug that replaces it.

    Returns:
        `True` where it was replaced, `None` where it already reads that way, `False` where the
        visit holds neither drug.
    """
    orders = encounter.get("medications") or []
    named = str(row.instead["drug_name"]).lower()
    if any(str(one.get("drug_name") or "").lower() == named for one in orders):
        return None
    place = next((n for n, one in enumerate(orders)
                  if row.was in str(one.get("drug_name") or "").lower()), None)
    if place is None:
        return False
    orders[place] = dict(row.instead)
    return True


class AsTheClaimReads(NamedTuple):
    """One sentence claiming the kidney asks nothing of the dose written beside it.

    Each anchor is written as the passage reads once the doses and the backbone's name have been
    settled, because that substitution runs first and these sentences hold the words it moves.
    """

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_CLAIM_READS: Tuple[AsTheClaimReads, ...] = (
    AsTheClaimReads(
        "main", "PT000013", 13, "plan",
        "taken once daily, as no adjustments are required at this time.",
        "taken once daily, the lamivudine at the reduced dose his creatinine clearance calls for."),
    AsTheClaimReads(
        "main", "PT000167", 4, "assessment",
        "efavirenz) is considered renal‑compatible.",
        "efavirenz) is one this level of kidney function allows, with the lamivudine dose "
        "reduced to match it."),
    AsTheClaimReads(
        "main", "PT000167", 5, "plan",
        "adherence confirmed, no dose adjustment needed for renal function.",
        "adherence confirmed, the lamivudine at the dose her creatinine clearance calls for."),
    AsTheClaimReads(
        "main", "PT000260", 8, "plan",
        "eGFR in 3 months; no dose adjustment required at present.",
        "eGFR in 3 months; the lamivudine stays at the dose her clearance calls for."),
    AsTheClaimReads(
        "main", "PT000296", 28, "plan",
        "Lamivudine 100 mg (fixed‑dose) once daily",
        "Lamivudine 100 mg as separate tablets once daily"),
    AsTheClaimReads(
        "main", "PT000316", 10, "plan",
        "Continue current fixed‑dose ART (tenofovir alafenamide, lamivudine, efavirenz) "
        "once daily;",
        "Continue current ART (abacavir, lamivudine, efavirenz) once daily, the "
        "lamivudine as a separate tablet at the reduced dose;"),
    # The gout flare whose own assessment calls a clearance of 5 a preserved kidney.
    AsTheClaimReads(
        "main", "PT000134", 15, "assessment",
        "Renal function is preserved, allowing safe use of NSAID and colchicine",
        "Renal function is severely impaired, which rules out an NSAID and leaves colchicine "
        "unsafe at any dose"),
    AsTheClaimReads(
        "main", "PT000134", 15, "plan",
        "(to ensure safe NSAID/colchicine use)",
        "(the clearance already rules out both an NSAID and colchicine)"),
    AsTheClaimReads(
        "main", "PT000134", 15, "plan",
        "Medications: colchicine 500\u202f\u00b5g oral twice daily until symptoms settle, not to "
        "exceed 6\u202fmg total",
        "Medications: prednisolone 30\u202fmg orally once daily for 5\u202fdays, since her "
        "creatinine clearance rules out both an NSAID and colchicine"),
    # The two cystitis plans whose drug the clearance forbids.
    AsTheClaimReads(
        "main", "PT000478", 10, "plan",
        "Nitrofurantoin 100\u202fmg PO twice daily for 5\u202fdays (as already prescribed)",
        "Cefixime 200\u202fmg PO once daily for 5\u202fdays, nitrofurantoin being unreliable and "
        "unsafe at this clearance"),
    AsTheClaimReads(
        "main", "PT000500", 11, "plan",
        "Nitrofurantoin 100\u202fmg PO twice daily for 5\u202fdays \u2013 take with food to "
        "improve tolerability",
        "Cefixime 200\u202fmg PO once daily for 5\u202fdays, nitrofurantoin being unreliable and "
        "unsafe at this clearance"),
    AsTheClaimReads(
        "main", "PT000500", 11, "plan",
        "Counsel on cost\u2011effective options \u2013 nitrofurantoin is low\u2011cost and "
        "supplied through the clinic\u2019s generic programme",
        "Counsel on cost\u2011effective options \u2013 cefixime is supplied through the "
        "clinic\u2019s generic programme"),
    # A rate-control line written in milligrams of a drug given in micrograms, and as an infusion
    # it has no preparation for. The sentence after it already orders the dose correctly.
    AsTheClaimReads(
        "main", "PT000056", 27, "plan",
        "1. Rate control: IV digoxin/kg (14 mg) bolus over 2 minutes followed by continuous "
        "infusion at 5 mg/hour, titrate to achieve HR <100 bpm.",
        "1. Rate control: IV digoxin 500\u202f\u00b5g as a slow bolus, with a further "
        "250\u202f\u00b5g at six hours if the rate is still above 110 bpm, titrating to a heart "
        "rate below 100 bpm."),
    AsTheClaimReads(
        "main", "PT000167", 20, "plan",
        "Tenofovir/Lamivudine 300/200 mg PO daily and Efavirenz",
        "Abacavir 600 mg and Lamivudine 100 mg PO daily as separate tablets, and "
        "Efavirenz"),
    AsTheClaimReads(
        "main", "PT000167", 30, "plan",
        "Tenofovir/Lamivudine 300/200 mg PO daily + Efavirenz",
        # The backbone has since moved to abacavir, because this record's filtration rate is
        # sixteen to twenty-five, and the anchor to dolutegravir, because its programme switched
        # once. This row owns the lamivudine dose in that sentence and follows both.
        "Abacavir 600 mg and Lamivudine 100 mg PO daily as separate tablets + "
        "Dolutegravir"),
    AsTheClaimReads(
        "main", "PT000073", 14, "plan",
        "Continue current ART (abacavir/lamivudine/dolutegravir 300 mg PO daily)",
        "Continue current ART as separate tablets, since the combination cannot be reduced "
        "(abacavir 600 mg, lamivudine 100 mg and dolutegravir 50 mg PO daily)"),
    AsTheClaimReads(
        "main", "PT000191", 2, "plan",
        "• Refill tenofovir/lamivudine/dolutegravir 300 mg tablet – one tablet "
        "daily for the next 3 months (indefinite continuation).",
        "• Refill the regimen as separate tablets, since the combination cannot be reduced "
        "at this clearance – tenofovir alafenamide 25 mg daily, "
        "lamivudine 150 mg daily and dolutegravir 50 mg daily for the next "
        "3 months (indefinite continuation)."),
    AsTheClaimReads(
        "main", "PT000260", 15, "plan",
        "Continue current antiretroviral regimen (tenofovir alafenamide/lamivudine/dolutegravir)",
        "Continue current antiretroviral regimen as separate tablets (abacavir "
        "600 mg, lamivudine 100 mg, dolutegravir 50 mg)"),
    AsTheClaimReads(
        "main", "PT000376", 20, "plan",
        "The patient will start the fixed‑dose combination tenofovir/lamivudine/dolutegravir "
        "300 mg once daily for life",
        "The patient will start abacavir 600 mg, lamivudine 150 mg and dolutegravir "
        "50 mg once daily for life as separate tablets, the combination tablet being "
        "unsuitable at this level of kidney function"),
)

# The one record whose low reading is an acute injury rather than a settled clearance. Its routine
# follow-up re-prescribes the drug the injury forbids and never looks at the kidney, so the drug is
# withheld, the recheck ordered, and the kidney named in the assessment.
A_READING_NOBODY_RECHECKED = "EV000202"
THE_VISIT_THAT_DID_NOT_LOOK = 15
A_DRUG_AN_INJURED_KIDNEY_FORBIDS = "metformin"
THE_ANTIHYPERTENSIVE_THE_PLAN_MAINTAINS = "amlodipine"
A_DOSE_OF_THE_ANTIHYPERTENSIVE = 10.0
AS_THE_UNRECHECKED_VISIT_READS: Tuple[AsTheClaimReads, ...] = (
    AsTheClaimReads(
        "eval", A_READING_NOBODY_RECHECKED, THE_VISIT_THAT_DID_NOT_LOOK, "assessment",
        "3. Chronic Hepatitis B – stable",
        "3. Renal function – not reassessed since the hypertensive emergency four weeks ago, "
        "when the eGFR was 9 mL/min/1.73m2; metformin is unsafe until the clearance is known. "
        "\n4. Chronic Hepatitis B – stable"),
    AsTheClaimReads(
        "eval", A_READING_NOBODY_RECHECKED, THE_VISIT_THAT_DID_NOT_LOOK, "plan",
        "• Continue metformin 500 mg orally twice daily (indefinite). ",
        "• Withhold metformin and send serum creatinine and eGFR today; the last reading, "
        "four weeks ago, was 9 mL/min/1.73m2. HbA1c is within target, so no replacement agent is "
        "started pending the result. "),
)
AS_THE_UNRECHECKED_HIGHLIGHT_READS = ("Metformin per protocol",
                                      "amlodipine 10 mg once daily; metformin withheld pending "
                                      "renal recheck")


def the_dose_the_clearance_allows(rate: float) -> float:
    """The once-daily lamivudine dose a given creatinine clearance takes.

    Args:
        rate: The filtration rate, in mL/min/1.73m2.

    Returns:
        The dose in milligrams.
    """
    for ceiling, dose in THE_LADDER_FOR_THE_ANALOGUE:
        if rate < ceiling:
            return dose
    return A_WORKING_KIDNEYS_DOSE_OF_THE_ANALOGUE


def the_filtration_rate_at(encounters: Sequence[Dict[str, Any]],
                           encounter: Dict[str, Any]) -> Optional[float]:
    """The filtration rate the record had measured by the day of one visit.

    A dose answers to the clearance known when it is written, not to one measured afterwards, and
    where a visit measures a falling series its own last figure is the treated value.

    Args:
        encounters: The patient's visits.
        encounter: The visit the order sits at.

    Returns:
        The rate, or `None` where the record had measured none by then.
    """
    when = _when(encounter)
    measured = [(_when(one), _the_rates_in(one)[-1])
                for one in encounters
                if _when(one) >= when and _the_rates_in(one)]
    return min(measured, key=lambda row: row[0])[1] if measured else None


def _the_rates_in(encounter: Dict[str, Any]) -> List[float]:
    """Every filtration rate one visit's panels report, in the order they are written."""
    return [float(found.group(1))
            for panel in encounter.get("lab_results") or ()
            for metric in panel.get("metrics") or ()
            if A_FILTRATION_RATE.search(str(metric.get("name") or ""))
            for found in [AS_A_FIGURE_IS_WRITTEN.search(str(metric.get("observed_value") or ""))]
            if found]


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def the_combination_separated(encounter: Dict[str, Any], rate: float) -> int:
    """Give one visit's combination tablet as the separate drugs its clearance needs, in place.

    Args:
        encounter: The visit, corrected in place.
        rate: The filtration rate known by that day.

    Returns:
        How many combination orders were separated.
    """
    orders = encounter.get("medications")
    if not orders or rate >= THE_LADDER_REACHES_UNDER:
        return 0
    separated = 0
    settled: List[Dict[str, Any]] = []
    for order in orders:
        components = AS_A_COMBINATION_IS_SEPARATED.get(str(order.get("drug_name") or "").lower())
        if components is None:
            settled.append(order)
            continue
        for component in components:
            apart = dict(order)
            apart["drug_name"] = (THE_ANALOGUE_THE_PROGRAMME_STOCKS
                                  if component.named == THE_ANALOGUE_IN_A_COMBINATION
                                  else component.named)
            apart["dosage"] = (the_dose_the_clearance_allows(rate) if component.dose is None
                               else component.dose)
            apart["dosage_unit"] = "mg"
            settled.append(apart)
        separated += 1
    if separated:
        encounter["medications"] = settled
    return separated


def the_orders_settled(encounter: Dict[str, Any], rate: float) -> List[str]:
    """Put one visit's orders on the doses its own clearance allows, in place.

    Args:
        encounter: The visit, corrected in place.
        rate: The filtration rate known by that day.

    Returns:
        The drug each changed order names, as the words the prose table is keyed on.
    """
    moved = []
    for order in encounter.get("medications") or ():
        named = str(order.get("drug_name") or "").strip().lower()
        try:
            dose = float(order.get("dosage"))
        except (TypeError, ValueError):
            continue
        once_daily = str(order.get("frequency")) == ONCE_DAILY
        allowed = the_dose_the_clearance_allows(rate)
        alone = (IT_IS_ONE_ANALOGUE_ALONE.match(named)
                 and A_DOSE_IN_MILLIGRAMS.match(str(order.get("dosage_unit") or "").strip()))
        if alone and "lamivudine" in named and allowed != dose:
            order["dosage"] = allowed
        elif alone and "emtricitabine" in named and rate < THE_LADDER_REACHES_UNDER:
            order["drug_name"] = THE_ANALOGUE_THE_PROGRAMME_STOCKS
            order["dosage"] = allowed
        elif "enoxaparin" in named and dose == A_PROPHYLACTIC_ENOXAPARIN and once_daily \
                and rate < ENOXAPARIN_IS_REDUCED_UNDER:
            order["dosage"] = A_PROPHYLAXIS_A_FAILING_KIDNEY_TAKES
        elif "fluconazole" in named and dose == A_FULL_FLUCONAZOLE_MAINTENANCE and once_daily \
                and rate < FLUCONAZOLE_IS_HALVED_UNDER:
            order["dosage"] = THE_MAINTENANCE_A_FAILING_KIDNEY_TAKES
        elif AS_COTRIMOXAZOLE_IS_ORDERED.match(named) \
                and dose == A_DOUBLE_STRENGTH_COTRIMOXAZOLE and once_daily \
                and rate < COTRIMOXAZOLE_IS_HALVED_UNDER:
            order["dosage"] = A_SINGLE_STRENGTH_TABLET
            moved.append("cotrimoxazole")
            continue
        elif "metoclopramide" in named and dose == A_FULL_METOCLOPRAMIDE \
                and rate < METOCLOPRAMIDE_IS_HALVED_UNDER:
            order["dosage"] = THE_METOCLOPRAMIDE_A_FAILING_KIDNEY_TAKES
            moved.append("metoclopramide")
            continue
        elif A_SCHEDULE_A_FAILING_KIDNEY_STRETCHES.match(named) \
                and str(order.get("frequency")) in AS_A_SCHEDULE_IS_STRETCHED \
                and rate < A_SCHEDULE_IS_STRETCHED_UNDER:
            order["frequency"] = AS_A_SCHEDULE_IS_STRETCHED[str(order["frequency"])]
            moved.append(named)
            continue
        else:
            continue
        moved.append(THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower() if alone else named)
    return moved


def it_moves_the_backbone(encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether one record orders a cytidine analogue at a visit whose clearance moves its dose.

    The prose edit renames the backbone, so it is held to the records whose orders move with it. A
    record that merely mentions the drug keeps the words its own orders use.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether the backbone moves in this record.
    """
    for encounter in encounters:
        rate = the_filtration_rate_at(encounters, encounter)
        if rate is None or rate >= THE_LADDER_REACHES_UNDER:
            continue
        for order in encounter.get("medications") or ():
            named = str(order.get("drug_name") or "").lower()
            if "lamivudine" in named or "emtricitabine" in named:
                return True
    return False


def the_passage_redosed(written: str, rate: float, moved: Sequence[str]) -> str:
    """One passage with every dose this pass moved written the way the orders now read.

    The backbone is a lifelong drug, so once a record moves it every passage reciting it takes the
    dose the clearance allows, whether or not this particular visit wrote the order. The episode
    drugs are only redosed where the visit's own order moved, so prose and orders cannot disagree.

    Args:
        written: The passage.
        rate: The filtration rate known by that day.
        moved: The drugs this record moves, as `the_orders_settled` names them.

    Returns:
        The passage, settled.
    """
    dose = f"{the_dose_the_clearance_allows(rate):g}"
    settled = written
    if THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower() in moved and rate < THE_LADDER_REACHES_UNDER:
        settled = AS_THE_OTHER_ANALOGUE_IS_DOSED.sub(
            lambda found: _as_the_analogue_is_named(found.group(1)) + found.group(2) + dose
            + found.group(3) + "mg", settled)
        settled = AS_THE_OTHER_ANALOGUE_IS_NAMED.sub(
            lambda found: _as_the_analogue_is_named(found.group(1)), settled)
        settled = AS_THE_ANALOGUE_IS_DOSED.sub(rf"\g<1>\g<2>{dose}\g<3>mg", settled)
    for named, pattern, reduced in AS_AN_EPISODE_DRUG_IS_DOSED:
        if named in moved:
            settled = pattern.sub(rf"\g<1>\g<2>{reduced:g}\g<3>mg", settled)
    if any(A_SCHEDULE_A_FAILING_KIDNEY_STRETCHES.match(one) for one in moved):
        for pattern, instead in AS_A_SCHEDULE_IS_WRITTEN:
            settled = pattern.sub(instead, settled)
    return settled


def _as_the_analogue_is_named(was: str) -> str:
    """The analogue the programme stocks, written the way the name it replaces was written."""
    if was.isupper():
        return "3TC"
    if was[:1].isupper():
        return THE_ANALOGUE_THE_PROGRAMME_STOCKS
    return THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()


def the_prose_settled(encounter: Dict[str, Any], rate: float, moved: Sequence[str]) -> int:
    """Put one visit's prose on the backbone and doses its own clearance allows, in place.

    Args:
        encounter: The visit, corrected in place.
        rate: The filtration rate known by that day.
        moved: The drugs whose orders this visit moved.

    Returns:
        How many note fields changed.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = the_passage_redosed(written, rate, moved)
        if settled != written:
            body[field] = settled
            changed += 1
    return changed


def the_highlights_settled(entry: Optional[Dict[str, Any]], rate: float,
                           moved: Sequence[str]) -> int:
    """Put one planned visit's medication highlights on the doses its clearance allows, in place.

    Args:
        entry: The planned event, corrected in place, or `None` where the timeline holds none.
        rate: The filtration rate known by that day.
        moved: The drugs whose orders this visit moved.

    Returns:
        How many highlights changed.
    """
    listed = ((entry or {}).get("key_highlights") or {}).get("medication_highlights")
    if not listed:
        return 0
    changed = 0
    for place, one in enumerate(listed):
        settled = the_passage_redosed(str(one), rate, moved)
        if settled != one:
            listed[place] = settled
            changed += 1
    return changed


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def the_combination_highlight_separated(patient: Dict[str, Any],
                                        row: AsTheHighlightsRead) -> Optional[bool]:
    """Name the separate drugs where one planned visit's highlight named the tablet, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        row: The highlight, and the drugs that replace it.

    Returns:
        `True` where it was separated, `None` where it already reads that way, `False` where the
        timeline holds neither reading.
    """
    listed = ((_the_planned_visit(patient, row.at) or {}).get("key_highlights")
              or {}).get("medication_highlights")
    if listed is None:
        return False
    if all(one in listed for one in row.instead):
        return None
    if row.was not in listed:
        return False
    place = listed.index(row.was)
    listed[place:place + 1] = list(row.instead)
    return True


def the_claim_settled(encounters: Sequence[Dict[str, Any]], row: AsTheClaimReads) -> Optional[bool]:
    """Retype one sentence that claims the kidney asks nothing of the dose beside it, in place.

    Args:
        encounters: The patient's visits.
        row: The sentence, and how it should read.

    Returns:
        `True` where it was retyped, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    if visit is None:
        return False
    body = (visit.get("note") or {}).get("note") or {}
    written = str(body.get(row.field) or "")
    if row.instead in written:
        return None
    if row.was not in written:
        return False
    opens, closes = the_one_span(written, row.was, f"{row.mrn} visit {row.at} {row.field}")
    body[row.field] = written[:opens] + row.instead + written[closes:]
    return True


def the_withheld_drug_replaced(encounter: Dict[str, Any]) -> int:
    """Take the drug an injured kidney forbids out of one visit's orders, in place.

    The plan's own hypertension item says the antihypertensive is maintained, so the order list
    keeps that drug in the withdrawn one's place rather than emptying.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders changed.
    """
    orders = encounter.get("medications") or []
    kept = [one for one in orders
            if A_DRUG_AN_INJURED_KIDNEY_FORBIDS not in str(one.get("drug_name") or "").lower()]
    withdrawn = len(orders) - len(kept)
    if not withdrawn:
        return 0
    kept.append({"drug_name": THE_ANTIHYPERTENSIVE_THE_PLAN_MAINTAINS,
                 "dosage": A_DOSE_OF_THE_ANTIHYPERTENSIVE, "dosage_unit": "mg", "route": "oral",
                 "frequency": ONCE_DAILY, "duration": "indefinite",
                 "adherence_status_verified": True})
    encounter["medications"] = kept
    return withdrawn


def the_withheld_highlight_settled(patient: Dict[str, Any]) -> int:
    """Say in one planned visit's highlights that the drug was withheld, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.

    Returns:
        How many highlights changed.
    """
    entry = _the_planned_visit(patient, THE_VISIT_THAT_DID_NOT_LOOK)
    listed = ((entry or {}).get("key_highlights") or {}).get("medication_highlights")
    was, instead = AS_THE_UNRECHECKED_HIGHLIGHT_READS
    if not listed or was not in listed:
        return 0
    listed[listed.index(was)] = instead
    return 1


def the_doses_over_the_clearance(patients: Sequence[Dict[str, Any]],
                                 emr: Dict[str, Any]) -> List[Tuple[str, int, str]]:
    """Every order still written above the dose its visit's own clearance allows.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        One row per order, as the record number, the event number and the drug.
    """
    over = []
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None:
                continue
            for order in encounter.get("medications") or ():
                if _it_is_over_the_clearance(order, rate):
                    over.append((str(patient["mrn_no"]),
                                 (encounter.get("metadata") or {}).get("event_index"),
                                 str(order.get("drug_name"))))
    return over


def _it_is_over_the_clearance(order: Dict[str, Any], rate: float) -> bool:
    """Whether one order asks more of the kidney than the given clearance can give."""
    named = str(order.get("drug_name") or "").strip().lower()
    try:
        dose = float(order.get("dosage"))
    except (TypeError, ValueError):
        return False
    once_daily = str(order.get("frequency")) == ONCE_DAILY
    if named in AS_A_COMBINATION_IS_SEPARATED and rate < THE_LADDER_REACHES_UNDER:
        return True
    if IT_IS_ONE_ANALOGUE_ALONE.match(named) \
            and A_DOSE_IN_MILLIGRAMS.match(str(order.get("dosage_unit") or "").strip()):
        if "emtricitabine" in named:
            return rate < THE_LADDER_REACHES_UNDER
        return dose > the_dose_the_clearance_allows(rate)
    if "enoxaparin" in named and once_daily:
        return dose == A_PROPHYLACTIC_ENOXAPARIN and rate < ENOXAPARIN_IS_REDUCED_UNDER
    if "fluconazole" in named and once_daily:
        return dose == A_FULL_FLUCONAZOLE_MAINTENANCE and rate < FLUCONAZOLE_IS_HALVED_UNDER
    return False


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's doses against the clearance each visit measured."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = read(patients_path)
    emr = read(emr_path)
    counted = {"a combination tablet given as its separate drugs": 0,
               "an order put on the dose its clearance allows": 0,
               "a passage put on the backbone and dose its clearance allows": 0,
               "a highlight put on the dose its clearance allows": 0,
               "a claim the figure beside it refutes": 0,
               "a drug withheld until the injured kidney is rechecked": 0}
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        moves = it_moves_the_backbone(encounters)
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None:
                continue
            at = (encounter.get("metadata") or {}).get("event_index")
            counted["a combination tablet given as its separate drugs"] += \
                the_combination_separated(encounter, rate)
            moved = the_orders_settled(encounter, rate)
            counted["an order put on the dose its clearance allows"] += len(moved)
            if moves:
                moved = list(moved) + [THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()]
            if not moved:
                continue
            counted["a passage put on the backbone and dose its clearance allows"] += \
                the_prose_settled(encounter, rate, moved)
            counted["a highlight put on the dose its clearance allows"] += \
                the_highlights_settled(_the_planned_visit(patient, at), rate, moved)
    held = {str(patient["mrn_no"]): patient for patient in patients}
    for replaced in AS_AN_ORDER_IS_REPLACED:
        if replaced.cohort != cohort:
            continue
        visit = next((one for one in emr.get(replaced.mrn) or []
                      if (one.get("metadata") or {}).get("event_index") == replaced.at), None)
        settled = the_order_replaced(visit, replaced) if visit is not None else False
        if settled is None:
            continue
        key = ("an order no dose of it would make safe" if settled
               else "REPLACEMENTS NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    for highlights in AS_THE_HIGHLIGHTS_READ:
        if highlights.cohort != cohort or highlights.mrn not in held:
            continue
        separated = the_combination_highlight_separated(held[highlights.mrn], highlights)
        if separated is None:
            continue
        if not separated:
            counted["HIGHLIGHTS NOT FOUND"] = counted.get("HIGHLIGHTS NOT FOUND", 0) + 1
        else:
            counted["a highlight put on the dose its clearance allows"] += 1
    for row in AS_THE_CLAIM_READS + AS_THE_UNRECHECKED_VISIT_READS:
        if row.cohort != cohort:
            continue
        settled = the_claim_settled(emr.get(row.mrn) or [], row)
        if settled is None:
            continue
        if not settled:
            counted.setdefault("CLAIMS NOT FOUND", 0)
            counted["CLAIMS NOT FOUND"] += 1
        else:
            counted["a claim the figure beside it refutes"] += 1
    for patient in patients:
        if str(patient["mrn_no"]) != A_READING_NOBODY_RECHECKED:
            continue
        visit = next((one for one in emr.get(A_READING_NOBODY_RECHECKED) or []
                      if (one.get("metadata") or {}).get("event_index")
                      == THE_VISIT_THAT_DID_NOT_LOOK), None)
        if visit is not None:
            counted["a drug withheld until the injured kidney is rechecked"] += \
                the_withheld_drug_replaced(visit) + the_withheld_highlight_settled(patient)
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a dose be one the kidney can clear."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
