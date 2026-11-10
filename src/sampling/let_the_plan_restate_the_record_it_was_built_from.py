"""Let the generator's plan restate the record the service actually serves.

Each profile in `patients.json` carries an `expected_event_timeline`: the plan each visit was
generated from, holding an `encounter_summary` and a set of `key_highlights` per visit. Two things
read it rather than the chart -- `extract_details_context` hands both to the brief generator
unaltered, and the viewer renders the medication and note highlights -- so a figure the plan keeps
after the chart has moved is a figure that reaches a reader as though it were the record. A review
round reported PT000773's artesunate at 138 mg and EV000209's amoxicillin at 875 mg as live faults
when the served orders had already been corrected to 31.5 mg and 440 mg: the plan was what they
were reading.

**A medication highlight the chart has moved past: 308 of them, in 160 records.** Every
weight-based dose pass this corpus has run corrected the order and the sentence and left the
plan's highlight behind, which is why paracetamol accounts for 143 of them, artesunate 51,
enoxaparin 44 and amoxicillin 25. The note's own prose arbitrates 292, and needs no clinical rule
to do it: the note writes the drug at the order's dose and never at the plan's. Nothing points the
other way -- in 14,951 highlights there is not one the note settles for the plan, and not one it
states both figures for -- which is what makes the plan a copy of the record rather than a second
opinion about it. Only the figure moves; the frequency the plan phrases its own way is left alone.

Reading a clause is most of the work, and four spellings each hid a figure the note does state.
A note writes a thousand apart ("vitamin A 10 000 IU" against an order of 10000), writes an
adult's gram where the order holds a thousand milligrams ("paracetamol 1 g"), spells a drug with
a non-breaking hyphen the order spells plainly ("co-trimoxazole"), and puts its own rule between
the drug and the dose ("15 mg/kg per dose (approximately 440 mg)"). Widening the clause for that
last one is what a character count cannot do safely: at 110 characters "Enoxaparin continued, and
... atorvastatin 80 mg nightly" reads as an enoxaparin of eighty. So the span is bounded by meaning
instead -- it may not cross another drug's dose, while a per-kilogram rate is one drug's own
arithmetic and does not interrupt. That reaches 140 characters and settles 11 more highlights than
a 40-character window, including the one case the window had called ambiguous.

The remaining 16 are rostered in `A_DOSE_THE_SILENT_NOTE_LEAVES`, whose notes state neither figure.
What is checked for those is not the plan, which has no standing of its own, but that the order is
a dose the record supports: three where the plan wrote "1 mg" and meant one milligram per kilogram,
one whose order states its rule in its own duration, four at fifteen milligrams per kilogram of the
body the chart weighs, four adult doses against a paediatric figure, two artesunates at 2.4 mg/kg,
one the same patient's own earlier visit orders, and one at the corpus's paediatric amoxicillin.

What is not read as a disagreement, and the census that says so:

    393 highlights    Name a drug the visit orders more than once, and every one of them matches
                      one of those orders -- which is what the rehydration passes left when they
                      replaced a single order with an hour's litre and its continuation. The plan
                      is partial there rather than wrong.
    30 highlights     Name a drug the visit does not order at all, which is
                      `let_the_highlight_name_the_drug_the_visit_ordered`'s class and settled there.
    3 highlights      State a per-kilogram rule rather than a dose -- "Activated charcoal 1 g/kg",
                      "Mannitol 0.5 g/kg IV bolus" -- which the order's own grams cannot be
                      compared with, and which each note states beside the gram it comes to.
    9,500 highlights  Already state the order's dose, and 5,025 are not a drug-and-dose line.

Four of those nine thousand five hundred state it in another unit, which a unit mismatch used to
leave undecided: "glyceryl trinitrate 400 mcg" against an order of 0.4 mg, "ceftriaxone 2 g"
against 2000 mg. Reading both as an amount of one kind settles them, and it settled one the other
way too -- PT000105's eleventh visit planned "amoxicillin/clavulanate 0.9 g" where the order and
the note both hold 750 mg, which is 150 mg less and not a spelling of the same dose.

**A summary naming a person its own notes replaced: 2 of 9,578.** A first detector put the class
at 174, and the reading is the same as everywhere else in this pass -- the summary is a narrative
and the note is the record, so the two name people from different sides. 49 summaries say
"caregiver" where the note says which relative that is; "neighbor" and "neighbour" are the same
word; and most of the rest are a relation written from the other person's point of view, which is
ordinary English: "her daughter reported closer attention to her mother's dosing" calls the
patient the mother, "his son attended given his father's difficulty" calls the patient the father,
and "her young son's future" is the thirteen-year-old the visit is about. A neighbour watching the
children, a postpartum "mother", and the grandmother whose glibenclamide was swallowed are each
somebody other than the proxy. Narrowing to a summary naming one specific relative where the note
names a different one leaves 15, and reading those leaves 2.

Both are PT001435, a man of thirty-three. His summaries call him unusually young for his
diagnosis, name a mother where both notes name the neighbour who brought him -- there is a test on
that in `let_each_named_record_say_one_thing` -- and hand him a daughter the record does not hold.

A per-kilogram rule cannot stand in for the prose, and the corpus's own medians show why: pooled
over adults and children they put 415 orders at more than three times the median for their drug,
and the first thirty are prednisone at 1.84 mg/kg for a sixteen-kilogram child, a gram of
methylprednisolone, a 300 mg clopidogrel load and a 20 mg zinc -- every one of them standard. A
median taken across mixed ages and fixed-dose drugs is not a rule, so it is not used as one.

**A summary quoting a weight the record does not support: 7.** `encounter_summary` is otherwise
faithful -- 769 of its 781 stated weights agree with the `vitals` of the visit they describe.
Comparing a summary against `vitals` is not enough to fault it, though, and the note is the arbiter
here as it is for the highlights. Two of the seven are a figure the note replaces outright:

    PT001448 visit 1    The summary says 51.6 kg where the note says "Her weight is 53 kg, height
                        155.6 cm giving a BMI of 21.7". Its index already reads as the note does.
    PT001452 visit 1    The summary says 61.6 kg and an index of 27.1 where the note says "She
                        weighs 60.1 kg, giving a BMI of 21.4", so the index moves with the weight.

The other five are the summary's own figure, not a stale one:

    PT000367 visit 22   "weight 4 kg below usual" is a difference and not a weight, which is what
    PT000376 visit 20   a first detector read as a disagreement in all four of these. The phrase is
    PT000452 visit 2    the record's own and says nothing about what the body weighs.
    PT000728 visit 1
    PT000780 visit 1    A five-night admission. The note has both figures and the summary quotes
                        each in its place -- "arrived lethargic ... weight 54.0 kg" and
                        "Discharged ... weight 56.3 kg" -- while `vitals` holds the discharge
                        weight. `let_a_summary_restate_the_visit_it_sums_up` authors that whole
                        summary, and already says it correctly.
Four more quote a weight 0.3 to 0.8 kg from the chart's, and the chart is right in all four.
PT000686's visit 1, EV000071's visit 4 and EV000130's visit 14 each have a note whose vitals line
restates the chart's whole row -- blood pressure, pulse, temperature, respiratory rate, saturation
and, for two of them, the stored height, every one exact -- with the weight as the single figure
adrift, so the line is the chart written out and `let_the_note_weigh_the_body_the_chart_weighed`
brings those three to it. PT000411's visit 7 states no weight in prose at all, so the chart is the
only measurement there is.

And one summary belongs to another infant. PT000388's visit 4 carries PT000454's summary word for
word, down to "now 3 weeks old" and "Weight 2.1 kg", where its own note reads "born at 33 weeks
gestation weighing 1.8 kg, is now 7 weeks old" beside a charted 4.6 kg. The gain of 18 g/kg/day
the summary quotes is the note's and is correct -- 2.8 kg over 49 days against the 3.2 kg average
of the interval -- so the premise and the rate stay and the age and the weight move. Its plan
continues both supplements "until 1 year of age", which a seven-week-old is inside, so the summary
stops starting them "from 2 weeks", an age it has passed. Three records share that template and
this was the last of them still stating another baby's figures.

Left as the summary's own figure, not a stale one:

Because `details` quotes `encounter_summary` verbatim in 5,269 briefs,
`let_a_brief_quote_the_visit_it_cites` has to run after this pass.

Usage:
    python src/sampling/let_the_plan_restate_the_record_it_was_built_from.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# A highlight is assembled as "{drug} {dose:g} {unit} {however the plan phrases the schedule}".
A_HIGHLIGHT = re.compile(r"^(?P<drug>.+?)\s(?P<dose>\d+(?:\.\d+)?)\s(?P<unit>[^\s]+)\s(?P<rest>.+)$")
# What a figure may differ by and still be the same figure, once both are rounded for printing.
THE_SAME_FIGURE = 0.01
# The corpus writes a narrow no-break space between a figure and its unit in note prose, a
# non-breaking hyphen inside a drug's name, and a no-break space inside a four-figure dose.
A_SPACE_OR_A_HYPHEN_BY_ANOTHER_NAME = {" ": " ", "\u00a0": " ", "‑": "-"}
# Where a note may put a separator inside a figure: "10 000 IU" is the dose the order calls 10000.
A_THOUSAND_APART = re.compile(r"(?<=\d)(?=(?:\d{3})+$)")
# The unit a note may write one dose in instead: an adult's gram for a thousand milligrams.
A_LARGER_UNIT = {"mg": ("g", 1000.0), "mcg": ("mg", 1000.0), "\u00b5g": ("mg", 1000.0)}
# What one of each unit is worth in the smallest of its own kind, so a plan writing "2 g" can be
# read against an order holding 2000 mg. A unit with no family of its own -- IU, units, a puff, a
# per-kilogram rate -- stands as its own kind and compares with nothing but itself, which is what
# keeps "Activated charcoal 1 g/kg" from being read as a dose in grams.
A_UNIT_IS_WORTH = {"g": ("mass", 1000.0), "mg": ("mass", 1.0), "mcg": ("mass", 0.001),
                   "\u00b5g": ("mass", 0.001), "L": ("volume", 1000.0), "mL": ("volume", 1.0)}
# What two amounts may differ by and still be the same dose, as a share of the larger. The figures
# being compared have each been through a unit, so the slack is proportional: a thousandth of a
# gram is a tenth of a milligram, and a thousandth of two grams is two.
THE_SAME_AMOUNT_WITHIN = 0.001
# A dose of some other drug between a name and a figure means the figure is not this drug's. A
# rate is not such a dose: "15 mg/kg per dose (approximately 440 mg)" states one drug's own.
A_DOSE_OF_ITS_OWN = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|\u00b5g|mL|L|IU|units?)\b"
    r"(?!\s*(?:/|per\s+)(?:kg|kilogram))", re.I)
# How far a clause may reach between a drug's name and its figure, once nothing competes.
A_CLAUSE_REACHES = 140


class ADoseTheSilentNoteLeaves(NamedTuple):
    """One highlight whose note states neither figure, where the order is the record anyway."""

    mrn: str
    at: int
    drug: str


# Sixteen highlights whose notes never write the dose, so the prose cannot arbitrate. The plan has
# no authority of its own to fall back on -- it is a copy of the record, and in the 292 highlights
# the prose does settle it was never once the figure the note states -- so what is checked here is
# only that the order is a dose the record supports. Each is grouped by what makes it one.
A_DOSE_THE_SILENT_NOTE_LEAVES: Tuple[ADoseTheSilentNoteLeaves, ...] = (
    # The plan wrote the rule where the dose belongs: "enoxaparin 1 mg" is one milligram per
    # kilogram, and the orders hold 68, 71.4 and 71.4 mg, which is 0.97, 0.92 and 0.95 of it.
    ADoseTheSilentNoteLeaves("PT000098", 13, "enoxaparin"),
    ADoseTheSilentNoteLeaves("PT000453", 15, "enoxaparin"),
    ADoseTheSilentNoteLeaves("PT000453", 19, "enoxaparin"),
    # And one order states its own rule in its duration: "5 days (1 mg/kg)" at 70.0 kg is the 70 mg
    # the order holds, not the 80 the plan kept.
    ADoseTheSilentNoteLeaves("PT000043", 14, "enoxaparin"),
    # Fifteen milligrams per kilogram of the body the chart weighs: 3.5, 18.0, 4.9 and 20.9 kg
    # give 50, 270, 70 and 310 mg, which are the four orders. Each plan figure is a different
    # body's -- 120 mg is 24 mg/kg of a 4.9 kg infant, which no paracetamol is written at.
    ADoseTheSilentNoteLeaves("PT000019", 1, "paracetamol"),
    ADoseTheSilentNoteLeaves("PT000305", 8, "paracetamol"),
    ADoseTheSilentNoteLeaves("PT000326", 4, "paracetamol"),
    ADoseTheSilentNoteLeaves("PT001347", 1, "paracetamol"),
    # An adult's whole dose against a paediatric figure the plan computed per kilogram: a gram of
    # paracetamol, and a 500 mL bolus of saline, which is what both of these visits order.
    ADoseTheSilentNoteLeaves("PT001444", 1, "paracetamol"),
    ADoseTheSilentNoteLeaves("PT000782", 1, "sodium chloride 0.9%"),
    ADoseTheSilentNoteLeaves("EV000479", 1, "sodium chloride 0.9%"),
    # Half a milligram intramuscularly is the adult anaphylaxis dose, and the 0.1 mg the plan kept
    # is the intravenous one, which is not the route the order is written for.
    ADoseTheSilentNoteLeaves("PT000782", 1, "adrenaline (epinephrine) 1:1000"),
    # And one more of the same: PT001133's eighty-one-year-old was written at the six-to-twelve-year
    # 0.3 mg until `let_the_adult_record_dose_the_adult_body` put the order on the adult half
    # milligram. The note states "IM adrenaline 0.5 mg (1:1000)", which the arbiter cannot read
    # because the highlight names the drug as "adrenaline (epinephrine) 1:1000" and the note does
    # not spell the parenthesis.
    ADoseTheSilentNoteLeaves("PT001133", 1, "adrenaline (epinephrine) 1:1000"),
    # And three dextrose boluses the same way. `let_the_adult_record_dose_the_adult_body` put these
    # two women in their fifties on the adult 150 mL that PT001095's own first visit already
    # prescribes -- "150 mL of 10 % dextrose IV bolus (0.26 g/kg)" -- but the highlight names the
    # drug "dextrose 10%" where the prose writes "10 % dextrose", so the arbiter cannot read it.
    ADoseTheSilentNoteLeaves("PT001095", 1, "dextrose 10%"),
    ADoseTheSilentNoteLeaves("PT001095", 2, "dextrose 10%"),
    ADoseTheSilentNoteLeaves("PT001207", 1, "dextrose 10%"),
    # 2.4 mg/kg of a severe malaria: 59.6 and 39.3 kg give 143 and 92.4 mg. The 144 the plan holds
    # is the template's figure for a 60 kg body, which only the first of them is.
    ADoseTheSilentNoteLeaves("PT001080", 1, "artesunate"),
    ADoseTheSilentNoteLeaves("EV000199", 13, "artesunate"),
    # The figure the record states at another of its own visits: this patient's visit 3 orders the
    # same 550 mg of amoxicillin/clavulanate for the same 22.1 kg after the same dog bite.
    ADoseTheSilentNoteLeaves("PT000026", 6, "amoxicillin/clavulanate"),
    # Twenty-five milligrams per kilogram twice daily, which 14.1 kg makes 350 mg.
    ADoseTheSilentNoteLeaves("PT001015", 1, "amoxicillin"),
)


class ASummaryPassageSettled(NamedTuple):
    """One passage a planned visit's summary states, and the one its own record holds."""

    mrn: str
    at: int
    was: str
    instead: str


A_SUMMARY_PASSAGE_SETTLED: Tuple[ASummaryPassageSettled, ...] = (
    ASummaryPassageSettled("PT001448", 1, "weight 51.6 kg", "weight 53.0 kg"),
    ASummaryPassageSettled("PT001452", 1, "weight 61.6 kg", "weight 60.1 kg"),
    # Its index is computed from the weight beside it, so it moves onto the 21.4 the note gives.
    # PT001448's index already reads as its own note does, and is left.
    ASummaryPassageSettled("PT001452", 1, "BMI 27.1", "BMI 21.4"),
    # Four summaries quote a weight 0.3 to 0.8 kg from the chart's. Three of their notes restate
    # the chart's whole row -- blood pressure, pulse, temperature, respiratory rate, saturation
    # and, for two, the stored height, all exact -- with the weight the one figure adrift, and
    # `let_the_note_weigh_the_body_the_chart_weighed` brings those three lines to the chart. The
    # fourth states no weight at all, so the chart is the only measurement there is.
    ASummaryPassageSettled("PT000411", 7, "weight 70.0 kg", "weight 69.2 kg"),
    ASummaryPassageSettled("PT000686", 1, "weight 52.3 kg", "weight 52.7 kg"),
    ASummaryPassageSettled("EV000071", 4, "weight 59.2 kg", "weight 58.9 kg"),
    ASummaryPassageSettled("EV000130", 14, "weight 64.2 kg", "weight 64.5 kg"),
    # PT000388's summary is PT000454's, which three records share word for word. Its own note
    # reads "born at 33 weeks gestation weighing 1.8 kg, is now 7 weeks old" and "Weight 4.6 kg
    # (gain 18 g/kg/day)" -- and 18 g/kg/day is right, being 2.8 kg over 49 days against the
    # 3.2 kg average of the interval -- so the premise stays and the age and the weight move onto
    # the figures the note gives. Its plan continues both supplements "until 1 year of age", which
    # a seven-week-old is inside, so the summary stops starting them at an age already passed.
    ASummaryPassageSettled("PT000388", 4, "now 3 weeks old", "now 7 weeks old"),
    ASummaryPassageSettled("PT000388", 4, "Weight 2.1 kg (gain 18 g/kg/day)",
                          "Weight 4.6 kg (gain 18 g/kg/day)"),
    ASummaryPassageSettled("PT000388", 4, "vitamin D and iron from 2 weeks",
                           "vitamin D and iron continued through the first year"),
    # And the same visit calls its own 18 g/kg/day slow, which is inside the band a 33-week
    # preterm's growth is aimed at. `let_a_named_finding_answer_to_its_own_figure` owns the two
    # note blocks that say it; this is the summary's copy of the word.
    ASummaryPassageSettled("PT000388", 4, "with slow weight gain", "with steady weight gain"),
    # PT001435's two summaries name a mother the notes replaced with a neighbour, call a man of
    # thirty-three unusually young for his diagnosis, and hand him a daughter the record does not
    # hold. Both of his notes name the neighbour as the one who reports and who agreed to watch
    # the response, and `let_each_named_record_say_one_thing` has a test on it; the summary is the
    # third copy the correction never reached.
    ASummaryPassageSettled(
        "PT001435", 1,
        "formally diagnosed with early-onset schizophrenia, an unusually young age for the "
        "condition that added to his mother's distress.",
        "formally diagnosed with schizophrenia, which the neighbour who brought him found "
        "distressing."),
    ASummaryPassageSettled(
        "PT001435", 1,
        "Treatment was started, and his mother agreed to closely monitor his daughter's response.",
        "Treatment was started, and his neighbour agreed to closely monitor his response."),
    ASummaryPassageSettled(
        "PT001435", 2, "His mother was anxious about the change",
        "His neighbour was anxious about the change"),
    # One summary sentence on two bodies, and the body it was written for is a toddler's. PT001095
    # is fifty-one and PT001207 fifty-seven; a grandmother of either would be in her late nineties,
    # and both of their own notes already say "a relative" -- "the room where a relative keeps her
    # tablets", "a relative's glibenclamide strip open on the floor", "keeping the relative's
    # tablets locked away". The note's word is the record's.
    ASummaryPassageSettled("PT001095", 1, "her grandmother's glibenclamide tablets",
                           "a relative's glibenclamide tablets"),
    ASummaryPassageSettled("PT001207", 1, "her grandmother's glibenclamide tablets",
                           "a relative's glibenclamide tablets"),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_note_of(event: Dict[str, Any]) -> str:
    """Every passage of a visit's note, joined, with the corpus's narrow spaces widened.

    Args:
        event: The visit whose note is read.

    Returns:
        The note's prose, which is what arbitrates between a plan and an order.
    """
    body = (event.get("note") or {}).get("note") or {}
    written = " ".join(one for one in body.values() if isinstance(one, str))
    for typographic, plain in A_SPACE_OR_A_HYPHEN_BY_ANOTHER_NAME.items():
        written = written.replace(typographic, plain)
    return written


class AnAmount(NamedTuple):
    """One dose as a quantity, so two doses written in different units can be compared.

    `in_the_smallest_unit` is milligrams for a mass and millilitres for a volume. A unit with no
    family of its own keeps its own name as `kind` and its figure unconverted, which leaves it
    comparable with itself and with nothing else.
    """

    kind: str
    in_the_smallest_unit: float

    def is_the_same_dose_as(self, other: "AnAmount") -> bool:
        """Whether `other` is this dose written another way.

        Args:
            other: The amount to compare with.

        Returns:
            `True` if both are the same quantity of the same kind.
        """
        if self.kind != other.kind:
            return False
        largest = max(abs(self.in_the_smallest_unit), abs(other.in_the_smallest_unit))
        return abs(self.in_the_smallest_unit - other.in_the_smallest_unit) <= max(
            THE_SAME_FIGURE, largest * THE_SAME_AMOUNT_WITHIN)


def the_amount_of(dose: float, unit: Optional[str]) -> Optional[AnAmount]:
    """One dose as a quantity in the smallest unit of its own kind.

    Args:
        dose: The figure as written.
        unit: The unit beside it, as the plan or the order spells it.

    Returns:
        The amount, or `None` where no unit was written at all.
    """
    if not unit:
        return None
    kind, worth = A_UNIT_IS_WORTH.get(unit, (unit, 1.0))
    return AnAmount(kind, dose * worth)


def how_a_note_may_write(dose: float, unit: str) -> List[Tuple[str, str]]:
    """Every figure-and-unit spelling of one dose a note may use, as patterns.

    Args:
        dose: The figure the order holds.
        unit: The unit the order holds it in.

    Returns:
        The dose's own spelling, with and without a separator between its thousands, and the
        same dose in the next unit up where there is one.
    """
    def as_written(value: float) -> str:
        whole, _, fraction = f"{value:g}".partition(".")
        grouped = A_THOUSAND_APART.sub(r"[ ,]?", whole)
        return grouped + (rf"\.{fraction}" if fraction else "")

    spellings = [(as_written(dose), unit)]
    larger, per_larger = A_LARGER_UNIT.get(unit, (None, 0.0))
    if larger and dose >= per_larger:
        spellings.append((as_written(dose / per_larger), larger))
    return spellings


def the_note_states(written: str, drug: str, dose: float, unit: str) -> bool:
    """Whether one clause of a note writes this drug at this dose, with nothing between them.

    A clause that reaches past another drug's dose has left the drug it started at, which is how
    "Enoxaparin continued, and ... atorvastatin 80 mg nightly" reads as an enoxaparin of eighty.
    A per-kilogram rate is not another dose: a note states its own arithmetic that way.

    Args:
        written: The note's prose, as `the_note_of` gives it.
        drug: The drug's name as the order and the highlight both spell it.
        dose: The figure to look for.
        unit: The unit the order writes that figure in.

    Returns:
        Whether the note puts that figure and that drug inside one uninterrupted clause.
    """
    name = re.escape(drug)
    for figure, written_unit in how_a_note_may_write(dose, unit):
        beside = re.escape(written_unit)
        either_way = (
            rf"(?:{name}(?P<after>[^.;]{{0,{A_CLAUSE_REACHES}}}?){figure}\s*{beside}"
            rf"|{figure}\s*{beside}(?P<before>[^.;]{{0,{A_CLAUSE_REACHES}}}?){name})")
        for found in re.finditer(either_way, written, re.I):
            between = found.group("after") or found.group("before") or ""
            if not A_DOSE_OF_ITS_OWN.search(between):
                return True
    return False


def a_hand_settles(event: Dict[str, Any], drug: str) -> bool:
    """Whether one visit's drug is rostered as a dose the record supports without its prose.

    Args:
        event: The visit the highlight describes.
        drug: The drug's name as the order and the highlight both spell it.

    Returns:
        Whether `A_DOSE_THE_SILENT_NOTE_LEAVES` holds this visit and this drug.
    """
    metadata = event.get("metadata") or {}
    return any(row.mrn == metadata.get("mrn_no") and row.at == metadata.get("event_index")
               and row.drug.lower() == drug.lower() for row in A_DOSE_THE_SILENT_NOTE_LEAVES)


def the_orders_named(event: Dict[str, Any], drug: str) -> List[Dict[str, Any]]:
    """Every order of one visit for one drug, by the name the highlight spells it with."""
    return [one for one in event.get("medications") or ()
            if str(one.get("drug_name", "")).lower() == drug.lower()]


def the_dose_the_record_holds(event: Dict[str, Any], line: str) -> Optional[str]:
    """One medication highlight rewritten to the dose the visit's own record holds.

    A highlight is left alone unless exactly one order names its drug, that order's dose is a
    different amount from the highlight's once both are read in one unit, and the note states the
    order's figure and not the highlight's. The order's unit is the one the highlight is rewritten
    in, because that is the unit the note writes the dose in too.

    Args:
        event: The visit the highlight describes.
        line: The highlight as the plan holds it.

    Returns:
        The rewritten highlight, or `None` where the record does not settle it.
    """
    found = A_HIGHLIGHT.match(line)
    if not found:
        return None
    same = the_orders_named(event, found.group("drug"))
    doses = [one["dosage"] for one in same if one.get("dosage") is not None]
    if len(doses) != 1:
        return None
    ordered_in = same[0].get("dosage_unit")
    planned, ordered = (the_amount_of(float(found.group("dose")), found.group("unit")),
                        the_amount_of(doses[0], ordered_in))
    if planned is None or ordered is None or planned.is_the_same_dose_as(ordered):
        return None
    written = the_note_of(event)
    if the_note_states(written, found.group("drug"), float(found.group("dose")),
                       found.group("unit")):
        return None
    if not the_note_states(written, found.group("drug"), doses[0], ordered_in) \
            and not a_hand_settles(event, found.group("drug")):
        return None
    return f"{found.group('drug')} {doses[0]:g} {ordered_in} {found.group('rest')}"


def the_highlights_settled(planned: Dict[str, Any], event: Dict[str, Any]) -> int:
    """Restate one planned visit's medication highlights from the orders it describes, in place.

    Args:
        planned: The timeline entry whose highlights are rewritten in place.
        event: The visit it describes.

    Returns:
        How many highlights were restated.
    """
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights") or []
    settled, written = 0, []
    for line in highlights:
        instead = the_dose_the_record_holds(event, line)
        written.append(instead if instead else line)
        settled += instead is not None
    if settled:
        planned["key_highlights"]["medication_highlights"] = written
    return settled


def the_summary_settled(planned: Dict[str, Any], row: ASummaryPassageSettled) -> bool:
    """Write one figure of a planned visit's summary to the one its chart holds, in place.

    Args:
        planned: The timeline entry whose summary is rewritten in place.
        row: The figure as the plan states it and as the chart holds it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the summary does not hold the old figure exactly once.
    """
    written = planned.get("encounter_summary") or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} planned visit {row.at} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    planned["encounter_summary"] = written.replace(row.was, row.instead)
    return True


def every_planned_visit(profiles: List[Dict[str, Any]],
                        chart: Dict[str, Any]) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each planned visit of a cohort beside the visit it describes."""
    for profile in profiles:
        charted = {(one.get("metadata") or {}).get("event_index"): one
                   for one in chart.get(profile["mrn_no"], ())}
        for planned in profile.get("expected_event_timeline") or ():
            event = charted.get(planned.get("event_index"))
            if event is not None:
                yield planned, event


def the_planned_visit_of(profiles: List[Dict[str, Any]], mrn: str, at: int) -> Dict[str, Any]:
    """One profile's planned visit, which the cohort must still hold.

    Raises:
        ValueError: If the cohort no longer plans that visit.
    """
    profile = next((one for one in profiles if one.get("mrn_no") == mrn), None)
    planned = next((one for one in (profile or {}).get("expected_event_timeline") or ()
                    if one.get("event_index") == at), None)
    if planned is None:
        msg = f"No planned visit {at} of {mrn}"
        raise ValueError(msg)
    return planned


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's plan restate the record its own chart serves."""
    profiles_path = DATA_DIR / COHORT_FILES[cohort][0]
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / COHORT_FILES[cohort][1]).read_text(encoding="utf-8"))
    doses = sum(the_highlights_settled(planned, event)
                for planned, event in every_planned_visit(profiles, chart))
    figures = sum(the_summary_settled(the_planned_visit_of(profiles, row.mrn, row.at), row)
                  for row in A_SUMMARY_PASSAGE_SETTLED if the_cohort_of(row.mrn) == cohort)
    if (doses or figures) and not dry_run:
        write(profiles_path, profiles)
    counted = {"a highlight the chart has moved past": doses,
               "a summary figure the chart does not hold": figures}
    return {name: count for name, count in counted.items() if count}


def main() -> None:
    """Let every planned visit restate the record the service serves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
