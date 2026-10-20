"""
What the two passes that move an illness to a patient of its own both need.

Moving an encounter from one record to another is the same work whichever pass does it: the new
patient needs a body on the growth curve rather than the one they inherited, the conversation
needs to be their current one and therefore to happen today, a segment that presented an illness
when it happened cannot present it from today, and the pronouns have to follow the person. Both
`let_each_catastrophe_belong_to_one_life` and `let_no_patient_carry_more_than_two_catastrophes`
read these from here so that there is one answer to each of them.
"""

from typing import Tuple

from data.clinical_reference import MEDIAN_WEIGHT_BY_AGE

# Sex-averaged WHO median length and height in centimetres by age in years, to go with the median
# weight the corpus already holds. A new patient inherits their town and their country from the
# record the illness is leaving, but never that patient's body: a seven-year-old boy who inherited
# a thirteen-year-old girl's 171.5 cm would be the fault these passes exist to remove.
MEDIAN_HEIGHT_BY_AGE: Tuple[Tuple[float, float], ...] = (
    (0.0, 49.9), (0.25, 61.4), (0.5, 67.0), (1.0, 75.0), (1.5, 82.0), (2.0, 87.0), (3.0, 96.0),
    (4.0, 103.0), (5.0, 110.0), (6.0, 116.0), (7.0, 122.0), (8.0, 128.0), (9.0, 133.0),
    (10.0, 138.0), (11.0, 144.0), (12.0, 150.0), (13.0, 157.0), (14.0, 163.0), (15.0, 167.0),
    (16.0, 170.0), (17.0, 171.0), (18.0, 171.5),
)
A_CHILD_IS_UNDER = 18.0
# Where a grown-up's build is not on a curve, it is the middle of the adult range this corpus uses.
AN_ADULT_IS_ABOUT = {"M": (168.0, 64.0), "F": (160.0, 58.0)}

# A new patient has one session, so it is their current one, and a current conversation is
# happening today. Everything it cites is in the past, which is what makes every segment in it a
# conversation about a record rather than a presentation of something new.
TODAY = "-0 days"
NEW_SESSION_ID = "S-001"
SEGMENT_ID = "SEG-{position:02d}"
# A segment that presented an illness when it happened cannot present it from today, because the
# record already holds it: it becomes the walkthrough of that visit the corpus has a type for.
AS_IT_READS_FROM_TODAY = {
    "discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it meant, "
                       "what the plan was)",
    "expected_outcome": "EMR_DETAIL_CLARIFIED",
    "triage_category": "routine",
}
A_PRESENTATION = ("New Case Presentation", "New Presentation")

# Where a moved encounter belongs to a patient of the other sex, the pronouns follow.
AS_THE_PRONOUNS_FOLLOW = {
    ("F", "M"): ((r"\bShe\b", "He"), (r"\bshe\b", "he"), (r"\bHer\b", "His"),
                 (r"\bher\b", "his"), (r"\bhers\b", "his"), (r"\bherself\b", "himself")),
    ("M", "F"): ((r"\bHe\b", "She"), (r"\bhe\b", "she"), (r"\bHis\b", "Her"),
                 (r"\bhis\b", "her"), (r"\bhim\b", "her"), (r"\bhimself\b", "herself")),
}


def _on_the_curve(age: float, table: Tuple[Tuple[float, float], ...]) -> float:
    """The median measurement for one age, interpolated between the table's points.

    Args:
        age: The age in years.
        table: Age and median pairs, in order.

    Returns:
        The median.
    """
    if age <= table[0][0]:
        return table[0][1]
    for (lower, at_lower), (upper, at_upper) in zip(table, table[1:]):
        if age <= upper:
            share = (age - lower) / (upper - lower)
            return at_lower + share * (at_upper - at_lower)
    return table[-1][1]


def the_build_for(age: float, sex: str) -> Tuple[float, float]:
    """The height and weight a new patient of this age and sex is given.

    Args:
        age: Their age in years.
        sex: `M` or `F`.

    Returns:
        (height in centimetres, weight in kilograms), each to one decimal.
    """
    if age < A_CHILD_IS_UNDER:
        return (round(_on_the_curve(age, MEDIAN_HEIGHT_BY_AGE), 1),
                round(_on_the_curve(age, MEDIAN_WEIGHT_BY_AGE), 1))
    height, weight = AN_ADULT_IS_ABOUT.get(str(sex).upper()[:1], AN_ADULT_IS_ABOUT["F"])
    return height, weight
