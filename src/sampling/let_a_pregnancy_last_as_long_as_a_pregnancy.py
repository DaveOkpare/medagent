"""Let a pregnancy last as long as a pregnancy, and no record carry one it has outgrown.

Thirteen records state that the patient is pregnant at visits more than three hundred days apart.
A pregnancy lasts about two hundred and eighty days, so a span wider than that is either two
pregnancies or a header clause stamped onto visits it does not belong to.

Which it is can be decided from the records themselves, because most of them state a gestational
age somewhere: a week count, a fundal height, or an ultrasound. From one such anchor the whole
window follows, and every pregnancy claim outside it is the leak.

Three of the thirteen are two pregnancies and are left alone. PT000061 is five weeks at one visit
and thirteen, twenty-five, thirty and thirty-four weeks across a later run that agrees with itself
to the day. EV000101 is nine weeks twice, four years apart. EV000126 is nine weeks twice, and its
header's breastfeeding is explained by the earlier one. Two more claims are not claims at all:
PT000048's pre-conception counselling visit says in as many words that the dose will be reassessed
"should she become pregnant", and PT000216's reads "is not currently pregnant".

The rest leak, and the leaks are repaired here. The largest is PT000082, which was marked for
deletion in review. Her antenatal visit a fortnight ago measures a fundal height of 24 cm and an
ultrasound at 24 weeks, so that pregnancy began about six months ago; an earlier one is dated by
the threatened miscarriage at nine weeks ten months ago. Between and before those two windows,
six visits across twenty months call her pregnant, one of them fourteen days after a visit that
records she is not. The six lose the clause. A seventh, two months ago, calls her third-trimester
when the same anchor puts her at seventeen weeks, and is corrected rather than cut.

The same record carries a cervical cancer in the prose of four visits. No visit codes it, no visit
treats it, the problem list does not hold it, no conversation discusses it, and the antenatal
visit that would have to manage it does not mention it. It is a template diagnosis rather than a
registered condition, and it comes out of the four passages that recite it.

Three of her conversations discuss the acute pyelonephritis of her fourth visit while citing her
twelfth and thirteenth, which are a dialysis admission for uraemia and an acute kidney injury. The
citation moves to the visit that holds the illness, rather than the topic moving to the visit.

What the repair does not do. It never re-dates a visit, because the dates carry the beds, the
conversations and the bookings. Where a pregnancy clause carries clinical substance -- folic acid
for a woman on carbamazepine, avoiding contact with newborns in a varicella case, choosing
paracetamol over an anti-inflammatory -- the substance is kept and given the reason the record
does support.

Usage:
    python src/sampling/let_a_pregnancy_last_as_long_as_a_pregnancy.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}

# How long a pregnancy runs, which is the widest a single one can span.
A_PREGNANCY_RUNS_FOR_DAYS = 280
IT_CLAIMS_A_PREGNANCY = re.compile(
    r"\b(?:currently pregnant|is pregnant|pregnant (?:woman|teacher|patient|primary|lady|mother)"
    r"|gravid|antenatal (?:visit|follow)|weeks(?:['’]s)? gestation|third trimester"
    r"|second trimester|first trimester)", re.IGNORECASE)
IT_DENIES_A_PREGNANCY = re.compile(r"\bnot (?:currently )?pregnant|should she become pregnant",
                                   re.IGNORECASE)


class AsThePassageReads(NamedTuple):
    """One passage claiming a pregnancy, or a diagnosis, the record does not support."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


# PT000082. The two windows her own record dates are about six months ago to now, and ten months
# ago to shortly after the threatened miscarriage. Six visits outside both lose the clause; the
# seventh is put in the trimester the anchor gives.
AS_THE_PREGNANCY_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("main", "PT000082", 1, "subjective",
                      " She is currently pregnant (gestational age not specified).", ""),
    AsThePassageReads("main", "PT000082", 3, "subjective",
                      "40‑year‑old pregnant teacher, presented",
                      "40‑year‑old teacher, presented"),
    AsThePassageReads("main", "PT000082", 3, "subjective",
                      " She is concerned about the impact on her pregnancy and asks what the "
                      "diagnosis means.",
                      " She asks what the diagnosis means and whether her liver disease puts her "
                      "at greater risk."),
    AsThePassageReads("main", "PT000082", 3, "assessment",
                      " Moderate presentation in an adult pregnant patient;",
                      " Moderate presentation in an adult;"),
    AsThePassageReads("main", "PT000082", 3, "assessment",
                      " at increased risk for varicella‑pneumonia and for severe disease in "
                      "pregnancy.",
                      " at increased risk for varicella‑pneumonia because of her chronic "
                      "liver disease."),
    AsThePassageReads("main", "PT000082", 3, "plan",
                      "given adult pregnancy status)",
                      "in an adult with chronic liver disease)"),
    AsThePassageReads("main", "PT000082", 3, "plan",
                      " Pregnancy counselling: avoid contact with other pregnant women and "
                      "newborns until lesions have fully healed.",
                      " Contact precautions: avoid contact with pregnant women and newborns until "
                      "lesions have fully healed."),
    AsThePassageReads("main", "PT000082", 5, "subjective",
                      " She is currently pregnant and has chronic kidney disease, liver cirrhosis "
                      "secondary to chronic hepatitis B, and cervical cancer under surveillance.",
                      " She has chronic kidney disease and liver cirrhosis secondary to chronic "
                      "hepatitis B."),
    AsThePassageReads("main", "PT000082", 5, "assessment",
                      "\n4. Cervical cancer under oncological follow‑up."
                      "\n5. Ongoing pregnancy, uncomplicated to date.", ""),
    AsThePassageReads("main", "PT000082", 5, "plan",
                      "\n4. Cervical cancer:\n a. Maintain scheduled oncology appointments; "
                      "report any new vaginal bleeding.\n\n5. Pregnancy:\n a. Antenatal care as "
                      "per obstetric protocol; monitor for any obstetric complications.\n b. "
                      "Advise to seek urgent care if she develops abdominal pain, vaginal "
                      "bleeding or decreased fetal movements.\n", ""),
    AsThePassageReads("main", "PT000082", 13, "subjective",
                      "41‑year‑old pregnant primary‑school teacher",
                      "41‑year‑old primary‑school teacher"),
    AsThePassageReads("main", "PT000082", 15, "subjective",
                      " She is currently pregnant and asks about the safety of paracetamol in "
                      "pregnancy.",
                      " She asks whether paracetamol is safe to take with her kidney and liver "
                      "disease."),
    AsThePassageReads("main", "PT000082", 15, "assessment",
                      "moderate presentation in a pregnant woman with chronic kidney disease, "
                      "liver cirrhosis and cervical cancer.",
                      "moderate presentation in a woman with chronic kidney disease and liver "
                      "cirrhosis."),
    AsThePassageReads("main", "PT000082", 15, "plan",
                      "for 3 days (safe in pregnancy).",
                      "for 3 days, which her kidney disease allows where an "
                      "anti‑inflammatory would not."),
    AsThePassageReads("main", "PT000082", 15, "plan",
                      "6. Pregnancy considerations: counselled on the limited duration of "
                      "paracetamol use and reinforced the safety of paracetamol throughout "
                      "pregnancy.",
                      "6. Analgesic counselling: counselled on the limited duration of paracetamol "
                      "use and on avoiding ibuprofen and other anti‑inflammatories because "
                      "of her kidney disease."),
    AsThePassageReads("main", "PT000082", 17, "hospital_course_narrative",
                      "41‑year‑old pregnant woman with chronic hepatitis B",
                      "41‑year‑old woman with chronic hepatitis B"),
    AsThePassageReads("main", "PT000082", 24, "subjective",
                      " She is currently pregnant (gestational age not specified) and is concerned",
                      " She is currently pregnant, at about seventeen weeks, and is concerned"),
    AsThePassageReads("main", "PT000082", 24, "assessment",
                      "3. Pregnancy, third trimester (gestational age not documented), requiring",
                      "3. Pregnancy, second trimester at about seventeen weeks, requiring"),
    # PT000128. Her antenatal visit a fortnight ago measures a fundal height of 24 cm, scans a
    # fetus grown to 24 weeks and books the next review in four weeks "approximately 28 weeks" --
    # three readings that put her at twenty-four weeks today, against one line of its own
    # assessment that says twenty-eight. The assessment moves, and the pregnancy dates to about six
    # months ago, which leaves four earlier visits claiming one before it began.
    AsThePassageReads("main", "PT000128", 10, "assessment",
                      "Normal pregnancy at approximately 28 weeks gestation.",
                      "Normal pregnancy at approximately 24 weeks gestation."),
    AsThePassageReads("main", "PT000128", 2, "subjective",
                      "23‑year‑old pregnant woman, presents complaining",
                      "23‑year‑old woman, presents complaining"),
    AsThePassageReads("main", "PT000128", 3, "subjective",
                      "a 23‑year‑old pregnant woman, presented",
                      "a 23‑year‑old woman, presented"),
    AsThePassageReads("main", "PT000128", 3, "subjective",
                      " She reports no known history of kidney stones and confirms that she is "
                      "currently pregnant, although the exact gestational age was not documented "
                      "at this visit.",
                      " She reports no known history of kidney stones and no previous urinary "
                      "infection."),
    AsThePassageReads("main", "PT000128", 4, "assessment",
                      "2. Pregnancy – currently pregnant (gestational age not documented), "
                      "therefore drug safety and fluid balance are important. 3. Previous urinary "
                      "infection", "2. Previous urinary infection"),
    AsThePassageReads("main", "PT000128", 5, "subjective",
                      "a 23‑year‑old pregnant woman, presents with a 3‑day history",
                      "a 23‑year‑old woman, presents with a 3‑day history"),
    AsThePassageReads("main", "PT000128", 5, "objective",
                      " Fetal movements reported as normal by the patient.", ""),
    AsThePassageReads("main", "PT000128", 5, "plan",
                      "inability to drink, or any concern about fetal movements.",
                      "or inability to drink."),
    AsThePassageReads("main", "PT000128", 5, "plan",
                      " 4. Continue routine antenatal care and attend next scheduled obstetric "
                      "visit.",
                      ""),
    # PT000048. One bare clause four years ago, two hundred and forty days before the earliest
    # conception her stated week counts allow.
    AsThePassageReads("main", "PT000048", 2, "subjective",
                      " She is currently pregnant (gestational age not specified), lives with her "
                      "husband", " She lives with her husband"),
    # PT000141. Her pregnancy is dated by a run of visits five months ago; this one is two years
    # before it. The contraindication advice stays, because tamoxifen is teratogenic whether or not
    # she is pregnant today.
    AsThePassageReads("main", "PT000141", 2, "subjective",
                      " She is currently pregnant and wishes to know any impact on her treatment.",
                      " She wishes to know any impact on her treatment."),
    AsThePassageReads("main", "PT000141", 2, "assessment",
                      " Background of chronic kidney disease, chronic post‑stroke care and "
                      "albinism, current pregnancy.",
                      " Background of chronic kidney disease, chronic post‑stroke care and "
                      "albinism."),
    AsThePassageReads("main", "PT000141", 2, "plan",
                      "4. Pregnancy: reassure that tamoxifen is contraindicated in pregnancy; "
                      "discuss plan to pause tamoxifen until postpartum and coordinate with "
                      "obstetric team.",
                      "4. Contraception: tamoxifen is teratogenic, so reliable contraception is "
                      "advised for as long as she takes it, and the drug would be paused before "
                      "any planned pregnancy."),
    # PT000230. Seven weeks seven weeks ago dates the pregnancy to about three months ago. These
    # two visits are sixteen and ten months ago. The folic acid stays: it is advised for any woman
    # of childbearing age taking carbamazepine.
    AsThePassageReads("main", "PT000230", 1, "subjective",
                      " She is currently pregnant (gestational age not specified) and expresses "
                      "concern about the effect of her medication on the fetus and the safety of "
                      "travelling to the clinic.",
                      " She expresses concern about the effect of her medication and about the "
                      "safety of travelling to the clinic."),
    AsThePassageReads("main", "PT000230", 1, "objective",
                      " Pregnancy: uterus consistent with gestation, no abdominal tenderness.",
                      " Abdomen: soft, no tenderness."),
    AsThePassageReads("main", "PT000230", 1, "assessment",
                      "but continued vigilance is required given pregnancy.",
                      "but continued vigilance is required."),
    AsThePassageReads("main", "PT000230", 1, "assessment",
                      "3. Pregnancy – first‑trimester status unknown; carbamazepine "
                      "carries a known teratogenic risk (neural tube defects) but benefits "
                      "outweigh risks given seizure control. 4. Differential diagnosis",
                      "3. Differential diagnosis"),
    AsThePassageReads("main", "PT000230", 1, "plan",
                      "Discuss folic acid supplementation (5 mg daily) to mitigate "
                      "neural‑tube defect risk. Counsel regarding potential teratogenicity "
                      "and the importance of adherence.",
                      "Discuss folic acid supplementation (5 mg daily), which is advised for "
                      "any woman of childbearing age taking carbamazepine. Counsel regarding "
                      "potential teratogenicity and the importance of adherence."),
    AsThePassageReads("main", "PT000230", 1, "plan",
                      "\n- Coordinate care with obstetrics for ongoing pregnancy monitoring.", ""),
    AsThePassageReads("main", "PT000230", 2, "post_discharge_plan",
                      "6. Antenatal follow‑up as scheduled; monitor for any obstetric "
                      "complications. \n",
                      "6. Review contraception and pre‑conception counselling at the next "
                      "clinic visit. \n"),
    # PT000501. Eight weeks six months ago dates the pregnancy to about eight months ago; this
    # visit is eleven months ago.
    AsThePassageReads("main", "PT000501", 5, "subjective",
                      " She is currently pregnant and is concerned about the effect of her illness "
                      "and medications on the baby.",
                      " She is concerned about the effect of her illness and medications on her "
                      "kidneys."),
    AsThePassageReads("main", "PT000501", 5, "assessment",
                      "Nephrotic syndrome, moderate severity, in a pregnant adult.",
                      "Nephrotic syndrome, moderate severity, in an adult."),
    AsThePassageReads("main", "PT000501", 5, "assessment",
                      " Pregnancy adds increased risk of thrombosis and maternal‑fetal "
                      "complications; steroid therapy is being continued with close monitoring.",
                      " Nephrotic syndrome itself carries an increased risk of thrombosis; steroid "
                      "therapy is being continued with close monitoring."),
    AsThePassageReads("main", "PT000501", 5, "plan",
                      "encourage adequate protein intake within pregnancy guidelines, avoid NSAIDs",
                      "encourage adequate protein intake, avoid NSAIDs"),
    # PT000449. Ten weeks twenty months ago and twenty-four weeks a fortnight ago date two
    # pregnancies. Her first visit falls before the earlier conception and presents a lactational
    # mastitis, which belongs to a delivery rather than to a pregnancy; the twelfth falls between
    # the two windows.
    AsThePassageReads("main", "PT000449", 1, "subjective",
                      "a 31‑year‑old pregnant woman, reports",
                      "a 31‑year‑old woman who is breastfeeding, reports"),
    AsThePassageReads("main", "PT000449", 1, "assessment",
                      " Type 2 diabetes mellitus in pregnancy – currently stable, no new "
                      "glucose‑related complaints, routine antenatal care ongoing.",
                      " Type 2 diabetes mellitus – currently stable, no new "
                      "glucose‑related complaints."),
    AsThePassageReads("main", "PT000449", 12, "subjective",
                      "a 33‑year‑old pregnant woman with known type 2 diabetes mellitus",
                      "a 33‑year‑old woman with known type 2 diabetes mellitus"),
    AsThePassageReads("main", "PT000449", 12, "subjective",
                      " She is aware of her pregnancy and wishes to protect the fetus while "
                      "treating the current problem.",
                      " She wishes to keep the treatment as simple as her diabetes allows."),
    AsThePassageReads("main", "PT000449", 12, "assessment",
                      "consistent with an uncomplicated urinary tract infection in a pregnant "
                      "diabetic patient;",
                      "consistent with an uncomplicated urinary tract infection in a diabetic "
                      "patient;"),
    AsThePassageReads("main", "PT000449", 12, "plan",
                      " Given her pregnancy and diabetes, she will continue routine antenatal "
                      "monitoring and glycaemic control, and we will review her blood glucose logs "
                      "at the next visit.",
                      " Given her diabetes, she will continue glycaemic monitoring, and we will "
                      "review her blood glucose logs at the next visit."),
    # EV000022. Twenty-four weeks a fortnight ago dates the pregnancy to six months ago; this visit
    # is thirteen months ago.
    AsThePassageReads("eval", "EV000022", 2, "subjective", " She is currently pregnant.", ""),
    AsThePassageReads("eval", "EV000022", 2, "assessment",
                      " Pregnancy does not contraindicate antivenom therapy.", ""),
    AsThePassageReads("eval", "EV000022", 2, "plan",
                      "\n9. Pregnancy considerations – continue routine antenatal care; "
                      "inform obstetric team of antivenom administration.", ""),
    # EV000023. Eight weeks' gestation is coded at her first visit, nearly two years ago, and the
    # header calls her pregnant now. The three visits in between would make a third pregnancy
    # inside the same stretch, which the two dated ones leave no room for.
    AsThePassageReads("eval", "EV000023", 7, "subjective",
                      "18‑year‑old pregnant woman, presents for her scheduled HIV "
                      "follow‑up.",
                      "18‑year‑old woman, presents for her scheduled HIV "
                      "follow‑up."),
    AsThePassageReads("eval", "EV000023", 7, "subjective",
                      " No new diabetes‑related symptoms and no pregnancy concerns were "
                      "voiced.", " No new diabetes‑related symptoms were voiced."),
    AsThePassageReads("eval", "EV000023", 7, "assessment",
                      " 4. Ongoing pregnancy, uncomplicated to date.", ""),
    AsThePassageReads("eval", "EV000023", 7, "plan",
                      "monitor fasting glucose as per standard antenatal protocol.",
                      "monitor fasting glucose as per standard protocol."),
    AsThePassageReads("eval", "EV000023", 8, "subjective",
                      " She reports that she is currently pregnant and had been using a "
                      "traditional herbal poultice on the rash, but stopped it this morning as "
                      "instructed.",
                      " She reports that she had been using a traditional herbal poultice on the "
                      "rash, but stopped it this morning as instructed."),
    AsThePassageReads("eval", "EV000023", 8, "assessment",
                      " Pregnancy – ongoing, no gestational age documented;", ""),
    AsThePassageReads("eval", "EV000023", 8, "assessment",
                      " prescribed medications are considered safe in pregnancy.",
                      " prescribed medications are well tolerated at this dose."),
    AsThePassageReads("eval", "EV000023", 8, "plan",
                      " Fasting glucose to be checked at next antenatal visit.",
                      " Fasting glucose to be checked at the next clinic visit."),
    AsThePassageReads("eval", "EV000023", 9, "subjective",
                      " She is currently pregnant and drinks a small amount of traditional herbal "
                      "tea daily, but has not taken any herbal remedy for this headache.",
                      " She drinks a small amount of traditional herbal tea daily, but has not "
                      "taken any herbal remedy for this headache."),
    AsThePassageReads("eval", "EV000023", 9, "assessment",
                      " Pregnancy noted – ibuprofen is acceptable in the first trimester but "
                      "should be avoided after.", ""),
    # EV000046. Twenty weeks three years ago dates that pregnancy to about forty-one months ago;
    # this visit is forty-two months ago, before it could have begun.
    AsThePassageReads("eval", "EV000046", 1, "subjective",
                      "an 18‑year‑old pregnant woman with known HIV infection",
                      "an 18‑year‑old woman with known HIV infection"),
    AsThePassageReads("eval", "EV000046", 1, "assessment",
                      " Pregnancy is ongoing, which influences drug selection and monitoring.", ""),
    AsThePassageReads("eval", "EV000046", 1, "plan",
                      "to monitor the effects of carbamazepine and the pregnancy, including",
                      "to monitor the effects of carbamazepine, including"),
)

# PT000082's prose carries a cervical cancer no code, no list, no plan and no conversation holds.
AS_THE_DIAGNOSIS_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("main", "PT000082", 1, "assessment",
                      "chronic hepatitis B, cervical cancer) remain stable",
                      "chronic hepatitis B) remain stable"),
    AsThePassageReads("main", "PT000082", 1, "plan",
                      "hepatitis B and cervical cancer as per existing plans",
                      "hepatitis B as per existing plans"),
    AsThePassageReads("main", "PT000082", 22, "assessment",
                      "pregnant woman with chronic kidney disease, liver cirrhosis and cervical "
                      "cancer.",
                      "pregnant woman with chronic kidney disease and liver cirrhosis."),
    AsThePassageReads("main", "PT000082", 22, "daily_notes",
                      "appointments for obstetric care and oncology.",
                      "appointments for obstetric care."),
)


class AsTheCitationReads(NamedTuple):
    """One conversation citing a visit that does not hold the illness it discusses.

    A look-back is graded by the visit it asks after, so where the citation moves to a milder
    visit the grading moves with it. A conversation graded by today's presentation instead keeps
    its own severity, and `severity` is `None` for those.
    """

    cohort: str
    mrn: str
    session: str
    segment: str
    was: Tuple[int, ...]
    instead: Tuple[int, ...]
    severity: Optional[str] = None


AS_THE_CITATION_READS: Tuple[AsTheCitationReads, ...] = (
    AsTheCitationReads("main", "PT000082", "S-013", "SEG-02", (12,), (4,), "Moderate"),
    # A care plan has to stand on a review recent enough to plan from, and the pyelonephritis is
    # fourteen months old, so the acute kidney injury five months later is kept beside it.
    AsTheCitationReads("main", "PT000082", "S-020", "SEG-03", (12, 13), (4, 13)),
    AsTheCitationReads("main", "PT000082", "S-025", "SEG-02", (12,), (4,)),
)


def the_days_a_record_claims_a_pregnancy_over(
        encounters: Sequence[Dict[str, Any]]) -> Optional[float]:
    """How many days separate the first and last visit of a record claiming a pregnancy.

    A visit that denies one is not counted, because a pre-conception or a "not pregnant" line is
    the chart working properly.

    Args:
        encounters: The patient's visits.

    Returns:
        The span in days, or `None` where fewer than two visits claim one.
    """
    claimed = []
    for encounter in encounters:
        said = json.dumps(encounter.get("note"), ensure_ascii=False)
        if IT_CLAIMS_A_PREGNANCY.search(said) and not IT_DENIES_A_PREGNANCY.search(said):
            claimed.append(_when(encounter))
    return max(claimed) - min(claimed) if len(claimed) > 1 else None


def _when(encounter: Dict[str, Any]) -> float:
    """How many days ago a visit happened, as a positive number."""
    return abs(days_ago(str((encounter.get("metadata") or {}).get("date_offset") or "")) or 0.0)


def the_passage_settled(encounters: Sequence[Dict[str, Any]],
                        row: AsThePassageReads) -> Optional[bool]:
    """Retype one passage so it claims only what the record supports, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The passage, and how it should read.

    Returns:
        `True` where it was retyped, `None` where it already reads that way, `False` where the
        record holds neither reading.
    """
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = ((visit or {}).get("note") or {}).get("note") or {}
    written = str(body.get(row.field) or "")
    if row.instead and row.instead in written:
        return None
    found = written.count(row.was)
    if found == 1:
        body[row.field] = written.replace(row.was, row.instead)
        return True
    if found > 1:
        return False
    # A deletion leaves nothing to recognise, so an absent anchor means it already ran. A
    # replacement would have left its own reading behind, so an absent anchor means a miss.
    return None if not row.instead else False


def the_citation_settled(record: Dict[str, Any], row: AsTheCitationReads) -> Optional[bool]:
    """Point one conversation at the visit that holds the illness it discusses, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The conversation, and the visits it should cite.

    Returns:
        `True` where it was re-pointed, `None` where it already cites them, `False` where the
        record holds no such conversation.
    """
    for session in record.get("sessions") or ():
        if str(session.get("session_id")) != row.session:
            continue
        for segment in session.get("segments") or ():
            if str(segment.get("segment_id")) != row.segment:
                continue
            cited = tuple(segment.get("linked_emr_event_indices") or ())
            if cited == row.instead and (row.severity is None
                                         or segment.get("severity") == row.severity):
                return None
            if cited != row.was and cited != row.instead:
                return False
            segment["linked_emr_event_indices"] = list(row.instead)
            if row.severity is not None:
                segment["severity"] = row.severity
            return True
    return False


def the_records_claiming_too_long_a_pregnancy(
        patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Every record claiming one pregnancy over a span no pregnancy covers.

    A record holding two dated pregnancies claims a wide span legitimately, so the span alone does
    not decide it; this reports the population the repair was measured against.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        One row per record, as the record number and the span in days.
    """
    return [(str(patient["mrn_no"]), span)
            for patient in patients
            for span in [the_days_a_record_claims_a_pregnancy_over(
                emr.get(str(patient["mrn_no"])) or [])]
            if span is not None and span > A_PREGNANCY_RUNS_FOR_DAYS]


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's pregnancies, diagnoses and citations."""
    _, emr_file = COHORT_FILES[cohort]
    emr_path, seeds_path = DATA_DIR / emr_file, DATA_DIR / SEED_FILES[cohort]
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for reason, rows in (("a pregnancy the calendar does not allow", AS_THE_PREGNANCY_READS),
                         ("a diagnosis nothing but the prose holds", AS_THE_DIAGNOSIS_READS)):
        for row in rows:
            if row.cohort != cohort:
                continue
            settled = the_passage_settled(emr.get(row.mrn) or [], row)
            if settled is None:
                continue
            key = reason if settled else "PASSAGES NOT FOUND"
            counted[key] = counted.get(key, 0) + 1
    for citation in AS_THE_CITATION_READS:
        if citation.cohort != cohort:
            continue
        settled = the_citation_settled(seeds.get(citation.mrn) or {}, citation)
        if settled is None:
            continue
        key = "a citation moved to the visit that holds its illness" if settled \
            else "CITATIONS NOT FOUND"
        counted[key] = counted.get(key, 0) + 1
    if counted and not dry_run:
        write(emr_path, emr)
        write(seeds_path, seeds)
    return counted


def main() -> None:
    """Let a pregnancy last as long as a pregnancy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
