"""A drug level measures the drug prescribed.

Covers `let_a_drug_level_measure_the_drug_prescribed`: eleven serum levels in three records that
measured a drug the record never prescribed, the eighteen sentences around them, and the toxicity
coded for the wrong drug.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_drug_level_measure_the_drug_prescribed import (
    AS_THE_PANEL_SHOULD_READ,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_TOXICITY_SHOULD_READ,
    A_HISTORY_RECITAL_NAMING_IT,
    A_LEVETIRACETAM_RANGE,
    A_LEVETIRACETAM_TOXICITY,
    A_TOXICITY_CODED_FOR_THE_WRONG_DRUG,
    BRIEFS_QUOTING_IT,
    HOME_LISTS_NAMING_A_DRUG_THE_RECORD_REFUSES,
    OF_THOSE_MEASURING_CARBAMAZEPINE,
    OF_THOSE_MEASURING_PHENOBARBITAL,
    AS_THE_INDICATION_SHOULD_READ,
    AS_THE_METRIC_SHOULD_GO,
    AN_ADHERENCE_CHECK_ON_A_HOME_DRUG,
    INDICATIONS_NAMING_A_DRUG_NO_VISIT_GIVES,
    INDICATIONS_THEIR_OWN_TENSE_ACQUITS,
    OF_THOSE_REAL,
    PANELS_MEASURING_A_DRUG_NOBODY_PRESCRIBED,
    PANELS_MONITORING_A_NAMED_DRUG_ONCE_SETTLED,
    PANELS_ON_THE_ROSTER,
    PANELS_THE_VISIT_ITSELF_DENIES,
    RECORDS_THE_PASS_TOUCHES,
    PASSAGES_ARGUING_FROM_THEM,
    POISONING_BY_THE_OTHER_ANTIEPILEPTICS,
    RECORDS_THEY_SIT_IN,
    SENTENCES_RAISING_THE_DRUG_CONDITIONALLY,
    the_summary_of,
    the_visit_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}
# The drugs whose serum level this corpus monitors.
A_MONITORED_DRUG = ("phenobarbital", "phenobarbitone", "phenytoin", "carbamazepine", "valproic",
                    "valproate", "levetiracetam", "lithium", "digoxin", "theophylline",
                    "vancomycin", "gentamicin", "amikacin", "ciclosporin", "cyclosporine",
                    "tacrolimus", "warfarin", "methotrexate", "amiodarone", "clozapine")
# A sentence that raises a drug without claiming the patient took it.
A_CONTINGENCY = re.compile(r"\b(consider|if needed|if required|would be considered|have .{0,30}ready|"
                           r"if seizures persist|if refractory|second‑line|second-line)\b", re.I)


def the_cohorts():
    """Every cohort as its patients by number and its charts."""
    for cohort, (patient_file, chart_file) in COHORT_FILES.items():
        patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        yield (cohort,
               {patient["mrn_no"]: patient for patient in patients},
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_monitoring_panels():
    """Each serum level naming a monitored drug, with what the record prescribes."""
    for cohort, _, charts in the_cohorts():
        for mrn, events in charts.items():
            visits = events if isinstance(events, list) else []
            ordered = " ".join(str(drug.get("drug_name") or "").lower()
                               for visit in visits for drug in visit.get("medications") or [])
            for visit in visits:
                index = (visit.get("metadata") or {}).get("event_index")
                for panel in visit.get("lab_results") or []:
                    named = (str(panel.get("panel_name") or "") + " " +
                             " ".join(str(metric.get("name") or "")
                                      for metric in panel.get("metrics") or [])).lower()
                    for drug in A_MONITORED_DRUG:
                        if drug in named:
                            yield cohort, mrn, index, drug, ordered


def test_the_rosters_hold_what_was_measured():
    """The rosters are the counts the docstring reports, across three records."""
    assert len(AS_THE_PANEL_SHOULD_READ) == PANELS_ON_THE_ROSTER
    assert (PANELS_MEASURING_A_DRUG_NOBODY_PRESCRIBED + OF_THOSE_REAL - 1 == PANELS_ON_THE_ROSTER)
    assert len({row.mrn for row in AS_THE_PANEL_SHOULD_READ}) == RECORDS_THEY_SIT_IN
    assert len(AS_THE_INDICATION_SHOULD_READ) == INDICATIONS_NAMING_A_DRUG_NO_VISIT_GIVES + 2
    assert len(AS_THE_METRIC_SHOULD_GO) == 1
    touched = ({row.mrn for row in AS_THE_PANEL_SHOULD_READ}
               | {row.mrn for row in AS_THE_PASSAGE_SHOULD_READ}
               | {row.mrn for row in AS_THE_INDICATION_SHOULD_READ}
               | {row.mrn for row in AS_THE_METRIC_SHOULD_GO}
               | {row.mrn for row in AS_THE_TOXICITY_SHOULD_READ})
    assert len(touched) == RECORDS_THE_PASS_TOUCHES
    assert (len(AS_THE_PASSAGE_SHOULD_READ)
            == PASSAGES_ARGUING_FROM_THEM + A_HISTORY_RECITAL_NAMING_IT
            + HOME_LISTS_NAMING_A_DRUG_THE_RECORD_REFUSES)
    assert len(AS_THE_TOXICITY_SHOULD_READ) == A_TOXICITY_CODED_FOR_THE_WRONG_DRUG
    assert (OF_THOSE_MEASURING_CARBAMAZEPINE + OF_THOSE_MEASURING_PHENOBARBITAL
            == PANELS_MEASURING_A_DRUG_NOBODY_PRESCRIBED)


def test_no_level_measures_a_drug_the_record_never_prescribes():
    """Every monitored drug is one the patient's own record orders somewhere."""
    astray = [(mrn, index, drug) for _, mrn, index, drug, ordered in the_monitoring_panels()
              if drug not in ordered
              and not (drug == "valproic" and "valproate" in ordered)
              and not (drug == "valproate" and "valproic" in ordered)]
    assert astray == []


def test_the_population_of_monitoring_panels_is_unchanged():
    """The census the claim was measured against still holds the same panels."""
    assert len(list(the_monitoring_panels())) == PANELS_MONITORING_A_NAMED_DRUG_ONCE_SETTLED


def test_every_repaired_level_reads_levetiracetam_in_its_own_range():
    """Each panel on the roster measures levetiracetam against levetiracetam's range."""
    for cohort, _, charts in the_cohorts():
        for row in AS_THE_PANEL_SHOULD_READ:
            if row.cohort != cohort:
                continue
            visit = the_visit_of(charts[row.mrn], row.mrn, row.index)
            panels = [panel for panel in visit.get("lab_results") or []
                      if any("evetiracetam" in str(metric.get("name"))
                             for metric in panel.get("metrics") or [])]
            assert len(panels) == 1, f"{row.mrn} E{row.index}"
            metric = panels[0]["metrics"][0]
            assert metric["observed_value"] == f"{row.value} {row.unit}"
            assert metric["reference_range"] == f"{A_LEVETIRACETAM_RANGE} {row.unit}"
            assert metric["is_abnormal"] is row.low


def test_the_one_level_a_breakthrough_seizure_was_argued_from_is_below_range():
    """Exactly one of the eleven is low, and it is the visit whose seizure was argued from it."""
    low = [row for row in AS_THE_PANEL_SHOULD_READ if row.low]
    assert [(row.mrn, row.index) for row in low] == [("PT000297", 19)]
    assert float(low[0].value) < float(A_LEVETIRACETAM_RANGE.split("-")[0])


def test_every_repaired_passage_reads_the_new_way():
    """Each sentence on the roster holds its replacement."""
    for cohort, _, charts in the_cohorts():
        for row in AS_THE_PASSAGE_SHOULD_READ:
            if row.cohort != cohort:
                continue
            note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
            assert row.instead in str(note.get(row.field) or ""), f"{row.mrn} E{row.index} {row.field}"


def test_the_toxicity_is_coded_for_the_drug_its_own_note_names():
    """The coded diagnosis, the summary and the highlight all say levetiracetam."""
    for cohort, patients, charts in the_cohorts():
        for row in AS_THE_TOXICITY_SHOULD_READ:
            if row.cohort != cohort:
                continue
            visit = the_visit_of(charts[row.mrn], row.mrn, row.index)
            names = [str(diagnosis.get("name")) for diagnosis in (visit.get("metadata") or {}).get("diagnoses") or []]
            assert A_LEVETIRACETAM_TOXICITY in names, row.mrn
            assert row.was_name not in names, row.mrn
            codes = [str(diagnosis.get("icd10_code")) for diagnosis in (visit.get("metadata") or {}).get("diagnoses") or []]
            assert POISONING_BY_THE_OTHER_ANTIEPILEPTICS in codes, row.mrn
            assert row.was_code not in codes, row.mrn
            entry = the_summary_of(patients[row.mrn], row.index)
            assert row.instead_summary in str(entry.get("encounter_summary") or ""), row.mrn
            highlights = (entry.get("key_highlights") or {}).get("diagnosis_highlights") or []
            assert A_LEVETIRACETAM_TOXICITY in highlights, row.mrn


def test_the_toxicity_agrees_with_its_own_discharge_summary():
    """The note said levetiracetam all along, in three fields, which is why the code answers to it."""
    charts = json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))
    row = AS_THE_TOXICITY_SHOULD_READ[0]
    note = ((the_visit_of(charts[row.mrn], row.mrn, row.index).get("note") or {}).get("note")) or {}
    for field in ("admission_diagnosis", "discharge_diagnosis"):
        assert "Levetiracetam toxicity" in str(note.get(field) or ""), field
    assert "levetiracetam was reduced" in str(note.get("hospital_course_narrative") or "")


def test_the_brief_quoting_the_toxicity_followed_it():
    """The brief that quoted the old summary quotes the repaired one."""
    patients = {patient["mrn_no"]: patient
                for patient in json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))
    row = AS_THE_TOXICITY_SHOULD_READ[0]
    written = str(the_summary_of(patients[row.mrn], row.index).get("encounter_summary") or "")
    quoting = [segment for session in seeds[row.mrn].get("sessions") or []
               for segment in session.get("segments") or []
               if written in str(segment.get("details") or "")]
    assert len(quoting) == BRIEFS_QUOTING_IT


def test_no_brief_of_that_record_still_names_the_other_drug():
    """Nor does any other brief of hers mention the drug she was never on."""
    seeds = json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8"))
    row = AS_THE_TOXICITY_SHOULD_READ[0]
    for session in seeds[row.mrn].get("sessions") or []:
        for segment in session.get("segments") or []:
            assert "arbamazep" not in str(segment.get("details") or ""), session["session_id"]


def test_a_contingency_is_left_alone():
    """A sentence that raises a drug conditionally is not a claim that anybody took it."""
    counted = 0
    for _, _, charts in the_cohorts():
        for events in charts.values():
            for visit in events if isinstance(events, list) else []:
                ordered = " ".join(str(drug.get("drug_name") or "").lower()
                                   for drug in visit.get("medications") or [])
                for written in (((visit.get("note") or {}).get("note")) or {}).values():
                    if not isinstance(written, str):
                        continue
                    for sentence in re.split(r"(?<=[.;])\s+", written):
                        if "phenobarb" in sentence.lower() and "phenobarb" not in ordered:
                            counted += 1 if A_CONTINGENCY.search(sentence) else 0
    assert counted >= SENTENCES_RAISING_THE_DRUG_CONDITIONALLY


def test_no_panel_measures_a_drug_its_own_visit_does_not_give():
    """A level must measure a drug the visit prescribes, or be the adherence check that explains it."""
    astray = []
    for _, _, charts in the_cohorts():
        for mrn, events in charts.items():
            for visit in events if isinstance(events, list) else []:
                index = (visit.get("metadata") or {}).get("event_index")
                here = " ".join(str(drug.get("drug_name") or "").lower()
                                for drug in visit.get("medications") or [])
                for panel in visit.get("lab_results") or []:
                    named = (str(panel.get("panel_name") or "") + " " +
                             " ".join(str(metric.get("name") or "")
                                      for metric in panel.get("metrics") or [])).lower()
                    for drug in A_MONITORED_DRUG:
                        if drug in named and drug not in here:
                            astray.append((mrn, index, drug, str(panel.get("indication"))))
    # What is left is the one adherence check, whose own indication says what it is for.
    assert len(astray) == AN_ADHERENCE_CHECK_ON_A_HOME_DRUG, astray
    assert "non\u2011adherence" in astray[0][3] or "non-adherence" in astray[0][3]
    assert len(astray) + OF_THOSE_REAL == PANELS_THE_VISIT_ITSELF_DENIES


def test_an_indication_its_own_tense_acquits_is_left_alone():
    """"Prior to methotrexate" and "after her years on lithium" are correct as they stand."""
    counted = 0
    for _, _, charts in the_cohorts():
        for events in charts.values():
            for visit in events if isinstance(events, list) else []:
                here = " ".join(str(drug.get("drug_name") or "").lower()
                                for drug in visit.get("medications") or [])
                for panel in visit.get("lab_results") or []:
                    indication = str(panel.get("indication") or "")
                    for drug in ("methotrexate", "lithium"):
                        if drug in indication.lower() and drug not in here:
                            counted += 1 if re.search(r"prior to|after her years", indication, re.I) else 0
    assert counted == INDICATIONS_THEIR_OWN_TENSE_ACQUITS


def test_every_repaired_indication_reads_the_new_way():
    """Each panel indication on the roster names a drug the visit gives, or past exposure."""
    for cohort, _, charts in the_cohorts():
        for row in AS_THE_INDICATION_SHOULD_READ:
            if row.cohort != cohort:
                continue
            from sampling.let_a_drug_level_measure_the_drug_prescribed import the_panel_named
            panel = the_panel_named(charts[row.mrn], row.mrn, row.index, row.panel)
            assert row.instead in str(panel.get("indication") or ""), f"{row.mrn} E{row.index}"


def test_the_lithium_result_is_out_of_the_panel_that_held_it():
    """Her metabolic panel no longer reports a lithium level, and still reports the rest."""
    from sampling.let_a_drug_level_measure_the_drug_prescribed import the_panel_named
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    row = AS_THE_METRIC_SHOULD_GO[0]
    panel = the_panel_named(charts[row.mrn], row.mrn, row.index, row.panel)
    names = [str(metric.get("name")) for metric in panel["metrics"]]
    assert row.metric not in names
    assert "Serum creatinine" in names


def test_a_panel_that_is_not_there_once_is_refused():
    """A roster row that cannot find its one panel says how many it found."""
    row = AS_THE_PANEL_SHOULD_READ[0]
    events = [{"metadata": {"event_index": row.index}, "lab_results": []}]
    with pytest.raises(ValueError, match="holds 0 panels"):
        from sampling.let_a_drug_level_measure_the_drug_prescribed import the_panel_settled
        the_panel_settled(events, row)


def test_a_missing_visit_is_refused():
    """A roster row naming a visit the chart has lost says which one."""
    with pytest.raises(KeyError, match="no visit 99"):
        the_visit_of([], "PT000297", 99)
