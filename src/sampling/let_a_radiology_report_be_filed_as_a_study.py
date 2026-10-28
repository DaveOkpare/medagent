"""Let a radiology report be filed as a study rather than as a laboratory panel.

Forty-one radiology reports are recorded in `lab_results`, each a panel named for the study --
nineteen "Chest X-ray", fifteen "Chest Radiograph", and one each of an abdominal ultrasound, a head
CT and a temporal bone CT -- holding one free-text metric called Report, Findings, Description,
Interpretation or Imaging Finding. Every one of the forty-one carries the specimen "Whole Blood /
Serum", which is what gives the misfiling away: a chest film is not drawn from a vein.

They fall into two halves. Twenty-two sit beside the same study in the visit's own
`imaging_results`, taken with the same modality on the same day, and sixteen of those repeat its
description word for word. Those are duplicates and are dropped, except that five of them name a
finding the study does not -- a cardiomegaly, an unchanged cardiac silhouette, the absence of a
focal hepatic mass, a residual vascular congestion, the attic involvement of a cholesteatoma and
the absence of a lateral sinus thrombosis -- and each of those findings is carried into the
study's own description first, so nothing observed is lost.

The remaining nineteen are the only record their visit has of the film, so each is filed as a study
instead: the report becomes the description, the panel's own indication and day come across
unchanged, and the impression is written as a conclusion about the film rather than a copy of it.
All nineteen are chest radiographs, which this corpus files as Digital Radiography of the Chest in
a PA view -- 958 of its radiographs name the chest that way and 851 of those are PA.

One visit's days are corrected as they come across. PT000357's visit 13 files three films, one on
day 2 and two on day 4, and the second of the day-4 pair is the one whose indication reads
"baseline" while the other reads "follow-up". A baseline cannot follow the day-2 film it is the
baseline for, so it is filed on day 1 and the follow-up stays on day 4.

The plan does it too. Three `lab_highlights` entries name a radiology study, which is what sent
the report to the laboratory block in the first place, and each moves to `imaging_highlights`:

* PT000765's visit 1 already highlights "Head CT: No acute intracranial abnormality" there, so its
  laboratory copy is a duplicate and is dropped.
* PT000349's visit 4 highlights a temporal bone CT and the record files that scan under the site
  "Head", although its own indication and findings are the cholesteatoma in the attic and mastoid.
  The scan takes the site it is of -- the corpus names fourteen CT sites, the neck, the eye and the
  renal arteries among them -- and the highlight names what the scan concluded rather than claiming
  it was repeated, which a four-day stay with one scan did not do.
* PT000035's visit 24 highlights a CT pulmonary angiogram, and the record holds a chest radiograph
  and nothing else. Its own assessment reads "Diagnosis confirmed on CT pulmonary angiogram" and
  its plan has the study already arranged, so the angiogram is recorded: a pulmonary embolism is
  not a diagnosis a chest radiograph makes.

Usage:
    python src/sampling/let_a_radiology_report_be_filed_as_a_study.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
# How this corpus files a chest film, by the names its own 958 chest radiographs use.
THE_MODALITY_A_FILM_IS_TAKEN_WITH = "Digital Radiography (X-Ray)"
THE_SITE_A_CHEST_FILM_NAMES = "Chest"
THE_VIEW_A_CHEST_FILM_IS_TAKEN_IN = "PA"
# What a highlight becomes where the record already names the study somewhere it belongs.
NOTHING_AT_ALL = ""


class AsAFindingIsCarriedOver(NamedTuple):
    """One study whose own description lacks a finding the panel beside it reports."""

    mrn: str
    at: int
    day: Optional[int]
    was: str
    instead: str


AS_A_FINDING_IS_CARRIED_OVER: Dict[str, Tuple[AsAFindingIsCarriedOver, ...]] = {
    "train": (
        AsAFindingIsCarriedOver(
            "PT000054", 25, None,
            "Large volume ascites, liver surface nodularity, portal vein diameter 13 mm with "
            "reduced flow, splenomegaly, patent hepatic veins, no intra\u2011abdominal free "
            "fluid other than ascites.",
            "Large volume ascites, liver surface nodularity, portal vein diameter 13 mm with "
            "reduced flow, splenomegaly, patent hepatic veins, no focal hepatic mass, no "
            "intra\u2011abdominal free fluid other than ascites."),
        AsAFindingIsCarriedOver(
            "PT000135", 18, 1,
            "Mild pulmonary vascular congestion in both lower zones",
            "Mild pulmonary vascular congestion in both lower zones, mild cardiomegaly, "
            "no infiltrates"),
        AsAFindingIsCarriedOver(
            "PT000135", 18, 2,
            "Lung fields clear, the previous congestion no longer seen",
            "Lung fields clear, the previous congestion no longer seen, cardiac silhouette "
            "unchanged"),
        AsAFindingIsCarriedOver(
            "PT000357", 7, 4,
            "Marked clearing of interstitial infiltrates, reduced cardiac silhouette",
            "Marked clearing of interstitial infiltrates, reduced cardiac silhouette, mild "
            "residual vascular congestion"),
        AsAFindingIsCarriedOver(
            "PT000349", 4, 2,
            "Left‑sided cholesteatoma extending into the mastoid with erosion of the "
            "ossicular chain, no intracranial extension",
            "Left‑sided cholesteatoma involving the attic and extending into the mastoid "
            "with erosion of the ossicular chain, no intracranial extension or lateral sinus "
            "thrombosis"),
    ),
    "eval": (),
}


class AsAReportIsADuplicate(NamedTuple):
    """One radiology report filed as a panel beside the study it repeats."""

    mrn: str
    at: int
    report: str


AS_A_REPORT_IS_A_DUPLICATE: Dict[str, Tuple[AsAReportIsADuplicate, ...]] = {
    "train": (
        AsAReportIsADuplicate("PT000054", 25,
                              "Large ascites, nodular liver consistent with cirrhosis, portal "
                              "vein dilation, splenomegaly, no focal hepatic mass"),
        AsAReportIsADuplicate("PT000109", 9,
                              "Hyperinflated lungs, no pneumothorax or consolidation"),
        AsAReportIsADuplicate("PT000135", 18,
                              "Mild pulmonary venous congestion and mild cardiomegaly, "
                              "no infiltrates"),
        AsAReportIsADuplicate("PT000135", 18,
                              "Resolution of vascular congestion, cardiac silhouette unchanged, "
                              "clear lung fields"),
        AsAReportIsADuplicate("PT000349", 4,
                              "Left cholesteatoma involving attic and mastoid; no intracranial "
                              "extension or lateral sinus thrombosis"),
        AsAReportIsADuplicate("PT000357", 7,
                              "Cardiomegaly with bilateral interstitial oedema, pulmonary "
                              "congestion consistent with acute decompensated heart failure."),
        AsAReportIsADuplicate("PT000357", 7,
                              "Resolution of interstitial infiltrates, reduction of cardiac "
                              "silhouette, mild residual vascular congestion; compatible with "
                              "improving pulmonary oedema."),
        AsAReportIsADuplicate("PT000411", 9,
                              "Bilateral basal infiltrates consistent with pulmonary oedema; "
                              "cardiac size mildly enlarged."),
        AsAReportIsADuplicate("PT000411", 9,
                              "Marked reduction of basal infiltrates; residual mild interstitial "
                              "markings, no pleural effusion."),
        AsAReportIsADuplicate("PT000411", 9, "No haemorrhage or infarct, no mass effect."),
        AsAReportIsADuplicate("PT000453", 19,
                              "Cardiomegaly with bilateral interstitial oedema, mild pleural "
                              "effusions"),
        AsAReportIsADuplicate("PT000453", 19,
                              "Reduced vascular markings, resolution of interstitial oedema"),
        AsAReportIsADuplicate("PT000765", 1,
                              "Bilateral basal infiltrates consistent with pulmonary oedema."),
        AsAReportIsADuplicate("PT000765", 1,
                              "Marked reduction in vascular congestion, bases clear."),
        AsAReportIsADuplicate("PT000765", 1, "No haemorrhage or infarct, no mass effect."),
        AsAReportIsADuplicate("PT001256", 1,
                              "Bilateral basal infiltrates consistent with pulmonary oedema, "
                              "cardiomegaly noted"),
        AsAReportIsADuplicate("PT001256", 1,
                              "Marked reduction of basal infiltrates, cardiac silhouette "
                              "unchanged, no pleural effusion"),
        AsAReportIsADuplicate("PT001256", 2,
                              "Mild basal congestion with interstitial infiltrates"),
        AsAReportIsADuplicate("PT001256", 2,
                              "Resolution of basal congestion; lungs clearer"),
    ),
    "eval": (
        AsAReportIsADuplicate("EV000141", 11,
                              "Bilateral alveolar infiltrates consistent with pulmonary "
                              "edema/aspiration pneumonitis"),
        AsAReportIsADuplicate("EV000177", 8,
                              "Bilateral basal infiltrates consistent with pulmonary oedema."),
        AsAReportIsADuplicate("EV000177", 8,
                              "Resolution of basal infiltrates, cardiac silhouette unchanged, "
                              "mild residual interstitial markings."),
    ),
}


class AsAReportIsRelocated(NamedTuple):
    """One radiology report that is the only record its visit has of the film."""

    mrn: str
    at: int
    report: str
    day: int
    impression: str


AS_A_REPORT_IS_RELOCATED: Dict[str, Tuple[AsAReportIsRelocated, ...]] = {
    "train": (
        AsAReportIsRelocated("PT000031", 19,
                             "Mild bilateral interstitial infiltrates consistent with pulmonary "
                             "congestion; cardiac silhouette mildly enlarged.", 1,
                             "Pulmonary congestion with mild cardiomegaly in hypertensive "
                             "emergency"),
        AsAReportIsRelocated("PT000031", 19,
                             "Resolution of interstitial changes, heart size within normal "
                             "limits.", 3, "Resolved pulmonary congestion"),
        AsAReportIsRelocated("PT000175", 14, "Mild pulmonary congestion, cardiomegaly", 1,
                             "Pulmonary congestion with cardiomegaly in hypertensive emergency"),
        AsAReportIsRelocated("PT000175", 14,
                             "Reduced vascular congestion, heart size unchanged", 2,
                             "Improving pulmonary congestion"),
        AsAReportIsRelocated("PT000312", 3,
                             "Mild cardiomegaly with interstitial vascular congestion, no "
                             "pleural effusion", 1,
                             "Mild cardiomegaly with pulmonary vascular congestion"),
        AsAReportIsRelocated("PT000312", 3,
                             "Cardiac silhouette reduced, vascular markings clear, no "
                             "infiltrates", 3, "Resolved pulmonary congestion"),
        AsAReportIsRelocated("PT000357", 13, "Cardiomegaly mild, pulmonary vascular congestion",
                             1, "Pulmonary congestion in decompensated heart failure"),
        AsAReportIsRelocated("PT000357", 13,
                             "Increased interstitial markings consistent with mild pulmonary "
                             "oedema", 2, "Worsening pulmonary oedema"),
        AsAReportIsRelocated("PT000357", 13,
                             "Resolution of pulmonary congestion, lungs clear", 4,
                             "Resolved pulmonary congestion"),
    ),
    "eval": (
        AsAReportIsRelocated("EV000128", 20,
                             "Bilateral basal infiltrates consistent with pulmonary oedema, "
                             "cardiomegaly.", 1,
                             "Pulmonary oedema with cardiomegaly in hypertensive emergency"),
        AsAReportIsRelocated("EV000128", 20,
                             "Improved vascular congestion, residual mild bibasal infiltrates.",
                             2, "Improving pulmonary oedema"),
        AsAReportIsRelocated("EV000261", 3,
                             "Mild pulmonary congestion, cardiomegaly, no infiltrates", 1,
                             "Mild pulmonary congestion with cardiomegaly"),
        AsAReportIsRelocated("EV000261", 3,
                             "Resolution of pulmonary congestion, heart size reduced, clear lung "
                             "fields", 3, "Resolved pulmonary congestion"),
        AsAReportIsRelocated("EV000279", 3, "Mild interstitial congestion, no infiltrates", 1,
                             "Mild interstitial pulmonary congestion"),
        AsAReportIsRelocated("EV000279", 3, "Clear lung fields, no congestion", 3,
                             "Normal chest radiograph"),
        AsAReportIsRelocated("EV000303", 3,
                             "Mild pulmonary vascular congestion, mild cardiomegaly, no "
                             "infiltrates", 1,
                             "Mild pulmonary vascular congestion with cardiomegaly"),
        AsAReportIsRelocated("EV000303", 3,
                             "Resolution of vascular congestion, cardiac silhouette normalising, "
                             "clear lung fields", 3, "Resolved pulmonary congestion"),
        AsAReportIsRelocated("EV000351", 3,
                             "Mild pulmonary congestion, no infiltrates, cardiac size normal", 1,
                             "Mild pulmonary congestion, heart size normal"),
        AsAReportIsRelocated("EV000351", 3,
                             "Resolution of congestion, clear lung fields, cardiac silhouette "
                             "unchanged", 2, "Resolved pulmonary congestion"),
    ),
}


class AsAStudyIsResited(NamedTuple):
    """One study filed under a site coarser than the one its own findings are of."""

    mrn: str
    at: int
    description: str
    was: str
    instead: str


AS_A_STUDY_IS_RESITED: Dict[str, Tuple[AsAStudyIsResited, ...]] = {
    "train": (
        AsAStudyIsResited(
            "PT000349", 4,
            "Left\u2011sided cholesteatoma involving the attic and extending into the mastoid "
            "with erosion of the ossicular chain, no intracranial extension or lateral sinus "
            "thrombosis", "Head", "Temporal bone"),
    ),
    "eval": (),
}


class AStudyIsRecorded(NamedTuple):
    """One study the note confirms and the imaging block does not hold."""

    mrn: str
    at: int
    because: str
    study: Dict[str, Any]


A_STUDY_IS_RECORDED: Dict[str, Tuple[AStudyIsRecorded, ...]] = {
    "train": (
        AStudyIsRecorded(
            "PT000035", 24, "Diagnosis confirmed on CT pulmonary angiogram.",
            {"modality": "Computed Tomography (CT)", "anatomical_site": "Chest",
             "view": "CT pulmonary angiography",
             "indication": "Confirm or exclude pulmonary embolism in acute chest pain with a "
                           "raised D-dimer",
             "description": "Filling defects in the right lower lobe segmental and subsegmental "
                            "pulmonary arteries, no saddle embolus, right ventricle not dilated",
             "clinical_impression": "Acute segmental pulmonary embolism"}),
    ),
    "eval": (),
}


class AStudyHighlightIsMoved(NamedTuple):
    """One plan highlight naming a radiology study among the laboratory results."""

    mrn: str
    at: int
    was: str
    instead: str


A_STUDY_HIGHLIGHT_IS_MOVED: Dict[str, Tuple[AStudyHighlightIsMoved, ...]] = {
    "train": (
        AStudyHighlightIsMoved("PT000035", 24, "CT Pulmonary Angiogram",
                               "CT Pulmonary Angiogram: acute segmental pulmonary embolism"),
        AStudyHighlightIsMoved("PT000349", 4, "Temporal Bone CT: repeated through the stay",
                               "Temporal Bone CT: left cholesteatoma with mastoid extension"),
        AStudyHighlightIsMoved("PT000765", 1,
                               "Computed Tomography (CT): repeated through the stay",
                               NOTHING_AT_ALL),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_panel_reporting(event: Dict[str, Any], report: str) -> Optional[Dict[str, Any]]:
    """The panel of one visit whose single metric holds a given radiology report."""
    for panel in event.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        if len(metrics) == 1 and metrics[0].get(WHERE_THE_VALUE_IS) == report:
            return panel
    return None


def the_study_of(event: Dict[str, Any], description: str) -> Optional[Dict[str, Any]]:
    """The imaging record of one visit holding a given description."""
    return next((study for study in event.get("imaging_results") or []
                 if study.get("description") == description), None)


def carried_over(event: Dict[str, Any], row: AsAFindingIsCarriedOver) -> bool:
    """Carry one finding from a misfiled report into the study's own description, in place.

    Args:
        event: The visit whose imaging record is rewritten in place.
        row: The day the study was taken on and the two readings of its description.

    Returns:
        Whether the description was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If no study of that day holds the old description.
    """
    if the_study_of(event, row.instead) is not None:
        return False
    study = the_study_of(event, row.was)
    if study is None or study.get("day") != row.day:
        msg = f"{row.mrn} visit {row.at} has no study of day {row.day} reading {row.was!r}"
        raise ValueError(msg)
    study["description"] = row.instead
    return True


def the_duplicate_dropped(event: Dict[str, Any], row: AsAReportIsADuplicate) -> bool:
    """Drop one misfiled report the visit's own imaging record already holds, in place.

    Args:
        event: The visit whose panels are rewritten in place.
        row: The report dropped.

    Returns:
        Whether the panel was dropped, which is `False` once it is already gone.

    Raises:
        ValueError: If the visit records no study of that panel's own day to stand in its place.
    """
    panel = the_panel_reporting(event, row.report)
    if panel is None:
        return False
    if not any(study.get("day") == panel.get("day")
               for study in event.get("imaging_results") or []):
        msg = f"{row.mrn} visit {row.at} records no study of day {panel.get('day')}"
        raise ValueError(msg)
    event["lab_results"].remove(panel)
    return True


def the_study_a_report_is_filed_as(panel: Dict[str, Any],
                                  row: AsAReportIsRelocated) -> Dict[str, Any]:
    """The imaging record one misfiled chest film becomes.

    Args:
        panel: The panel the report was filed as, whose indication comes across unchanged.
        row: The report, the day it belongs on and the conclusion drawn from it.

    Returns:
        A study in the shape this corpus files its chest radiographs in.
    """
    return {"day": row.day, "modality": THE_MODALITY_A_FILM_IS_TAKEN_WITH,
            "anatomical_site": THE_SITE_A_CHEST_FILM_NAMES,
            "view": THE_VIEW_A_CHEST_FILM_IS_TAKEN_IN,
            "indication": panel.get("indication"), "description": row.report,
            "clinical_impression": row.impression}


def relocated(event: Dict[str, Any], row: AsAReportIsRelocated) -> bool:
    """File one misfiled radiology report as a study of its own visit, in place.

    Args:
        event: The visit whose panels and imaging records are rewritten in place.
        row: The report, the day it belongs on and the conclusion drawn from it.

    Returns:
        Whether the report was filed, which is `False` once it already is a study.
    """
    panel = the_panel_reporting(event, row.report)
    if panel is None:
        return False
    event["lab_results"].remove(panel)
    event.setdefault("imaging_results", [])
    event["imaging_results"] = event["imaging_results"] or []
    event["imaging_results"].append(the_study_a_report_is_filed_as(panel, row))
    return True


def resited(event: Dict[str, Any], row: AsAStudyIsResited) -> bool:
    """File one study under the site its own findings are of, in place.

    Args:
        event: The visit whose imaging record is rewritten in place.
        row: The study named by its description and the two readings of its site.

    Returns:
        Whether the site was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If no study of that description holds the old site.
    """
    study = the_study_of(event, row.description)
    if study is None:
        msg = f"{row.mrn} visit {row.at} holds no study reading {row.description!r}"
        raise ValueError(msg)
    if study.get("anatomical_site") == row.instead:
        return False
    if study.get("anatomical_site") != row.was:
        msg = (f"{row.mrn} visit {row.at} files the study under "
               f"{study.get('anatomical_site')!r}, not {row.was!r}")
        raise ValueError(msg)
    study["anatomical_site"] = row.instead
    return True


def study_recorded(event: Dict[str, Any], study: Dict[str, Any]) -> bool:
    """Record one imaging study on a visit, in place.

    Args:
        event: The visit whose studies are appended to in place.
        study: The study recorded.

    Returns:
        Whether the study was recorded, which is `False` once the visit already holds it.
    """
    studies = event.get("imaging_results") or []
    event["imaging_results"] = studies
    if any(one.get("description") == study["description"] for one in studies):
        return False
    studies.append(study)
    return True


def moved(item: Dict[str, Any], row: AStudyHighlightIsMoved) -> bool:
    """Move one plan highlight out of the laboratory results, in place.

    Args:
        item: The plan item whose highlights are rewritten in place.
        row: The laboratory entry and the imaging entry it becomes, which may be nothing at all.

    Returns:
        Whether the highlights were written, which is `False` once they already read the new way.

    Raises:
        ValueError: If the laboratory highlights do not hold the entry exactly once.
    """
    highlights = item.setdefault("key_highlights", {})
    laboratory = highlights.get("lab_highlights") or []
    if row.was not in laboratory:
        return False
    if laboratory.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} lab_highlights says {row.was!r} "
               f"{laboratory.count(row.was)} times, not once")
        raise ValueError(msg)
    laboratory.remove(row.was)
    highlights["lab_highlights"] = laboratory
    if row.instead != NOTHING_AT_ALL:
        imaging = highlights.get("imaging_highlights") or []
        imaging.append(row.instead)
        highlights["imaging_highlights"] = imaging
    return True


def _the_visit_of(chart: Dict[str, Any], row: Any) -> Dict[str, Any]:
    """The visit one measured row names.

    Raises:
        ValueError: If the visit is no longer in the cohort.
    """
    event = the_visit_at(chart.get(row.mrn) or [], row.at)
    if event is None:
        msg = f"No visit {row.at} of {row.mrn}"
        raise ValueError(msg)
    return event


def _the_plans_settled(records: List[Dict[str, Any]], cohort: str) -> Dict[str, int]:
    """Move every one of one cohort's study highlights out of the laboratory results.

    Raises:
        ValueError: If a measured visit is no longer planned.
    """
    by_record = {record["mrn_no"]: record for record in records}
    written = 0
    for row in A_STUDY_HIGHLIGHT_IS_MOVED[cohort]:
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is None:
            msg = f"No planned visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += moved(item, row)
    return {"a study highlighted among the laboratory results": written} if written else {}


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """File one cohort's radiology reports as studies rather than as laboratory panels."""
    path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    counted = {
        "a finding only the misfiled report names":
            sum(carried_over(_the_visit_of(chart, row), row)
                for row in AS_A_FINDING_IS_CARRIED_OVER[cohort]),
        "a report the visit's own study repeats":
            sum(the_duplicate_dropped(_the_visit_of(chart, row), row)
                for row in AS_A_REPORT_IS_A_DUPLICATE[cohort]),
        "a film no imaging record of its visit held":
            sum(relocated(_the_visit_of(chart, row), row)
                for row in AS_A_REPORT_IS_RELOCATED[cohort]),
        "a study filed under a coarser site than its own findings":
            sum(resited(_the_visit_of(chart, row), row)
                for row in AS_A_STUDY_IS_RESITED[cohort]),
        "a study the note confirms and the imaging block did not hold":
            sum(study_recorded(_the_visit_of(chart, row), row.study)
                for row in A_STUDY_IS_RECORDED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    planned = _the_plans_settled(records, cohort)
    if written and not dry_run:
        write(path, chart)
    if planned and not dry_run:
        write(record_path, records)
    return {**written, **planned}


def main() -> None:
    """Let every radiology report be filed as a study rather than as a laboratory panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
