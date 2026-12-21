"""Patient bundles: everything the review platform shows about one patient, built from plain dicts.

Every function here is pure. Reading the corpus and writing the bundles happen at the edges
(`corpus.py`, `cli.py`), so these can be tested on a few small dicts.
"""

from dataclasses import dataclass

from review_export.offsets import offset_days
from review_export.rubrics import normalised_rubric, segment_key

SCHEMA_VERSION = 1
PLANNED_EVENTS_FIELD = "expected_event_timeline"


@dataclass(frozen=True)
class PatientSource:
    """What the corpus holds about one patient.

    Attributes:
        patient: The entry in the patients file.
        encounters: The patient's EMR encounters.
        seeds: The patient's session seeds, or `None` when there are none.
        media_findings: The analyses of the patient's photos.
        brief_rewrites: Rewritten briefs, by segment key.
        rubrics: Segment rubrics, by segment key.
        cohort: `main` or `eval`.
    """

    patient: dict
    encounters: list[dict]
    seeds: dict | None
    media_findings: list[dict]
    brief_rewrites: dict[str, str]
    rubrics: dict[str, dict]
    cohort: str

    @property
    def patient_id(self) -> str:
        """The patient's record number."""
        return self.patient["mrn_no"]


def selected_brief(brief_rewrites: dict[str, str], key: str, segment: dict) -> str:
    """The brief a reviewer reads: the rewrite, else the seed's own, else nothing.

    Args:
        brief_rewrites: Rewritten briefs, by segment key.
        key: The segment's key.
        segment: The segment as the session seeds hold it.

    Returns:
        The brief text, empty when the segment has none.
    """
    return brief_rewrites.get(key) or segment.get("details") or ""


def joined_photos(available_media: list[dict] | None, findings: list[dict]) -> list[dict]:
    """The segment's photos, each joined with the analysis of the same filename.

    Args:
        available_media: The media the segment offers the patient.
        findings: The patient's media findings.

    Returns:
        One `{filename, description, analysis}` per photo; `analysis` is `None` when unanalysed.
    """
    analyses = {finding["filename"]: finding for finding in findings}
    photos = []
    for media in available_media or []:
        finding = analyses.get(media["filename"], {})
        description = media.get("patient_facing_description") or finding.get("patient_facing_description")
        photos.append({
            "filename": media["filename"],
            "description": description or "",
            "analysis": finding.get("image_analysis"),
        })
    return photos


def built_segment(segment: dict, session_id: str, source: PatientSource) -> dict:
    """A segment with its brief, photos and rubric added.

    Args:
        segment: The segment as the session seeds hold it.
        session_id: The session the segment belongs to.
        source: What the corpus holds about the patient.

    Returns:
        A new dict: the segment verbatim plus `brief`, `photos` and `rubric`.
    """
    key = segment_key(source.patient_id, session_id, segment["segment_id"])
    return {
        **segment,
        "brief": selected_brief(source.brief_rewrites, key, segment),
        "photos": joined_photos(segment.get("available_media"), source.media_findings),
        "rubric": normalised_rubric(segment["segment_id"], source.rubrics.get(key)),
    }


def built_session(session: dict, source: PatientSource) -> dict:
    """A session with its offset in days and every segment built.

    Args:
        session: The session as the session seeds hold it.
        source: What the corpus holds about the patient.

    Returns:
        A new dict: the session verbatim except for `offset_days` and the built `segments`.
    """
    segments = [built_segment(segment, session["session_id"], source) for segment in session.get("segments", [])]
    return {
        **session,
        "offset_days": offset_days(session.get("date_offset")),
        "segments": segments,
    }


def built_encounter(encounter: dict) -> dict:
    """An encounter verbatim, with its event index and offset in days on top.

    Args:
        encounter: One EMR encounter.

    Returns:
        A new dict led by `event_index` and `offset_days`.
    """
    metadata = encounter.get("metadata", {})
    return {
        "event_index": metadata.get("event_index"),
        "offset_days": offset_days(metadata.get("date_offset")),
        **encounter,
    }


def ordered_encounters(encounters: list[dict]) -> list[dict]:
    """Built encounters in event-index order.

    Args:
        encounters: The patient's EMR encounters.

    Returns:
        New dicts, an encounter without an index last.
    """
    built = [built_encounter(encounter) for encounter in encounters]
    return sorted(built, key=lambda encounter: (encounter["event_index"] is None, encounter["event_index"] or 0))


def built_bundle(source: PatientSource) -> dict:
    """One patient's bundle, as the review platform reads it.

    Args:
        source: What the corpus holds about the patient.

    Returns:
        The bundle: patient, planned events, assistant identity, linguistic profile, encounters, sessions.
    """
    seeds = source.seeds or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "patient_id": source.patient_id,
        "cohort": source.cohort,
        "patient": {key: value for key, value in source.patient.items() if key != PLANNED_EVENTS_FIELD},
        "planned_events": source.patient.get(PLANNED_EVENTS_FIELD, []),
        "assistant_identity": seeds.get("assistant_identity"),
        "linguistic_profile": seeds.get("linguistic_profile"),
        "encounters": ordered_encounters(source.encounters),
        "sessions": [built_session(session, source) for session in seeds.get("sessions", [])],
    }


def index_row(bundle: dict) -> dict:
    """One patient's line of the corpus index.

    Args:
        bundle: A built bundle.

    Returns:
        Who the patient is and how much the bundle holds.
    """
    patient = bundle["patient"]
    segments = [segment for session in bundle["sessions"] for segment in session["segments"]]
    return {
        "patient_id": bundle["patient_id"],
        "name": patient.get("name"),
        "age": _as_number(patient.get("age")),
        "sex": patient.get("sex"),
        "nationality": patient.get("nationality"),
        "tier": patient.get("tier"),
        "encounter_count": len(bundle["encounters"]),
        "session_count": len(bundle["sessions"]),
        "segment_count": len(segments),
        "rubric_segment_count": sum(segment["rubric"] is not None for segment in segments),
    }


def index_document(bundles: list[dict]) -> dict:
    """The corpus index over a set of bundles.

    Args:
        bundles: Built bundles.

    Returns:
        The index document.
    """
    return {"schema_version": SCHEMA_VERSION, "patients": [index_row(bundle) for bundle in bundles]}


def _as_number(value: object) -> object:
    """An age stored as text, as a number; anything else untouched."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return value
