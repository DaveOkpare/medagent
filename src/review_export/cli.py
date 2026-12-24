"""Command line: export patient bundles, the corpus index and the sample conversation records.

Run from `src/`:

    python -m review_export                       # the patients named in the pilot rubric file
    python -m review_export --patients PT000004   # chosen patients
    python -m review_export --all                 # the whole cohort
    python -m review_export --cohort eval         # the evaluation pilot patients
    python -m review_export --records-from runs/first/records   # also bring in pipeline records
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from data.corpus_files import DATA_DIR
from review_export.bundle import built_bundle, index_document
from review_export.corpus import Cohort, Corpus, eval_pilot_patient_ids, load_corpus, read_rubrics
from review_export.pipeline_records import copy_pipeline_records
from review_export.records import built_record, dialogues_for_session, missing_dialogue_keys, record_filename
from review_export.rubrics import patients_in_rubric_keys

SRC_DIR = Path(__file__).resolve().parents[1]
CORPUS_DIR = SRC_DIR.parent / "eval-app" / "corpus"
DEFAULT_PATIENTS_OUT = CORPUS_DIR / "patients"
DEFAULT_RECORDS_OUT = CORPUS_DIR / "records"
DIALOGUES_PATH = Path(__file__).resolve().parent / "sample_dialogues.json"
INDEX_FILENAME = "index.json"
RECORD_INDENT = 2


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: The arguments, or `None` for `sys.argv`.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(prog="review_export", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", nargs="+", metavar="PT", help="patients to export")
    parser.add_argument("--all", action="store_true", help="export every patient of the cohort")
    parser.add_argument("--cohort", choices=[cohort.label for cohort in Cohort], default=Cohort.MAIN.label)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATIENTS_OUT, help="where the bundles go")
    parser.add_argument("--records-from", type=Path, help="a pipeline run's records folder to copy into the corpus")
    parser.add_argument("--records-out", type=Path, default=DEFAULT_RECORDS_OUT, help="where the records go")
    return parser.parse_args(argv)


def selected_patient_ids(arguments: argparse.Namespace, corpus: Corpus) -> list[str]:
    """The patients to export: the ones named, all of them, or the pilot's.

    The pilot's are those the cohort's rubrics cover; the evaluation cohort has none until its rubrics are
    written, so it falls back to the patients of the 40 pilot sessions.

    Args:
        arguments: The parsed command line.
        corpus: The cohort being exported.

    Returns:
        Patient ids.
    """
    if arguments.patients:
        return arguments.patients
    if arguments.all:
        return corpus.patient_ids()
    if corpus.rubrics:
        return patients_in_rubric_keys(corpus.rubrics)
    return eval_pilot_patient_ids() if corpus.cohort is Cohort.EVAL else []


def write_json(path: Path, payload: object, indent: int | None = None) -> None:
    """Write a JSON file, creating its folder; compact unless an indent is given.

    Args:
        path: The file.
        payload: What to write.
        indent: Spaces per level, or `None` for compact output.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    separators = (",", ":") if indent is None else None
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=indent, separators=separators), encoding="utf-8")


def export_bundles(corpus: Corpus, patient_ids: list[str], out_dir: Path) -> list[dict]:
    """Write one bundle per patient and the corpus index beside the folder.

    The index covers every bundle in the folder, so exporting one cohort keeps the other in it.

    Args:
        corpus: The cohort being exported.
        patient_ids: The patients to export.
        out_dir: Where the bundles go; the index goes in its parent.

    Returns:
        The built bundles.
    """
    bundles = [built_bundle(corpus.source_for(patient_id)) for patient_id in patient_ids]
    for bundle in bundles:
        write_json(out_dir / f"{bundle['patient_id']}.json", bundle)
    write_json(out_dir.parent / INDEX_FILENAME, index_document(bundles_on_disk(out_dir)), indent=RECORD_INDENT)
    return bundles


def bundles_on_disk(out_dir: Path) -> list[dict]:
    """Every exported bundle in a folder, in file order.

    Args:
        out_dir: The bundles' folder.

    Returns:
        The bundles read back.
    """
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out_dir.glob("*.json"))]


def read_dialogues(path: Path) -> dict[str, dict]:
    """The dialogue script, or nothing when it has not been written yet.

    Args:
        path: The script's file.

    Returns:
        The script by segment key; empty when the file does not exist.
    """
    if not path.exists():
        print(f"note: no dialogue script at {path}; writing no records")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def export_records(bundles: list[dict], rubric_keys: list[str], records_out: Path) -> int:
    """Write a record for each pilot session whose dialogue exists, noting the ones that have none.

    Args:
        bundles: The exported bundles.
        rubric_keys: The pilot segments' keys.
        records_out: Where the records go.

    Returns:
        How many records were written.
    """
    dialogues = read_dialogues(DIALOGUES_PATH)
    for key in missing_dialogue_keys(rubric_keys, dialogues):
        print(f"note: no dialogue yet for {key}; skipped")
    written = 0
    for bundle in bundles:
        written += _write_session_records(bundle, dialogues, records_out)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Export the bundles, the index and the sample records.

    Args:
        argv: The arguments, or `None` for `sys.argv`.

    Returns:
        The process exit code.
    """
    arguments = parse_arguments(argv)
    cohort = Cohort.from_label(arguments.cohort)
    corpus = load_corpus(DATA_DIR, cohort)
    patient_ids = selected_patient_ids(arguments, corpus)
    if not patient_ids:
        print("note: no patients selected; pass --patients or --all for this cohort")
        return 1
    bundles = export_bundles(corpus, patient_ids, arguments.out)
    print(f"wrote {len(bundles)} bundles and {INDEX_FILENAME} under {arguments.out.parent}")
    if cohort is Cohort.MAIN:
        count = export_records(bundles, list(read_rubrics(DATA_DIR)), arguments.records_out)
        print(f"wrote {count} records to {arguments.records_out}")
    if arguments.records_from:
        _copy_records(arguments, [bundle["patient_id"] for bundle in bundles])
    return 0


def _copy_records(arguments: argparse.Namespace, patient_ids: list[str]) -> None:
    """Bring in the pipeline's records and say what was left out."""
    result = copy_pipeline_records(arguments.records_from, patient_ids, arguments.records_out)
    print(f"copied {result.copied} pipeline records to {arguments.records_out}")
    for note in result.skipped:
        print(f"note: skipped {note}")


def _write_session_records(bundle: dict, dialogues: dict[str, dict], records_out: Path) -> int:
    """Write the records of a bundle's sessions that have a dialogue; return how many."""
    written = 0
    for session in bundle["sessions"]:
        scripted = dialogues_for_session(dialogues, bundle["patient_id"], session["session_id"])
        record = built_record(bundle["patient_id"], session, scripted)
        if record is not None:
            write_json(records_out / record_filename(bundle["patient_id"], session["session_id"]), record,
                       indent=RECORD_INDENT)
            written += 1
    return written
