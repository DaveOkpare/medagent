"""Build `data/who_essential_medicines.json` from the WHO Model List of Essential Medicines (PDF).

The List prints each medicine as a table row: the medicine's name, then its dosage forms and strengths
(and, for antibiotics and some others, the indications it is first or second choice for). This job
reads those rows with `pdfplumber`, which is a one-off vendoring step and not a dependency of the
service or its tests, so install it where you run this, not in the project:

    python -m venv scratch && scratch/bin/pip install pdfplumber
    scratch/bin/python src/jobs/build_essential_medicines.py LIST.pdf

The 24th List (2025) is at https://www.iccp-portal.org/sites/default/files/2025-09/B09474-eng.pdf, a mirror
of WHO's own `B09474`. A form line is kept only where it starts with a dosage-form word, so a footnote
or an indication in the same cell is never read as a strength.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "data" / "who_essential_medicines.json"
LIST_EDITION = "WHO Model List of Essential Medicines, 24th list (2025)"
LIST_DOI = "https://doi.org/10.2471/B09474"
BULLET = ""
THE_FORM_WORDS = ("Injection", "Powder", "Oral liquid", "Tablet", "Solid oral", "Capsule", "Solution", "Suppository",
                  "Cream", "Ointment", "Gel", "Eye", "Ear", "Inhal", "Patch", "Pessary", "Lotion", "Syrup",
                  "Intravenous", "Intramuscular", "Implant", "Granules", "Dispersible", "Chewable", "Vaginal",
                  "Paste", "Lozenge", "Nasal", "Transdermal", "Gas", "Spray", "Drops", "Emulsion", "Suspension",
                  "Liquid", "Pellet", "Device", "Mouth", "Metered", "Rectal", "Topical", "Dry", "Pre-filled")
THE_SECTION = re.compile(r"^\d+(\.\d+)*\.? \S")
THERAPEUTIC_ALTERNATIVES = "Therapeutic alternatives:"


def _clean(text: str) -> str:
    """One line of a cell, without bullets or the line-break hyphen the PDF leaves."""
    return text.replace(BULLET, "").strip()


def plain_name(name: str) -> str:
    """A medicine's name without the footnote marks the List prints after it.

    Args:
        name: The name as the table cell prints it, such as `ceftriaxone*a` or `metformin [c]`.
    """
    name = re.sub(r"\s*\[c\]", "", name)
    name = re.sub(r"\*+\s*[a-e]?$", "", name)
    name = re.sub(r"\s+[a-e]$", "", name)
    return re.sub(r"\s+", " ", name.replace("*", "")).strip()


def starts_with_a_form(line: str) -> bool:
    """Whether a cell line begins a dosage form, as `Tablet: 200 mg.` does."""
    return line.startswith(THE_FORM_WORDS)


def forms_in(cell: str) -> List[str]:
    """The dosage forms of a cell, each with its strengths, its wrapped lines joined."""
    forms: List[str] = []
    for line in (_clean(part) for part in cell.split("\n")):
        if not line:
            continue
        if starts_with_a_form(line) and ":" in line:
            forms.append(line)
        elif forms and not forms[-1].endswith("."):
            forms[-1] += " " + line
    return [form for form in forms if form.endswith(".") or ":" in form]


def medicine_of(cells: List[Optional[str]]) -> Optional[Dict[str, Any]]:
    """One table row as a medicine, or `None` where it has no name or no dosage form.

    Args:
        cells: The row's cells as `pdfplumber` returns them.
    """
    filled = [cell for cell in cells if cell and cell.strip()]
    if len(filled) < 2:
        return None
    lines = [_clean(line) for line in filled[0].split("\n") if _clean(line)]
    name = plain_name(lines[0])
    forms = [form for cell in filled[1:] for form in forms_in(cell)]
    if not name or starts_with_a_form(name) or not forms:
        return None
    alternatives = [line.lstrip("- ").strip() for line in lines[1:]
                    if line != THERAPEUTIC_ALTERNATIVES and line.startswith("-")]
    return {"name": name, "dosage_forms": forms, "therapeutic_alternatives": alternatives}


def merged_by_name(medicines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One entry per medicine: the List prints a medicine again for each use, so forms and sections are pooled.

    Args:
        medicines: Rows from `medicine_of`, each with its `section`.
    """
    by_name: Dict[str, Dict[str, Any]] = {}
    for row in medicines:
        held = by_name.setdefault(row["name"], {"name": row["name"], "dosage_forms": [], "sections": [],
                                                "therapeutic_alternatives": []})
        for key, value in (("dosage_forms", row["dosage_forms"]), ("sections", [row["section"]]),
                           ("therapeutic_alternatives", row["therapeutic_alternatives"])):
            held[key] += [item for item in value if item and item not in held[key]]
    return list(by_name.values())


def medicines_in(tables: Iterable[List[List[Optional[str]]]]) -> List[Dict[str, Any]]:
    """Every medicine in a run of tables, each with the section heading above it.

    Args:
        tables: Tables in page order, as `pdfplumber` extracts them.
    """
    section, found = "", []
    for table in tables:
        for cells in table:
            first = (cells[0] or "").replace("\n", " ").strip()
            if first and not any(cells[1:]) and THE_SECTION.match(first):
                section = first
                continue
            medicine = medicine_of(cells)
            if medicine:
                found.append({**medicine, "section": section})
    return found


def main() -> None:
    """Read the List's PDF and write its medicines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    import pdfplumber  # one-off vendoring dependency, see the module docstring

    with pdfplumber.open(arguments.pdf) as pdf:
        medicines = merged_by_name(medicines_in(table for page in pdf.pages for table in page.extract_tables()))
    document = {"source": LIST_EDITION, "doi": LIST_DOI, "medicines": medicines}
    arguments.output.write_text(json.dumps(document, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"medicines": len(medicines)}))


if __name__ == "__main__":
    main()
