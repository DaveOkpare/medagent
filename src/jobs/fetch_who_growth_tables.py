"""Build `data/who_growth_lms.json` from the WHO growth LMS spreadsheets.

The WHO Child Growth Standards (0 to 5 years, published per day) and the WHO Growth Reference
(5 to 19 years, published per month) give, for each age and sex, the three numbers of the LMS method:
`L` (the Box-Cox power), `M` (the median) and `S` (the coefficient of variation). A weight, a height or
a BMI becomes a z-score from them, and a z-score becomes a percentile. Three indicators are kept:
weight-for-age (0 to 10 years, the limit WHO publishes), length/height-for-age and BMI-for-age (0 to 19).

The 0 to 5 year tables are sampled at the day nearest each whole month, so every table here is monthly:
month 0 to 60 from the Standards and month 61 onward from the Reference. The two are different WHO
products that meet at five years, and a child is read against whichever table holds their age.

WHO's content network serves these files to an ordinary download and refuses a script that gives itself
another client's name, so this job reads spreadsheets already downloaded rather than fetching them.
`--urls` prints what to download and the file name to save each under in `--tables-dir`.

Usage:
    python src/jobs/fetch_who_growth_tables.py --urls
    python src/jobs/fetch_who_growth_tables.py --tables-dir DIR [--output PATH]
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = ROOT / "data" / "who_growth_lms.json"
WHO_CDN = "https://cdn.who.int/media/docs/default-source/child-growth"
DAYS_PER_MONTH = 30.4375
LAST_MONTH_OF_THE_STANDARDS = 60
SEXES = ("boys", "girls")
FETCH_TIMEOUT_SECONDS = 60
SPREADSHEET_NAMESPACE = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
# WHO's own file names, per indicator: the 0 to 5 year Standards file, then the 5 to 19 year Reference one.
SOURCES: Dict[str, Dict[str, str]] = {
    "weight_for_age": {
        "standards": "child-growth-standards/indicators/weight-for-age/expanded-tables/wfa-{sex}-zscore-expanded-tables.xlsx",
        "reference": {"boys": "growth-reference-5-19-years/weight-for-age-(5-10-years)/hfa-boys-z-who-2007-exp_0ff9c43c-8cc0-4c23-9fc6-81290675e08b.xlsx",
                      "girls": "growth-reference-5-19-years/weight-for-age-(5-10-years)/hfa-girls-z-who-2007-exp_7ea58763-36a2-436d-bef0-7fcfbadd2820.xlsx"},
    },
    "length_height_for_age": {
        "standards": "child-growth-standards/indicators/length-height-for-age/expandable-tables/lhfa-{sex}-zscore-expanded-tables.xlsx",
        "reference": "growth-reference-5-19-years/height-for-age-(5-19-years)/hfa-{sex}-z-who-2007-exp.xlsx",
    },
    "bmi_for_age": {
        "standards": "child-growth-standards/indicators/body-mass-index-for-age/expanded-tables/bfa-{sex}-zscore-expanded-tables.xlsx",
        "reference": "growth-reference-5-19-years/bmi-for-age-(5-19-years)/bmi-{sex}-z-who-2007-exp.xlsx",
    },
}


def spreadsheet_rows(content: bytes, scratch: Path) -> List[Dict[str, str]]:
    """Read the first sheet of a spreadsheet as one dict per row, keyed by the header row.

    Args:
        content: The bytes of an `.xlsx` file.
        scratch: A file to unpack through, so the standard library can open the archive.

    Returns:
        The data rows, each as `{column heading: cell text}`.
    """
    scratch.write_bytes(content)
    with zipfile.ZipFile(scratch) as archive:
        strings = _shared_strings(archive)
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = [_cells(row, strings) for row in sheet.iter(f"{SPREADSHEET_NAMESPACE}row")]
    header = rows[0]
    return [dict(zip(header, row)) for row in rows[1:] if len(row) >= len(header)]


def _shared_strings(archive: zipfile.ZipFile) -> List[str]:
    """The text cells of a spreadsheet, which its rows refer to by position."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(item.itertext()) for item in root.findall(f"{SPREADSHEET_NAMESPACE}si")]


def _cells(row: ElementTree.Element, strings: List[str]) -> List[str]:
    """The text of each filled cell in a row."""
    cells = []
    for cell in row:
        value = cell.find(f"{SPREADSHEET_NAMESPACE}v")
        if value is not None:
            cells.append(strings[int(value.text)] if cell.get("t") == "s" else value.text)
    return cells


def monthly_lms(rows: List[Dict[str, str]], first_month: int, last_month: int) -> List[List[float]]:
    """Pick the `[month, L, M, S]` rows of a table at whole months.

    Args:
        rows: A table as `spreadsheet_rows` reads it, keyed `Day` (the Standards) or `Month` (the Reference).
        first_month: The first month to keep.
        last_month: The last month to keep.

    Returns:
        One `[month, L, M, S]` row per month, the Standards' daily rows taken at the day nearest the month.
    """
    by_day = "Day" in rows[0]
    unit = "Day" if by_day else "Month"
    by_unit = {int(float(row[unit])): row for row in rows}
    picked = []
    for month in range(first_month, last_month + 1):
        key = round(month * DAYS_PER_MONTH) if by_day else month
        if key in by_unit:
            row = by_unit[key]
            picked.append([month, float(row["L"]), float(row["M"]), float(row["S"])])
    return picked


def _reference_path(source: Dict[str, object], sex: str) -> str:
    """The Reference file for one sex, whether the source names one pattern or one file per sex."""
    reference = source["reference"]
    return reference[sex] if isinstance(reference, dict) else reference.format(sex=sex)


def _file_name(indicator: str, sex: str, part: str) -> str:
    """The name a downloaded spreadsheet is saved under."""
    return f"{indicator}-{sex}-{part}.xlsx"


def download_list() -> List[Dict[str, str]]:
    """Every spreadsheet to download: its address and the file name to save it under."""
    return [{"url": f"{WHO_CDN}/{path}", "save_as": _file_name(indicator, sex, part)}
            for indicator, source in SOURCES.items() for sex in SEXES
            for part, path in (("standards", str(source["standards"]).format(sex=sex)),
                               ("reference", _reference_path(source, sex)))]


def _the_table(indicator: str, sex: str, tables_dir: Path, scratch: Path) -> List[List[float]]:
    """One indicator for one sex, from the Standards and then the Reference."""
    standards = spreadsheet_rows((tables_dir / _file_name(indicator, sex, "standards")).read_bytes(), scratch)
    reference = spreadsheet_rows((tables_dir / _file_name(indicator, sex, "reference")).read_bytes(), scratch)
    last = max(int(float(row["Month"])) for row in reference)
    return (monthly_lms(standards, 0, LAST_MONTH_OF_THE_STANDARDS)
            + monthly_lms(reference, LAST_MONTH_OF_THE_STANDARDS + 1, last))


def main() -> None:
    """List the downloads, or build the table file from them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls", action="store_true", help="print what to download and exit")
    parser.add_argument("--tables-dir", type=Path, help="folder holding the downloaded spreadsheets")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    if arguments.urls:
        print(json.dumps(download_list(), indent=1))
        return
    scratch = arguments.output.with_suffix(".xlsx.tmp")
    tables = {name: {sex: _the_table(name, sex, arguments.tables_dir, scratch) for sex in SEXES}
              for name in SOURCES}
    scratch.unlink(missing_ok=True)
    document = {"source": "WHO Child Growth Standards (0-5 years) and WHO Growth Reference (5-19 years), "
                          "LMS parameters at whole months", "columns": ["month", "L", "M", "S"], "tables": tables}
    arguments.output.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({name: {sex: len(rows) for sex, rows in by_sex.items()} for name, by_sex in tables.items()}))


if __name__ == "__main__":
    main()
