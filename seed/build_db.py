import pathlib
import sqlite3

SCRATCH = "scratch.db"
DB_PATH = "medagent.db"

SCHEMA = """
CREATE TABLE patients (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dob TEXT NOT NULL,
    condition TEXT NOT NULL
);
CREATE INDEX idx_patients_condition ON patients(condition);
"""

SEED_ROWS = [
    ("Jane Doe", "1984-03-11", "hypertension"),
    ("John Smith", "1972-08-24", "type 2 diabetes"),
    ("Amara Nwosu", "1990-01-05", "asthma"),
    ("Luis Ortega", "1958-11-30", "hypertension"),
    ("Mei Chen", "2001-06-17", "migraine"),
]


def main() -> None:
    pathlib.Path(SCRATCH).unlink(missing_ok=True)
    pathlib.Path(DB_PATH).unlink(missing_ok=True)

    conn = sqlite3.connect(SCRATCH)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO patients (name, dob, condition) VALUES (?, ?, ?)", SEED_ROWS
    )
    conn.commit()
    conn.execute("ANALYZE")  # stats must exist before VACUUM INTO copies them
    conn.execute("VACUUM INTO ?", (DB_PATH,))
    conn.close()
    pathlib.Path(SCRATCH).unlink()


if __name__ == "__main__":
    main()
