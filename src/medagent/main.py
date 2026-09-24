import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from medagent.appointments import router as appointments_router
from medagent.dispatch import router as emergency_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Opened and used only on the event loop thread; the default
    # check_same_thread=True guards against accidental threadpool use.
    app.state.db = sqlite3.connect("file:medagent.db?mode=ro&immutable=1", uri=True)
    app.state.db.execute("PRAGMA mmap_size=268435456")
    app.state.db.row_factory = sqlite3.Row
    yield
    app.state.db.close()


app = FastAPI(lifespan=lifespan)
app.include_router(emergency_router)
app.include_router(appointments_router)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/patients")
async def list_patients(request: Request, condition: str | None = None):
    if condition is not None:
        rows = request.app.state.db.execute(
            "SELECT * FROM patients WHERE condition = ?", (condition,)
        ).fetchall()
    else:
        rows = request.app.state.db.execute("SELECT * FROM patients").fetchall()
    return [dict(row) for row in rows]


@app.get("/patients/{patient_id}")
async def get_patient(request: Request, patient_id: int):
    row = request.app.state.db.execute(
        "SELECT * FROM patients WHERE id = ?", (patient_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="patient not found")
    return dict(row)
