"""Serve the cohort graph viewer and write reviewer edits back to src/data.

    python viz/server.py [--port 4173]

Cohort files are loaded once into memory at startup (they are large), mutated by
`edits.apply_ops`, and written back atomically on apply. Every apply first copies
the files it will touch into viz/backups/<timestamp>/ and appends a record to
viz/edits/audit.jsonl, so any batch can be traced and undone.

Endpoints
    GET  /api/raw/<cohort>/<mrn>   raw patient + EMR + session-seed slices (edit source)
    POST /api/preview              {cohort, mrn, ops} → dry-run summary, writes nothing
    POST /api/apply                {cohort, mrn, ops} → writes, returns summary + fresh graph
    GET  /api/state                loaded cohorts, file mtimes, pending backup count
Anything else is served as a static file from viz/.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import time
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import build_graph as bg
import edits

HERE = Path(__file__).resolve().parent
BACKUPS = HERE / "backups"
AUDIT = HERE / "edits" / "audit.jsonl"
KEEP_BACKUPS = 15


class Cohort:
    """One cohort's three files, held in memory with their on-disk mtimes."""

    def __init__(self, name: str, files: dict) -> None:
        self.name = name
        self.paths = {k: bg.resolve(v) for k, v in files.items()}
        self.data = {k: json.loads(p.read_text()) for k, p in self.paths.items()}
        self.mtimes = {k: p.stat().st_mtime for k, p in self.paths.items()}
        self.by_mrn = {p["mrn_no"]: p for p in self.data["patients"] if p.get("mrn_no")}

    def slices(self, mrn: str) -> tuple[dict, list, dict]:
        patient = self.by_mrn.get(mrn)
        if patient is None:
            raise edits.EditError(f"unknown patient {mrn}")
        return patient, self.data["emr"].setdefault(mrn, []), self.data["seeds"].setdefault(mrn, {})

    def stale(self) -> list[str]:
        """Files changed on disk since we loaded them — refuse to overwrite those."""
        return [k for k, p in self.paths.items() if p.stat().st_mtime != self.mtimes[k]]

    def write(self, keys: set[str]) -> tuple[list[str], str | None]:
        """Back up and atomically rewrite the named files. Returns (paths, backup dir)."""
        keys = [k for k in keys if k in self.paths]
        if not keys:
            return [], None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = BACKUPS / f"{stamp}-{self.name}"
        backup.mkdir(parents=True, exist_ok=True)
        written = []
        for k in keys:
            path = self.paths[k]
            shutil.copy2(path, backup / path.name)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(self.data[k], ensure_ascii=False, indent=2))
            os.replace(tmp, path)
            self.mtimes[k] = path.stat().st_mtime
            written.append(str(path.relative_to(bg.ROOT)))
        prune_backups()
        return written, str(backup.relative_to(bg.ROOT))


def prune_backups() -> None:
    dirs = sorted([d for d in BACKUPS.iterdir() if d.is_dir()], reverse=True)
    for d in dirs[KEEP_BACKUPS:]:
        shutil.rmtree(d, ignore_errors=True)


COHORTS: dict[str, Cohort] = {}


def load_cohorts() -> None:
    for name, files in bg.COHORTS.items():
        if all(bg.resolve(v) for v in files.values()):
            t = time.time()
            COHORTS[name] = Cohort(name, files)
            print(f"  loaded {name} ({len(COHORTS[name].by_mrn)} patients, {time.time() - t:.1f}s)")


def rebuild_patient(cohort: Cohort, mrn: str) -> dict:
    """Regenerate this patient's graph file and refresh their row in index.json."""
    patient, encounters, seed = cohort.slices(mrn)
    graph = bg.build_patient(patient, encounters, seed)
    out = bg.OUT / cohort.name
    (out / f"{mrn}.json").write_text(json.dumps(graph, separators=(",", ":")))

    index_path = out / "index.json"
    index = json.loads(index_path.read_text())
    row = {
        "id": mrn,
        "name": graph["name"],
        "age": patient.get("age"),
        "sex": patient.get("sex"),
        "tier": patient.get("tier"),
        "nationality": patient.get("nationality"),
        "consultation_type": patient.get("consultation_type"),
        "conditions": patient.get("medical_conditions") or [],
        "counts": graph["counts"],
        "tally": graph["tally"],
        "codes": sorted({i["code"] for i in graph["issues"]}),
        "discussion_types": sorted({
            seg.get("discussion_type") for s in (seed.get("sessions") or [])
            for seg in (s.get("segments") or []) if seg.get("discussion_type")}),
    }
    index["patients"] = [row if p["id"] == mrn else p for p in index["patients"]]
    index["totals"] = bg.index_totals(index["patients"])
    index["issue_codes"] = bg.index_codes(index["patients"])
    index_path.write_text(json.dumps(index, separators=(",", ":")))
    return graph


def audit(record: dict) -> None:
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT.open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter than the default access log
        if args and "api" in str(args[0]):
            super().log_message(fmt, *args)

    # ---- helpers ----
    def reply(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or "{}")

    def cohort_and_ops(self, data: dict) -> tuple[Cohort, str, list]:
        cohort = COHORTS.get(data.get("cohort"))
        if cohort is None:
            raise edits.EditError(f"unknown cohort {data.get('cohort')!r}")
        ops = data.get("ops") or []
        if not isinstance(ops, list) or not ops:
            raise edits.EditError("no ops supplied")
        return cohort, data.get("mrn"), ops

    # ---- routes ----
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            return self.reply({
                "cohorts": {
                    n: {"patients": len(c.by_mrn),
                        "files": {k: str(p.relative_to(bg.ROOT)) for k, p in c.paths.items()},
                        "stale": c.stale()}
                    for n, c in COHORTS.items()},
                "backups": len(list(BACKUPS.glob("*"))) if BACKUPS.exists() else 0,
            })
        if path.startswith("/api/raw/"):
            _, _, _, name, mrn = path.split("/", 4)
            cohort = COHORTS.get(name)
            if cohort is None or mrn not in cohort.by_mrn:
                return self.reply({"error": "not found"}, 404)
            patient, encounters, seed = cohort.slices(mrn)
            return self.reply({"patient": patient, "emr": encounters, "seed": seed})
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            data = self.body()
            cohort, mrn, ops = self.cohort_and_ops(data)
            patient, encounters, seed = cohort.slices(mrn)

            if path == "/api/preview":
                return self.reply({"summary": edits.preview(patient, encounters, seed, ops)})

            if path == "/api/apply":
                stale = cohort.stale()
                if stale:
                    return self.reply({"error": f"{', '.join(stale)} changed on disk since load; "
                                                "restart the server before applying"}, 409)
                # apply to copies first, so a failure part-way leaves memory untouched
                p2, e2, s2 = copy.deepcopy(patient), copy.deepcopy(encounters), copy.deepcopy(seed)
                summary = edits.apply_ops(p2, e2, s2, ops)
                patient.clear(); patient.update(p2)
                encounters[:] = e2
                seed.clear(); seed.update(s2)

                written, backup = cohort.write(set(summary.files))
                graph = rebuild_patient(cohort, mrn)
                record = {"ts": datetime.now(timezone.utc).isoformat(), "cohort": cohort.name,
                          "mrn": mrn, "ops": ops, "summary": summary.as_dict(),
                          "files": written, "backup": backup}
                audit(record)
                return self.reply({"summary": summary.as_dict(), "files": written,
                                   "backup": backup, "graph": graph})

            return self.reply({"error": "unknown endpoint"}, 404)

        except edits.EditError as e:
            return self.reply({"error": str(e)}, 400)
        except Exception as e:  # surface the real reason in the UI rather than a blank 500
            return self.reply({"error": f"{type(e).__name__}: {e}"}, 500)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=4173)
    args = ap.parse_args()

    if not (bg.OUT / "cohorts.json").exists():
        print("no graph data yet — running build_graph.py first")
        bg.main()
    print("loading cohort files…")
    load_cohorts()
    if not COHORTS:
        raise SystemExit("no cohort files found under src/data")

    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 partial(Handler, directory=str(HERE)))
    print(f"cohort graph editor on http://localhost:{args.port}  (edits write to src/data)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
