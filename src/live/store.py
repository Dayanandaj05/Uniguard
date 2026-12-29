"""Incident log (SQLite) and the clean-up of old evidence."""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Mapping

FIELDS = ("camera", "category", "module", "level", "started", "ended", "stream_start", "stream_end", "peak_score",
          "threshold", "person", "attribution", "reason", "evidence", "model_version", "review", "reviewed_at",
          "acknowledged_at", "status", "notified", "who", "settings", "checksums", "reviewer")
REVIEWS = ("confirmed", "false alarm")
JSON_FIELDS = ("evidence", "who", "settings", "checksums")


class IncidentStore:
    """One table of incidents; safe to use from several threads."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        (self.folder / "evidence").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "incidents.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS incidents (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                            + ", ".join(FIELDS) + ")")
            have = {r["name"] for r in self.db.execute("PRAGMA table_info(incidents)")}
            for name in FIELDS:  # a database from an older version gains the new columns
                if name not in have:
                    self.db.execute(f"ALTER TABLE incidents ADD COLUMN {name}")
            # every change ever made, in order; the database itself refuses to alter or remove a line
            self.db.execute("CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY AUTOINCREMENT, incident, at, changes)")
            for verb in ("UPDATE", "DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS history_no_{verb.lower()} BEFORE {verb} ON history "
                                "BEGIN SELECT RAISE(ABORT, 'history is append-only'); END")

    def _record(self, incident: int, values: Mapping[str, Any]) -> None:
        """Called with the lock held, inside the same transaction as the change itself."""
        self.db.execute("INSERT INTO history (incident, at, changes) VALUES (?, ?, ?)",
                        (incident, time.strftime("%Y-%m-%dT%H:%M:%S"), json.dumps(dict(values))))

    def history(self, incident: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.db.execute("SELECT at, changes FROM history WHERE incident = ? ORDER BY seq", (incident,)).fetchall()
        return [{"at": r["at"], "changes": json.loads(r["changes"])} for r in rows]

    def add(self, **values: Any) -> int:
        names = [n for n in values if n in FIELDS]
        if len(names) != len(values):
            raise KeyError(f"unknown incident field in {sorted(values)}")
        row = [json.dumps(values[n]) if n in JSON_FIELDS else values[n] for n in names]
        with self._lock, self.db:
            cursor = self.db.execute(f"INSERT INTO incidents ({', '.join(names)}) "
                                     f"VALUES ({', '.join('?' * len(names))})", row)
            self._record(int(cursor.lastrowid), values)
        return int(cursor.lastrowid)

    def update(self, incident: int, **values: Any) -> None:
        if not set(values) <= set(FIELDS):
            raise KeyError(f"unknown incident field in {sorted(values)}")
        row = [json.dumps(v) if n in JSON_FIELDS else v for n, v in values.items()]
        with self._lock, self.db:
            self.db.execute(f"UPDATE incidents SET {', '.join(f'{n} = ?' for n in values)} WHERE id = ?",
                            (*row, incident))
            self._record(incident, values)

    def _row(self, row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        for name in JSON_FIELDS:
            out[name] = json.loads(out[name]) if out[name] else {}
        return out

    def get(self, incident: int) -> dict[str, Any] | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM incidents WHERE id = ?", (incident,)).fetchone()
        return None if row is None else self._row(row)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def acknowledge(self, incident: int) -> bool:
        """The operator has seen it. The first time is kept; False if there is no such incident."""
        row = self.get(incident)
        if row is None:
            return False
        if not row["acknowledged_at"]:
            self.update(incident, acknowledged_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        return True

    def review(self, incident: int, verdict: str, reviewer: str = "") -> bool:
        """The operator's verdict. It is only recorded; no model or threshold ever changes because of it."""
        if verdict not in REVIEWS:
            raise ValueError(f"verdict must be one of {REVIEWS}")
        if not self.acknowledge(incident):
            return False
        self.update(incident, review=verdict, reviewed_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    reviewer=reviewer.strip()[:60] or "not named")
        return True

    def evidence_folder(self, incident: int) -> Path:
        return self.folder / "evidence" / f"incident_{incident}"

    def clean(self, max_age_days: float, max_total_mb: float, now: float | None = None) -> list[str]:
        """Delete evidence folders older than the age limit, then the oldest ones while over the size limit.

        The incident rows stay, so the history remains; only their video and images go.
        """
        now = time.time() if now is None else now
        folders = sorted((p for p in (self.folder / "evidence").iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        size = {p: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for p in folders}
        total, removed = sum(size.values()), []
        for p in folders:
            if now - p.stat().st_mtime > max_age_days * 86400 or total > max_total_mb * 1e6:
                shutil.rmtree(p, ignore_errors=True)
                total -= size[p]
                removed.append(p.name)
        return removed

    def clear(self) -> None:
        """Forget every incident and its evidence (demo reset only). Numbers go on, so nothing is confused."""
        with self._lock, self.db:
            self.db.execute("DELETE FROM incidents")
        for p in (self.folder / "evidence").iterdir():
            shutil.rmtree(p, ignore_errors=True)

    def used_mb(self) -> float:
        return sum(f.stat().st_size for f in self.folder.rglob("*") if f.is_file()) / 1e6

    def close(self) -> None:
        self.db.close()
