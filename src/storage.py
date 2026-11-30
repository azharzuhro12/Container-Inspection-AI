"""SQLite Audit Log Storage for Maritime Container Inspections.

Persists every gate-in/gate-out inspection (timestamp, BIC code, ISO 6346 status,
damage list, severity score, suitability status, and TOS gate action) to a local
SQLite database (`data/inspections.db`).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List


def determine_gate_action(suitability_status: str, iso6346_status: str) -> str:
    """Map inspection result to standard automated terminal gate workflow action."""
    if suitability_status == "Tidak Layak Muat":
        return "BLOCK_FOR_REPAIR"
    if suitability_status == "Perlu Inspeksi Manual" or iso6346_status != "VALID":
        return "EXCEPTION_DESK_REVIEW"
    return "AUTO_GATE_PASS"


class InspectionStore:
    """Lightweight SQLite repository for container inspection audit logs."""

    def __init__(self, db_path: str | Path = "data/inspections.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    media_type TEXT NOT NULL DEFAULT 'image',
                    bic_code TEXT NOT NULL,
                    iso6346_status TEXT NOT NULL,
                    damage_count INTEGER NOT NULL,
                    damages_json TEXT NOT NULL,
                    damage_area_ratio_pct REAL NOT NULL,
                    severity_score REAL NOT NULL,
                    suitability_status TEXT NOT NULL,
                    gate_action TEXT NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    detector_backend TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_record(self, payload: Dict[str, Any], media_type: str = "image") -> int:
        """Persist a single InspectionResult.to_dict() payload and return its row ID."""
        suitability = str(payload.get("suitability_status", "Perlu Inspeksi Manual"))
        iso_status = str(payload.get("iso6346_status", "UNREADABLE"))
        gate_action = str(payload.get("gate_action") or determine_gate_action(suitability, iso_status))

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO inspections (
                    timestamp, source, media_type, bic_code, iso6346_status,
                    damage_count, damages_json, damage_area_ratio_pct,
                    severity_score, suitability_status, gate_action,
                    inference_time_ms, detector_backend
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload.get("timestamp", "")),
                    str(payload.get("source", "unknown")),
                    str(media_type),
                    str(payload.get("bic_code", "UNREADABLE")),
                    iso_status,
                    int(payload.get("damage_count", 0)),
                    json.dumps(payload.get("damages", []), ensure_ascii=False),
                    float(payload.get("damage_area_ratio_pct", 0.0)),
                    float(payload.get("severity_score", 0.0)),
                    suitability,
                    gate_action,
                    float(payload.get("inference_time_ms", 0.0)),
                    str(payload.get("detector_backend", "unknown")),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def list_recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return most recent inspection records ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()

        records: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                damages = json.loads(d.pop("damages_json", "[]"))
            except json.JSONDecodeError:
                damages = []
            d["damages"] = damages
            d["damages_summary"] = (
                "; ".join(f"{x.get('class_name')}({x.get('confidence', 0):.2f})" for x in damages)
                or "none"
            )
            records.append(d)
        return records

    def get_summary_stats(self) -> Dict[str, int]:
        """Return aggregate counts by suitability status."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
            layak = conn.execute(
                "SELECT COUNT(*) FROM inspections WHERE suitability_status = 'Layak Muat'"
            ).fetchone()[0]
            manual = conn.execute(
                "SELECT COUNT(*) FROM inspections WHERE suitability_status = 'Perlu Inspeksi Manual'"
            ).fetchone()[0]
            tidak_layak = conn.execute(
                "SELECT COUNT(*) FROM inspections WHERE suitability_status = 'Tidak Layak Muat'"
            ).fetchone()[0]
        return {
            "total": int(total),
            "layak_muat": int(layak),
            "perlu_inspeksi_manual": int(manual),
            "tidak_layak_muat": int(tidak_layak),
        }

    def clear_all(self) -> None:
        """Delete all inspection history records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM inspections")
            conn.commit()

