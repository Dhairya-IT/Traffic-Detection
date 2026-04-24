import json
import sqlite3
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional


DEFAULT_VIOLATION_TYPES = [
    ("RED_LIGHT", "Crossing stop line on red light", 2000.0),
    ("SPEEDING", "Driving above configured speed limit", 1500.0),
    ("WRONG_LANE", "Driving outside allowed lane", 1000.0),
    ("NO_HELMET", "Motorcycle rider without helmet", 1000.0),
]


class TrafficDB:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_default_violations()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_registry (
                    plate_number TEXT PRIMARY KEY,
                    owner_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    vehicle_color TEXT NOT NULL,
                    vehicle_serial_no TEXT NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS violation_types (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT UNIQUE NOT NULL,
                    description TEXT NOT NULL,
                    fine_amount REAL NOT NULL
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS fines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    plate_number TEXT NOT NULL,
                    owner_name TEXT NOT NULL,
                    vehicle_serial_no TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    vehicle_color TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    violation_ids TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    dedupe_key TEXT
                )
                """
            )
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    vehicle_color TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    violation_ids TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    image_path TEXT,
                    dedupe_key TEXT
                )
                """
            )

            self._ensure_column(cursor, "fines", "dedupe_key", "TEXT")
            self._ensure_column(cursor, "alerts", "dedupe_key", "TEXT")

            cursor.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_fines_dedupe_key
                ON fines(dedupe_key)
                """
            )
            cursor.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_dedupe_key
                ON alerts(dedupe_key)
                """
            )
            conn.commit()

    @staticmethod
    def _ensure_column(cursor: sqlite3.Cursor, table_name: str, column_name: str, column_type: str) -> None:
        cursor.execute(f"PRAGMA table_info({table_name})")
        existing_columns = {row[1] for row in cursor.fetchall()}
        if column_name not in existing_columns:
            cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")

    @staticmethod
    def _make_dedupe_key(parts: Iterable[str]) -> str:
        normalized = "|".join(str(part).strip().upper() for part in parts)
        return hashlib.sha1(normalized.encode("utf-8")).hexdigest()

    def _seed_default_violations(self) -> None:
        with self._connect() as conn:
            cursor = conn.cursor()
            for code, description, fine_amount in DEFAULT_VIOLATION_TYPES:
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO violation_types (code, description, fine_amount)
                    VALUES (?, ?, ?)
                    """,
                    (code, description, fine_amount),
                )
            conn.commit()

    def upsert_vehicle_registry(
        self,
        plate_number: str,
        owner_name: str,
        model_name: str,
        vehicle_color: str,
        vehicle_serial_no: str,
    ) -> None:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO vehicle_registry (
                    plate_number, owner_name, model_name, vehicle_color, vehicle_serial_no
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(plate_number) DO UPDATE SET
                    owner_name = excluded.owner_name,
                    model_name = excluded.model_name,
                    vehicle_color = excluded.vehicle_color,
                    vehicle_serial_no = excluded.vehicle_serial_no
                """,
                (plate_number, owner_name, model_name, vehicle_color, vehicle_serial_no),
            )
            conn.commit()

    def get_vehicle_by_plate(self, plate_number: str) -> Optional[Dict[str, str]]:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM vehicle_registry WHERE plate_number = ?", (plate_number,)
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def create_fine(
        self,
        plate_number: str,
        owner_name: str,
        vehicle_serial_no: str,
        model_name: str,
        vehicle_color: str,
        camera_location: str,
        violation_ids: Iterable[str],
        frame_id: int,
    ) -> None:
        violation_list = sorted(set(str(v) for v in violation_ids))
        dedupe_key = self._make_dedupe_key(
            [plate_number, camera_location, ",".join(violation_list)]
        )

        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR IGNORE INTO fines (
                    created_at, plate_number, owner_name, vehicle_serial_no,
                    model_name, vehicle_color, camera_location, violation_ids, frame_id, dedupe_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    plate_number,
                    owner_name,
                    vehicle_serial_no,
                    model_name,
                    vehicle_color,
                    camera_location,
                    json.dumps(violation_list),
                    frame_id,
                    dedupe_key,
                ),
            )
            conn.commit()

    def create_alert(
        self,
        camera_location: str,
        model_name: str,
        vehicle_color: str,
        reason: str,
        violation_ids: Iterable[str],
        frame_id: int,
        image_path: Optional[str] = None,
    ) -> None:
        violation_list = sorted(set(str(v) for v in violation_ids))
        dedupe_key = self._make_dedupe_key(
            [camera_location, model_name, vehicle_color, reason, ",".join(violation_list)]
        )

        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR IGNORE INTO alerts (
                    created_at, camera_location, model_name, vehicle_color,
                    reason, violation_ids, frame_id, image_path, dedupe_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    camera_location,
                    model_name,
                    vehicle_color,
                    reason,
                    json.dumps(violation_list),
                    frame_id,
                    image_path,
                    dedupe_key,
                ),
            )
            conn.commit()
