from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from .sample import SAMPLE_FIELDS, EyeTrackingSample


class SQLiteSampleStorage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _init_db(self) -> None:
        columns = [
            "id INTEGER PRIMARY KEY AUTOINCREMENT",
            "session_id TEXT NOT NULL",
            "point_index INTEGER NOT NULL",
            "timestamp REAL NOT NULL",
            "screen_x REAL NOT NULL",
            "screen_y REAL NOT NULL",
            "left_iris_x REAL NOT NULL",
            "left_iris_y REAL NOT NULL",
            "right_iris_x REAL NOT NULL",
            "right_iris_y REAL NOT NULL",
            "left_iris_norm_x REAL NOT NULL",
            "left_iris_norm_y REAL NOT NULL",
            "right_iris_norm_x REAL NOT NULL",
            "right_iris_norm_y REAL NOT NULL",
            "left_iris_radius REAL NOT NULL",
            "right_iris_radius REAL NOT NULL",
            "ear_left REAL NOT NULL",
            "ear_right REAL NOT NULL",
            "yaw REAL NOT NULL",
            "pitch REAL NOT NULL",
            "roll REAL NOT NULL",
            "face_center_x REAL NOT NULL",
            "face_center_y REAL NOT NULL",
            "face_box_width REAL NOT NULL",
            "face_box_height REAL NOT NULL",
            "face_distance REAL NOT NULL",
            "confidence REAL NOT NULL",
            "stability REAL NOT NULL DEFAULT 0.0",
        ]
        with self._connect() as conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS samples ({', '.join(columns)})")
            self._migrate_schema(conn)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_session ON samples(session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_target ON samples(screen_x, screen_y)")

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(samples)").fetchall()}
        if "stability" not in columns:
            conn.execute("ALTER TABLE samples ADD COLUMN stability REAL NOT NULL DEFAULT 0.0")

    def append_many(self, samples: Iterable[EyeTrackingSample]) -> int:
        rows = [tuple(sample.to_dict()[field] for field in SAMPLE_FIELDS) for sample in samples]
        if not rows:
            return 0
        placeholders = ", ".join(["?"] * len(SAMPLE_FIELDS))
        fields = ", ".join(SAMPLE_FIELDS)
        with self._connect() as conn:
            conn.executemany(f"INSERT INTO samples ({fields}) VALUES ({placeholders})", rows)
        return len(rows)

    def count_samples(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])

    def count_sessions(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(DISTINCT session_id) FROM samples").fetchone()[0])

    def fetch_all(self) -> list[dict[str, float | int | str]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(f"SELECT {', '.join(SAMPLE_FIELDS)} FROM samples").fetchall()
        return [dict(row) for row in rows]
