from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .sample import EyeTrackingSample
from .statistics import DatasetStatistics
from .storage import SQLiteSampleStorage
from .validator import SampleValidator


class DatabaseManager:
    def __init__(self, root: str | Path = "dataset"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.root / "metadata.json"
        self.storage = SQLiteSampleStorage(self.root / "samples.sqlite")
        self.validator = SampleValidator()
        self.statistics = DatasetStatistics()
        self._ensure_metadata()

    def append_samples(self, samples: list[EyeTrackingSample]) -> tuple[int, list[str]]:
        valid: list[EyeTrackingSample] = []
        errors: list[str] = []
        for sample in samples:
            ok, sample_errors = self.validator.validate(sample)
            if ok:
                valid.append(sample)
            else:
                errors.extend(f"point {sample.point_index}: {error}" for error in sample_errors)
        inserted = self.storage.append_many(valid)
        if inserted:
            self.refresh_metadata()
        return inserted, errors

    def load_samples(self) -> list[dict]:
        return self.storage.fetch_all()

    def compute_statistics(self) -> dict:
        return self.statistics.compute(self.load_samples())

    def refresh_metadata(self) -> dict:
        now = self._now()
        metadata = self._read_metadata()
        metadata["total_samples"] = self.storage.count_samples()
        metadata["total_sessions"] = self.storage.count_sessions()
        metadata["last_update"] = now
        metadata["statistics"] = self.compute_statistics()
        self._write_metadata(metadata)
        return metadata

    def _ensure_metadata(self) -> None:
        if self.metadata_path.exists():
            return
        now = self._now()
        self._write_metadata(
            {
                "version": 1,
                "total_samples": 0,
                "total_sessions": 0,
                "created_at": now,
                "last_update": now,
                "statistics": {},
            }
        )

    def _read_metadata(self) -> dict:
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _write_metadata(self, metadata: dict) -> None:
        self.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

