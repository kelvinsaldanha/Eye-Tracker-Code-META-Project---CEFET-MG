from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass(slots=True)
class CollectedPoint:
    point_index: int
    screen_x: float
    screen_y: float
    sample_count: int
    mean_confidence: float
    std_x: float
    std_y: float


@dataclass(slots=True)
class CalibrationSession:
    mode: str
    session_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    points: list[tuple[float, float]] = field(default_factory=list)
    collected_points: list[CollectedPoint] = field(default_factory=list)
    rejected_points: int = 0
    finished: bool = False
    cancelled: bool = False

    @property
    def total_samples(self) -> int:
        return sum(point.sample_count for point in self.collected_points)

    def statistics(self) -> dict:
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "created_at": self.created_at,
            "total_points": len(self.points),
            "collected_points": len(self.collected_points),
            "rejected_points": self.rejected_points,
            "total_samples": self.total_samples,
            "finished": self.finished,
            "cancelled": self.cancelled,
        }

