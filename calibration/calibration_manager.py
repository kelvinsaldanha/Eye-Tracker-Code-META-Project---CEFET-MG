from __future__ import annotations

from enum import Enum

from database.database_manager import DatabaseManager
from eye_tracker.face_data import FaceData

from .calibration_session import CalibrationSession, CollectedPoint
from .sample_collector import CollectionResult, SampleCollector
from .stability_validator import StabilityResult, StabilityValidator
from .target_generator import TargetGenerator


class CalibrationState(str, Enum):
    IDLE = "idle"
    WAITING_FOR_USER = "waiting_for_user"
    CAPTURING = "capturing"
    POINT_REJECTED = "point_rejected"
    FINISHED = "finished"
    CANCELLED = "cancelled"


class CalibrationManager:
    def __init__(self, database: DatabaseManager, mode: str = "normal", frames_per_point: int = 45):
        self.database = database
        self.mode = mode
        self.targets = TargetGenerator()
        self.stability = StabilityValidator()
        self.collector = SampleCollector(frames_per_point=frames_per_point)
        self.session: CalibrationSession | None = None
        self.state = CalibrationState.IDLE
        self.current_index = 0
        self.last_stability = StabilityResult(False, 0.0, ["not started"])
        self.last_message = ""

    def start(self) -> CalibrationSession:
        points = self.targets.generate(self.mode)
        self.session = CalibrationSession(mode=self.mode, points=points)
        self.current_index = 0
        self.state = CalibrationState.WAITING_FOR_USER
        self.stability.clear()
        self.last_message = "Look at the target and press SPACE"
        return self.session

    def cancel(self) -> None:
        if self.session is not None:
            self.session.cancelled = True
        self.state = CalibrationState.CANCELLED

    def current_target(self) -> tuple[float, float] | None:
        if self.session is None or self.current_index >= len(self.session.points):
            return None
        return self.session.points[self.current_index]

    def update(self, face: FaceData) -> None:
        self.last_stability = self.stability.add_frame(face)
        if self.state != CalibrationState.CAPTURING:
            return
        done = self.collector.add_frame(face)
        if done:
            self._finish_capture()

    def request_capture(self) -> bool:
        if self.session is None or self.state not in (CalibrationState.WAITING_FOR_USER, CalibrationState.POINT_REJECTED):
            return False
        self.last_stability = self.stability.evaluate()
        self.collector.start(stability_score=self.last_stability.score)
        self.state = CalibrationState.CAPTURING
        self.last_message = "Capturing clean frames"
        return True

    def progress(self) -> dict:
        total = 0 if self.session is None else len(self.session.points)
        return {
            "state": self.state.value,
            "point_index": self.current_index + 1 if total else 0,
            "total_points": total,
            "remaining_points": max(total - self.current_index, 0),
            "stability_score": self.last_stability.score,
            "stability_reasons": self.last_stability.reasons,
            "message": self.last_message,
            "session": None if self.session is None else self.session.statistics(),
        }

    def _finish_capture(self) -> None:
        if self.session is None:
            return
        target = self.current_target()
        if target is None:
            return
        result = self.collector.finalize(self.session.session_id, self.current_index, target)
        if not result.accepted:
            self.session.rejected_points += 1
            self.state = CalibrationState.POINT_REJECTED
            self.last_message = result.reason
            return
        inserted, errors = self.database.append_samples(result.samples)
        if inserted == 0:
            self.session.rejected_points += 1
            self.state = CalibrationState.POINT_REJECTED
            self.last_message = "; ".join(errors) or "database rejected samples"
            return
        self.session.collected_points.append(
            CollectedPoint(
                point_index=self.current_index,
                screen_x=target[0],
                screen_y=target[1],
                sample_count=inserted,
                mean_confidence=result.mean_confidence,
                std_x=result.std_x,
                std_y=result.std_y,
            )
        )
        self.current_index += 1
        self.stability.clear()
        if self.current_index >= len(self.session.points):
            self.session.finished = True
            self.state = CalibrationState.FINISHED
            self.last_message = "Dataset collection finished"
        else:
            self.state = CalibrationState.WAITING_FOR_USER
            self.last_message = "Point saved. Look at the next target and press SPACE"
