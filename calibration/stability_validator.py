from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from eye_tracker.face_data import FaceData


@dataclass(slots=True)
class StabilityResult:
    stable: bool
    score: float
    reasons: list[str]


class StabilityValidator:
    def __init__(self, window_size: int = 20, min_confidence: float = 0.50):
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.frames: deque[FaceData] = deque(maxlen=window_size)

    def add_frame(self, face: FaceData) -> StabilityResult:
        self.frames.append(face)
        return self.evaluate()

    def clear(self) -> None:
        self.frames.clear()

    def evaluate(self) -> StabilityResult:
        reasons: list[str] = []
        if len(self.frames) < self.window_size:
            return StabilityResult(False, len(self.frames) / self.window_size * 0.35, ["warming up"])
        latest = self.frames[-1]
        if not latest.face_detected:
            reasons.append("face not detected")
        if latest.left_eye.iris is None or latest.right_eye.iris is None:
            reasons.append("iris not detected")
        if latest.confidence.overall < self.min_confidence:
            reasons.append("confidence too low")
        values = self._matrix()
        if values is None:
            reasons.append("insufficient numeric data")
            return StabilityResult(False, 0.0, reasons)
        std = np.std(values, axis=0)
        iris_std = float(np.mean(std[0:4]))
        pose_std = float(np.mean(std[4:7]))
        confidence_mean = float(np.mean(values[:, 7]))
        if iris_std > 0.012:
            reasons.append("iris unstable")
        if pose_std > 4.0:
            reasons.append("head pose unstable")
        score = 1.0
        score -= min(iris_std / 0.020, 1.0) * 0.45
        score -= min(pose_std / 8.0, 1.0) * 0.30
        score *= confidence_mean
        score = float(np.clip(score, 0.0, 1.0))
        return StabilityResult(len(reasons) == 0 and score >= 0.65, score, reasons)

    def _matrix(self) -> np.ndarray | None:
        rows = []
        for face in self.frames:
            if face.left_eye.iris is None or face.right_eye.iris is None:
                return None
            rows.append(
                [
                    face.left_eye.iris[0],
                    face.left_eye.iris[1],
                    face.right_eye.iris[0],
                    face.right_eye.iris[1],
                    face.head_pose.yaw,
                    face.head_pose.pitch,
                    face.head_pose.roll,
                    face.confidence.overall,
                ]
            )
        return np.array(rows, dtype=np.float64)

