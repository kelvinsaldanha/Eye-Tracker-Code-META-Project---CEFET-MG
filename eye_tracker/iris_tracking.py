from __future__ import annotations

import math

import numpy as np

from .face_data import FaceData
from .indices import LEFT_EYE_OUTLINE, LEFT_IRIS, RIGHT_EYE_OUTLINE, RIGHT_IRIS


class IrisTracker:
    def __init__(self, alpha: float = 0.45):
        self.alpha = alpha
        self.prev_left: np.ndarray | None = None
        self.prev_right: np.ndarray | None = None

    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected or len(face.landmarks) < 478:
            face.left_eye.confidence = 0.0
            face.right_eye.confidence = 0.0
            return face
        left = self._smooth(self._center(face, LEFT_IRIS), self.prev_left)
        right = self._smooth(self._center(face, RIGHT_IRIS), self.prev_right)
        face.left_eye.velocity = self._velocity(left, self.prev_left)
        face.right_eye.velocity = self._velocity(right, self.prev_right)
        self.prev_left = left
        self.prev_right = right
        face.left_eye.iris = tuple(float(v) for v in left)
        face.right_eye.iris = tuple(float(v) for v in right)
        face.left_eye.pupil_radius = self._radius(face, LEFT_IRIS, left)
        face.right_eye.pupil_radius = self._radius(face, RIGHT_IRIS, right)
        face.left_eye.iris_normalized = self._normalize(face, left, LEFT_EYE_OUTLINE)
        face.right_eye.iris_normalized = self._normalize(face, right, RIGHT_EYE_OUTLINE)
        face.left_eye.confidence = self._confidence(face.left_eye.pupil_radius, face.left_eye.iris_normalized)
        face.right_eye.confidence = self._confidence(face.right_eye.pupil_radius, face.right_eye.iris_normalized)
        return face

    def _center(self, face: FaceData, indices: list[int]) -> np.ndarray:
        points = [face.landmarks[i] for i in indices]
        return np.array([np.mean([p.x for p in points]), np.mean([p.y for p in points])], dtype=np.float64)

    def _radius(self, face: FaceData, indices: list[int], center: np.ndarray) -> float:
        distances = [math.hypot(face.landmarks[i].x - center[0], face.landmarks[i].y - center[1]) for i in indices]
        return float(np.mean(distances))

    def _smooth(self, current: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
        if previous is None:
            return current
        return self.alpha * current + (1.0 - self.alpha) * previous

    @staticmethod
    def _velocity(current: np.ndarray, previous: np.ndarray | None) -> float:
        if previous is None:
            return 0.0
        return float(np.linalg.norm(current - previous))

    @staticmethod
    def _normalize(face: FaceData, iris: np.ndarray, eye_indices: list[int]) -> tuple[float, float]:
        xs = [face.landmarks[i].x for i in eye_indices]
        ys = [face.landmarks[i].y for i in eye_indices]
        width = max(max(xs) - min(xs), 1e-6)
        height = max(max(ys) - min(ys), 1e-6)
        return (float(np.clip((iris[0] - min(xs)) / width, 0.0, 1.0)), float(np.clip((iris[1] - min(ys)) / height, 0.0, 1.0)))

    @staticmethod
    def _confidence(radius: float, normalized: tuple[float, float] | None) -> float:
        if normalized is None or radius <= 0.0005:
            return 0.0
        if radius > 0.035:
            return 0.5
        edge_penalty = max(abs(normalized[0] - 0.5), abs(normalized[1] - 0.5))
        return float(np.clip(1.0 - edge_penalty * 0.8, 0.25, 1.0))

