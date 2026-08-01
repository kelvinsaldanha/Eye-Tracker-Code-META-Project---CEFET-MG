from __future__ import annotations

import math

import numpy as np

from .face_data import FaceData
from .indices import LEFT_EYE, LEFT_EYEBROW, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, NOSE_TIP, RIGHT_EYE, RIGHT_EYEBROW
from .settings import settings


class FacialGeometry:
    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected or not face.landmarks:
            return face
        self._face_box(face)
        face.left_eye.ear = self.eye_aspect_ratio(face, LEFT_EYE)
        face.right_eye.ear = self.eye_aspect_ratio(face, RIGHT_EYE)
        threshold = float(settings.get("gestures", "ear_closed"))
        face.left_eye.is_closed = face.left_eye.ear < threshold
        face.right_eye.is_closed = face.right_eye.ear < threshold
        self._eyebrow_geometry(face)
        self._mouth_geometry(face)
        return face

    @staticmethod
    def distance(a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    @staticmethod
    def center(points) -> tuple[float, float]:
        return float(np.mean([p.x for p in points])), float(np.mean([p.y for p in points]))

    def eye_aspect_ratio(self, face: FaceData, indices: list[int]) -> float:
        try:
            eye = [face.landmarks[i] for i in indices]
        except IndexError:
            return 0.0
        horizontal = self.distance(eye[0], eye[3])
        if horizontal <= 1e-8:
            return 0.0
        vertical_a = self.distance(eye[1], eye[5])
        vertical_b = self.distance(eye[2], eye[4])
        return float((vertical_a + vertical_b) / (2.0 * horizontal))

    def _face_box(self, face: FaceData) -> None:
        xs = [p.x for p in face.landmarks]
        ys = [p.y for p in face.landmarks]
        face.face_box = (min(xs), min(ys), max(xs), max(ys))
        face.face_center = ((face.face_box[0] + face.face_box[2]) / 2.0, (face.face_box[1] + face.face_box[3]) / 2.0)

    def _eyebrow_geometry(self, face: FaceData) -> None:
        if len(face.landmarks) <= max(LEFT_EYEBROW + RIGHT_EYEBROW + [NOSE_TIP]):
            return
        height = face.frame.shape[0]
        left_y = float(np.mean([face.landmarks[i].y * height for i in LEFT_EYEBROW]))
        right_y = float(np.mean([face.landmarks[i].y * height for i in RIGHT_EYEBROW]))
        brow_y = (left_y + right_y) / 2.0
        nose_y = face.landmarks[NOSE_TIP].y * height
        face.eyebrow.brow_nose_distance_px = float(nose_y - brow_y)

    def _mouth_geometry(self, face: FaceData) -> None:
        if len(face.landmarks) <= max(MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT):
            return
        vertical = self.distance(face.landmarks[MOUTH_TOP], face.landmarks[MOUTH_BOTTOM])
        horizontal = max(self.distance(face.landmarks[MOUTH_LEFT], face.landmarks[MOUTH_RIGHT]), 1e-6)
        face.mouth.open_ratio = float(vertical / horizontal)
        face.smile.ratio = float(horizontal)
