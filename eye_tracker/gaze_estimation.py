from __future__ import annotations

import numpy as np

from .calibration import Calibration
from .face_data import FaceData
from .settings import settings


class GazeEstimator:
    def __init__(self, calibration: Calibration | None = None):
        self.calibration = calibration
        self.previous: np.ndarray | None = None
        self.calibrated_face_box: tuple[float, float, float, float] | None = None
        self.yaw_coeff = float(settings.get("head_pose", "yaw_coeff"))
        self.pitch_coeff = float(settings.get("head_pose", "pitch_coeff"))

    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected or face.left_eye.iris is None or face.right_eye.iris is None:
            return face
        if self.calibrated_face_box is None and face.face_box is not None:
            self.calibrated_face_box = face.face_box
        point = self._face_box_mapping(face) if settings.get("cursor", "mapping") == "face_box" else self._eye_mapping(face)
        point = np.clip(point, 0.0, 1.0)
        face.gaze_raw = (float(point[0]), float(point[1]))
        if self.calibration is not None:
            point = self.calibration.predict(point)
        point = np.clip(point, 0.0, 1.0)
        if self.previous is not None:
            face.gaze_velocity = float(np.linalg.norm(point - self.previous))
        self.previous = point
        face.screen.x = float(point[0])
        face.screen.y = float(point[1])
        return face

    def recalibrate(self, face: FaceData) -> None:
        if face.face_box is not None:
            self.calibrated_face_box = face.face_box
            self.previous = None

    def _eye_mapping(self, face: FaceData) -> np.ndarray:
        if face.left_eye.iris_normalized is None or face.right_eye.iris_normalized is None:
            return np.array([face.screen.x, face.screen.y], dtype=np.float64)
        point = (np.array(face.left_eye.iris_normalized) + np.array(face.right_eye.iris_normalized)) / 2.0
        point[0] -= face.head_pose.yaw * self.yaw_coeff
        point[1] -= face.head_pose.pitch * self.pitch_coeff
        return point

    def _face_box_mapping(self, face: FaceData) -> np.ndarray:
        box = self.calibrated_face_box or face.face_box
        if box is None:
            return np.array([0.5, 0.5], dtype=np.float64)
        iris = (np.array(face.left_eye.iris) + np.array(face.right_eye.iris)) / 2.0
        xmin, ymin, xmax, ymax = box
        width = max(xmax - xmin, 1e-6)
        height = max(ymax - ymin, 1e-6)
        center_x = xmin + width / 2.0
        center_y = ymin + height / 2.0
        sensitivity = float(settings.get("cursor", "sensitivity"))
        x = 0.5 + ((iris[0] - center_x) / width) * sensitivity
        y = 0.5 + ((iris[1] - center_y) / height) * sensitivity
        return np.array([x, y], dtype=np.float64)
