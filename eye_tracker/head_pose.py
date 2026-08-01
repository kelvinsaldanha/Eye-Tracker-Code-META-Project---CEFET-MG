from __future__ import annotations

import cv2
import numpy as np

from .face_data import FaceData
from .indices import HEAD_POSE_LANDMARKS
from .settings import settings


MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (43.3, 32.7, -26.0),
        (-43.3, 32.7, -26.0),
        (28.9, -28.9, -24.1),
        (-28.9, -28.9, -24.1),
    ],
    dtype=np.float64,
)


class HeadPoseEstimator:
    def __init__(self):
        self.alpha = float(settings.get("head_pose", "filter_alpha"))
        self.previous: np.ndarray | None = None

    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected or len(face.landmarks) <= max(HEAD_POSE_LANDMARKS):
            face.head_pose.confidence = 0.0
            return face
        height, width = face.frame.shape[:2]
        image_points = np.array([[face.landmarks[i].x * width, face.landmarks[i].y * height] for i in HEAD_POSE_LANDMARKS], dtype=np.float64)
        camera = np.array([[width, 0, width / 2.0], [0, width, height / 2.0], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(MODEL_POINTS, image_points, camera, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            face.head_pose.confidence = 0.0
            return face
        angles = self._euler_from_rvec(rvec)
        if self.previous is None:
            smoothed = angles
        else:
            smoothed = self.alpha * angles + (1.0 - self.alpha) * self.previous
        self.previous = smoothed
        face.head_pose.yaw, face.head_pose.pitch, face.head_pose.roll = [float(v) for v in smoothed]
        face.head_pose.confidence = float(max(0.0, 1.0 - (abs(face.head_pose.yaw) + abs(face.head_pose.pitch)) / 90.0))
        return face

    @staticmethod
    def _euler_from_rvec(rvec) -> np.ndarray:
        rotation, _ = cv2.Rodrigues(rvec)
        projection = np.hstack((rotation, np.zeros((3, 1))))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(projection)
        pitch, yaw, roll = euler.flatten()
        return np.array([yaw, pitch, roll], dtype=np.float64)

