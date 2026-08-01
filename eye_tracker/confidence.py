from __future__ import annotations

import numpy as np

from .face_data import FaceData


class ConfidenceEstimator:
    def __init__(self):
        self.previous = 0.0

    def process(self, face: FaceData) -> FaceData:
        face_score = 1.0 if face.face_detected else 0.0
        iris_score = (face.left_eye.confidence + face.right_eye.confidence) / 2.0
        head_score = face.head_pose.confidence
        blink_score = 0.0 if face.left_eye.is_closed or face.right_eye.is_closed else 1.0
        motion_score = 1.0 - min(face.gaze_velocity / 0.08, 1.0) * 0.6
        current = 0.30 * face_score + 0.30 * iris_score + 0.15 * head_score + 0.15 * blink_score + 0.10 * motion_score
        self.previous = 0.25 * current + 0.75 * self.previous
        face.confidence.face = float(np.clip(face_score, 0.0, 1.0))
        face.confidence.iris = float(np.clip(iris_score, 0.0, 1.0))
        face.confidence.head_pose = float(np.clip(head_score, 0.0, 1.0))
        face.confidence.tracking = float(np.clip(motion_score, 0.0, 1.0))
        face.confidence.overall = float(np.clip(self.previous, 0.0, 1.0))
        return face

