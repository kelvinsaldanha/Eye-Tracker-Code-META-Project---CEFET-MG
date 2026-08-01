from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from database.sample import EyeTrackingSample
from eye_tracker.face_data import FaceData


@dataclass(slots=True)
class CollectionResult:
    accepted: bool
    samples: list[EyeTrackingSample]
    mean_confidence: float
    std_x: float
    std_y: float
    reason: str = ""


class SampleCollector:
    def __init__(self, frames_per_point: int = 45, trim_ratio: float = 0.10, max_std: float = 0.030):
        self.frames_per_point = frames_per_point
        self.trim_ratio = trim_ratio
        self.max_std = max_std
        self.buffer: list[FaceData] = []
        self.stability_score = 0.0

    def start(self, stability_score: float = 0.0) -> None:
        self.buffer.clear()
        self.stability_score = float(stability_score)

    def add_frame(self, face: FaceData) -> bool:
        self.buffer.append(face)
        return len(self.buffer) >= self.frames_per_point

    def finalize(self, session_id: str, point_index: int, target: tuple[float, float]) -> CollectionResult:
        if len(self.buffer) < self.frames_per_point:
            return CollectionResult(False, [], 0.0, 0.0, 0.0, "not enough valid frames")
        faces = [face for face in self.buffer if self._usable_face(face)]
        if not faces:
            return CollectionResult(False, [], 0.0, 0.0, 0.0, "no frames with detectable iris")
        left = np.array([face.left_eye.iris for face in faces], dtype=np.float64)
        right = np.array([face.right_eye.iris for face in faces], dtype=np.float64)
        std_x = float(np.mean([np.std(left[:, 0]), np.std(right[:, 0])]))
        std_y = float(np.mean([np.std(left[:, 1]), np.std(right[:, 1])]))
        mean_conf = float(np.mean([face.confidence.overall for face in faces]))
        samples = [self._to_sample(face, session_id, point_index, target) for face in faces]
        return CollectionResult(True, samples, mean_conf, std_x, std_y)

    def _trim_outliers(self, faces: list[FaceData]) -> list[FaceData]:
        if len(faces) < 10:
            return faces[:]
        centers = np.array(
            [
                [
                    (face.left_eye.iris[0] + face.right_eye.iris[0]) / 2.0,
                    (face.left_eye.iris[1] + face.right_eye.iris[1]) / 2.0,
                ]
                for face in faces
                if face.left_eye.iris is not None and face.right_eye.iris is not None
            ],
            dtype=np.float64,
        )
        median = np.median(centers, axis=0)
        distances = np.linalg.norm(centers - median, axis=1)
        order = np.argsort(distances)
        trim = int(len(order) * self.trim_ratio)
        keep = order[: len(order) - trim] if trim > 0 else order
        return [faces[int(index)] for index in keep]

    def _to_sample(self, face: FaceData, session_id: str, point_index: int, target: tuple[float, float]) -> EyeTrackingSample:
        face_box = face.face_box or (0.0, 0.0, 0.0, 0.0)
        face_center = face.face_center or (0.0, 0.0)
        width = max(face_box[2] - face_box[0], 0.0)
        height = max(face_box[3] - face_box[1], 0.0)
        left_norm = face.left_eye.iris_normalized or (0.0, 0.0)
        right_norm = face.right_eye.iris_normalized or (0.0, 0.0)
        return EyeTrackingSample(
            session_id=session_id,
            point_index=point_index,
            timestamp=face.timestamp,
            screen_x=float(target[0]),
            screen_y=float(target[1]),
            left_iris_x=float(face.left_eye.iris[0]),
            left_iris_y=float(face.left_eye.iris[1]),
            right_iris_x=float(face.right_eye.iris[0]),
            right_iris_y=float(face.right_eye.iris[1]),
            left_iris_norm_x=float(left_norm[0]),
            left_iris_norm_y=float(left_norm[1]),
            right_iris_norm_x=float(right_norm[0]),
            right_iris_norm_y=float(right_norm[1]),
            left_iris_radius=float(face.left_eye.pupil_radius),
            right_iris_radius=float(face.right_eye.pupil_radius),
            ear_left=float(face.left_eye.ear),
            ear_right=float(face.right_eye.ear),
            yaw=float(face.head_pose.yaw),
            pitch=float(face.head_pose.pitch),
            roll=float(face.head_pose.roll),
            face_center_x=float(face_center[0]),
            face_center_y=float(face_center[1]),
            face_box_width=float(width),
            face_box_height=float(height),
            face_distance=float(1.0 / max(width * height, 1e-6)),
            confidence=float(face.confidence.overall),
            stability=float(self.stability_score),
        )

    @staticmethod
    def _usable_face(face: FaceData) -> bool:
        return (
            face.face_detected
            and face.left_eye.iris is not None
            and face.right_eye.iris is not None
        )
