from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .face_data import FaceData, Landmark
from .settings import settings


class FaceDetector:
    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path or settings.get("mediapipe", "model_path"))
        self._detector = None
        if self.model_path.exists():
            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=settings.get("mediapipe", "max_num_faces"),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                min_face_detection_confidence=settings.get("mediapipe", "min_detection_confidence"),
                min_face_presence_confidence=settings.get("mediapipe", "min_detection_confidence"),
                min_tracking_confidence=settings.get("mediapipe", "min_tracking_confidence"),
            )
            self._detector = vision.FaceLandmarker.create_from_options(options)

    def process(self, face: FaceData) -> FaceData:
        frame = face.processed_frame if face.processed_frame is not None else face.frame
        if frame is None or frame.size == 0:
            return face
        if self._detector is None:
            face.face_detected = False
            face.confidence.face = 0.0
            return face
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)
        face.raw_result = result
        if not result.face_landmarks:
            face.face_detected = False
            face.landmarks.clear()
            return face
        landmarks = result.face_landmarks[0]
        face.landmarks = [
            Landmark(
                i,
                self._number(lm.x),
                self._number(lm.y),
                self._number(lm.z),
                self._number(getattr(lm, "visibility", None), 1.0),
                self._number(getattr(lm, "presence", None), 1.0),
            )
            for i, lm in enumerate(landmarks)
        ]
        face.face_detected = len(face.landmarks) >= 478
        face.confidence.face = 1.0 if face.face_detected else 0.0
        return face

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()

    @staticmethod
    def _number(value, default: float = 0.0) -> float:
        if value is None:
            return default
        return float(value)
