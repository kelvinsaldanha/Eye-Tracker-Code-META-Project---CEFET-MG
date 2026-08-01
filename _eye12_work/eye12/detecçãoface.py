"""
detector.py
-----------

Detector facial baseado no MediaPipe FaceLandmarker.

Responsabilidades
-----------------
- Executar o MediaPipe.
- Detectar a face.
- Retornar landmarks.
- Informar a confiança da detecção.

Nenhum cálculo geométrico é realizado aqui.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks import python

from config.settings import settings


# ==========================================================
# Resultado da detecção
# ==========================================================

@dataclass
class FaceDetection:

    success: bool

    landmarks: list | None

    blendshapes: list | None

    transformation_matrix: list | None

    confidence: float


# ==========================================================
# Detector
# ==========================================================

class FaceDetector:

    def __init__(
        self,
        model_path: str = "models/face_landmarker.task"
    ):

        base_options = python.BaseOptions(
            model_asset_path=model_path
        )

        options = vision.FaceLandmarkerOptions(

            base_options=base_options,

            running_mode=vision.RunningMode.IMAGE,

            num_faces=1,

            output_face_blendshapes=True,

            output_facial_transformation_matrixes=True,

            min_face_detection_confidence=settings.get(
                "mediapipe",
                "min_face_detection_confidence"
            ),

            min_face_presence_confidence=settings.get(
                "mediapipe",
                "min_face_presence_confidence"
            ),

            min_tracking_confidence=settings.get(
                "mediapipe",
                "min_tracking_confidence"
            )
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            options
        )

    # =========================================================

    def detect(self, frame) -> FaceDetection:

        """
        Detecta uma face na imagem.
        """

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect(mp_image)

        if len(result.face_landmarks) == 0:

            return FaceDetection(
                success=False,
                landmarks=None,
                blendshapes=None,
                transformation_matrix=None,
                confidence=0.0
            )

        landmarks = result.face_landmarks[0]

        blend = None

        if result.face_blendshapes:

            blend = result.face_blendshapes[0]

        matrix = None

        if result.facial_transformation_matrixes:

            matrix = result.facial_transformation_matrixes[0]

        confidence = 1.0

        return FaceDetection(

            success=True,

            landmarks=landmarks,

            blendshapes=blend,

            transformation_matrix=matrix,

            confidence=confidence
        )