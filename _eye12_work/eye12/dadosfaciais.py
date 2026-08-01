"""
face_data.py
------------

Estruturas utilizadas durante todo o pipeline de visão.

Este módulo define o objeto FaceData, que contém todas as
informações calculadas sobre um frame.

Todos os módulos do sistema recebem e retornam um FaceData.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

@dataclass(slots=True)
    class Landmark:
        """
        Representa um único landmark facial.
        """

        id: int

        x: float
        y: float
        z: float

        visibility: float = 1.0

        presence: float = 1.0

@dataclass(slots=True)
    class HeadPose:

        yaw: float = 0.0

        pitch: float = 0.0

        roll: float = 0.0

        confidence: float = 0.0
@dataclass(slots=True)
    class EyeState:

        ear: float = 0.0

        iris: tuple[float, float] | None = None

        pupil_radius: float = 0.0

        is_closed: bool = False

        confidence: float = 0.0
@dataclass(slots=True)
    class EyebrowState:

        distance: float = 0.0

        raised: bool = False
@dataclass(slots=True)
    class ScreenPosition:

        x: float = 0

        y: float = 0

        filtered_x: float = 0

        filtered_y: float = 0
@dataclass(slots=True)
    class Confidence:

        face: float = 0

        iris: float = 0

        head_pose: float = 0

        tracking: float = 0

        overall: float = 0
@dataclass
    class FaceData:
        """
        Representa um frame completo do pipeline.
        """

        # -------------------------------------------------
        # Frame original
        # -------------------------------------------------

        frame: np.ndarray

        timestamp: float

        frame_id: int

        # -------------------------------------------------
        # Detector
        # -------------------------------------------------

        landmarks: list[Landmark] = field(default_factory=list)

        face_detected: bool = False

        face_box: tuple[int, int, int, int] | None = None

        # -------------------------------------------------
        # Estados dos olhos
        # -------------------------------------------------

        left_eye: EyeState = field(default_factory=EyeState)

        right_eye: EyeState = field(default_factory=EyeState)

        # -------------------------------------------------
        # Cabeça
        # -------------------------------------------------

        head_pose: HeadPose = field(default_factory=HeadPose)

        # -------------------------------------------------
        # Sobrancelha
        # -------------------------------------------------

        eyebrow: EyebrowState = field(default_factory=EyebrowState)

        # -------------------------------------------------
        # Tela
        # -------------------------------------------------

        screen: ScreenPosition = field(default_factory=ScreenPosition)

        # -------------------------------------------------
        # Confiança
        # -------------------------------------------------

        confidence: Confidence = field(default_factory=Confidence)

        # -------------------------------------------------
        # Movimento
        # -------------------------------------------------

        gaze_velocity: float = 0

        blink_detected: bool = False

        double_blink: bool = False

        dragging: bool = False
        