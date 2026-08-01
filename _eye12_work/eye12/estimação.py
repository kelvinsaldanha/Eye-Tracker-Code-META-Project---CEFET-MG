"""
gaze_estimator.py
-----------------

Estimador do olhar.

Responsabilidades
-----------------

• Calcular direção do olhar
• Compensar movimento da cabeça
• Aplicar calibração
• Converter para coordenadas da tela

Não move o cursor.
"""

from __future__ import annotations

import numpy as np

from config.settings import settings
from vision.face_data import FaceData

class GazeEstimator:

    def __init__(self):

        self.yaw_coeff = settings.get(
            "head_pose",
            "yaw_coeff"
        )

        self.pitch_coeff = settings.get(
            "head_pose",
            "pitch_coeff"
        )

        self.roll_coeff = settings.get(
            "head_pose",
            "roll_coeff"
        )

    def eye_center(self, face):

    left = np.array(face.left_eye.iris)

    right = np.array(face.right_eye.iris)

    return (left + right) / 2

    def compensate_head(self, point, face):

    x = point[0]

    y = point[1]

    x -= face.head_pose.yaw * self.yaw_coeff

    y -= face.head_pose.pitch * self.pitch_coeff

    return np.array([x, y])

    def map_to_screen(self, point):

    x = point[0]

    y = point[1]

    return np.array([

        np.clip(x,0,1),

        np.clip(y,0,1)

    ])
    def apply_calibration(self, point):

    return point
    ##Processo:
    def process(self, face: FaceData):

    if not face.face_detected:

        return face

    point = self.eye_center(face)

    point = self.compensate_head(

        point,

        face

    )

    point = self.apply_calibration(point)

    point = self.map_to_screen(point)

    face.screen.x = point[0]

    face.screen.y = point[1]

    return face
    