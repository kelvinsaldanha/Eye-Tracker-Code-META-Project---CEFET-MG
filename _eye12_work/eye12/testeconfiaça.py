"""
confidence.py
-------------

Estimador de confiança do pipeline.

Este módulo avalia a qualidade de cada frame e gera
uma pontuação entre 0.0 e 1.0.

Nenhuma decisão é tomada aqui.
"""

from __future__ import annotations

import numpy as np

from vision.face_data import FaceData

    class ConfidenceEstimator:

        def __init__(self):

            self.previous_confidence = 1.0

            self.max_velocity = 0.05
        def face_score(self, face):

            if not face.face_detected:

                return 0.0

            return 1.0
        def iris_score(self, face):

        left = face.left_eye.confidence

        right = face.right_eye.confidence

        return (left + right) / 2
        def head_pose_score(self, face):

        return face.head_pose.confidence
        def motion_score(self, face):

        velocity = face.gaze_velocity

        if velocity >= self.max_velocity:

            return 0.4

        return 1.0
        def blink_score(self, face):

        if face.left_eye.is_closed:

            return 0.0

        if face.right_eye.is_closed:

            return 0.0

        return 1.0
        def temporal_score(self, current):

        alpha = 0.2

        self.previous_confidence = (

            alpha * current +

            (1 - alpha) * self.previous_confidence

        )

        return self.previous_confidence
        def combine(

        self,

        face_score,

        iris_score,

        head_score,

        blink_score,

        motion_score

        ):

        return (

            face_score * 0.30 +

            iris_score * 0.30 +

            head_score * 0.15 +

            blink_score * 0.15 +

            motion_score * 0.10

        )
        ###processo principal
        def process(self, face: FaceData):

        face_c = self.face_score(face)

        iris_c = self.iris_score(face)

        head_c = self.head_pose_score(face)

        blink_c = self.blink_score(face)

        motion_c = self.motion_score(face)

        overall = self.combine(

            face_c,

            iris_c,

            head_c,

            blink_c,

            motion_c

        )

        overall = self.temporal_score(overall)

        face.confidence.face = face_c

        face.confidence.iris = iris_c

        face.confidence.head_pose = head_c

        face.confidence.tracking = motion_c

        face.confidence.overall = overall

        return face
        