"""
landmarks.py
------------

Extração de características geométricas da face.

Responsabilidades
-----------------

• Distâncias
• Centros
• EAR
• Bounding Box
• Centro da Íris
• Centro da Face
• Medidas Faciais

Nenhuma decisão é tomada aqui.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from vision.face_data import FaceData
class LandmarkAnalyzer:

    def process(self, face: FaceData) -> FaceData:

        if not face.face_detected:

            return face

        self.compute_face_box(face)

        self.compute_eye_geometry(face)

        self.compute_iris(face)

        self.compute_eyebrow(face)

        self.compute_face_center(face)

        return face
    @staticmethod
        def distance(a, b):

            return math.sqrt(

                (a.x - b.x) ** 2 +

                (a.y - b.y) ** 2
            )
    @staticmethod
    def center(points):

        x = np.mean([p.x for p in points])

        y = np.mean([p.y for p in points])

        return x, y
    def compute_face_box(self, face):

        xs = [p.x for p in face.landmarks]

        ys = [p.y for p in face.landmarks]

        face.face_box = (

            min(xs),

            min(ys),

            max(xs),

            max(ys)
        )
    def compute_face_center(self, face):

        xs = [p.x for p in face.landmarks]

        ys = [p.y for p in face.landmarks]

        face.face_center = (

            np.mean(xs),

            np.mean(ys)
        )
    ##EAR - Eye Aspect Ratio    
    def ear(self, eye):

    A = self.distance(eye[1], eye[5])

    B = self.distance(eye[2], eye[4])

    C = self.distance(eye[0], eye[3])

    return (A + B) / (2 * C)
    def compute_eye_geometry(self, face):

    LEFT = [...]

    RIGHT = [...]

    left = [face.landmarks[i] for i in LEFT]

    right = [face.landmarks[i] for i in RIGHT]

    face.left_eye.ear = self.ear(left)

    face.right_eye.ear = self.ear(right)
##centro da íris
   def iris_center(self, indexes, face):

    iris = [

        face.landmarks[i]

        for i in indexes
    ]

    return self.center(iris)
    
    def compute_iris(self, face):

    LEFT_IRIS = [...]

    RIGHT_IRIS = [...]

    face.left_eye.iris = self.iris_center(

        LEFT_IRIS,

        face
    )

    face.right_eye.iris = self.iris_center(

        RIGHT_IRIS,

        face
    )
    ##distancia entre sobrancelhas e o nariz
    def compute_eyebrow(self, face):

    brow = face.landmarks[105]

    nose = face.landmarks[6]

    face.eyebrow.distance = self.distance(

        brow,

        nose
    )