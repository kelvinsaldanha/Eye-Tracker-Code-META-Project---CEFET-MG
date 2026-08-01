"""
iris_tracker.py
---------------

Responsável pelo rastreamento da íris.

Este módulo calcula:

- centro da íris
- raio
- abertura do olho
- posição normalizada
- velocidade
- confiança

Não estima o olhar.
"""

from __future__ import annotations

import math
import numpy as np

from vision.face_data import FaceData
    class IrisTracker:

    def __init__(self):

        self.prev_left = None

        self.prev_right = None

        self.alpha = 0.45
    def iris_center(self, face, indices):

    iris = [

        face.landmarks[i]

        for i in indices

    ]

    x = np.mean([p.x for p in iris])

    y = np.mean([p.y for p in iris])

    return np.array([x,y])
    def iris_radius(self, face, indices):

    iris = [

        face.landmarks[i]

        for i in indices

    ]

    center = self.iris_center(

        face,

        indices

    )

    dist = []

    for p in iris:

        d = math.sqrt(

            (p.x-center[0])**2 +

            (p.y-center[1])**2

        )

        dist.append(d)

    return np.mean(dist)
    def velocity(self,current,previous):

    if previous is None:

        return 0

    return np.linalg.norm(

        current-previous

    )
    def smooth(self,current,previous):

    if previous is None:

        return current

    return (

        self.alpha*current+

        (1-self.alpha)*previous

    )
    def normalize(self,iris,eye):

    xs=[p.x for p in eye]

    ys=[p.y for p in eye]

    xmin=min(xs)

    xmax=max(xs)

    ymin=min(ys)

    ymax=max(ys)

    nx=(iris[0]-xmin)/(xmax-xmin)

    ny=(iris[1]-ymin)/(ymax-ymin)

    return nx,ny
    def confidence(self,radius):

    if radius<0.001:

        return 0

    if radius>0.03:

        return 0.5

    return 1
    def process(self,face:FaceData):

    if not face.face_detected:

        return face

    left=self.iris_center(

        face,

        LEFT_IRIS

    )

    right=self.iris_center(

        face,

        RIGHT_IRIS

    )

    left=self.smooth(

        left,

        self.prev_left

    )

    right=self.smooth(

        right,

        self.prev_right

    )

    self.prev_left=left

    self.prev_right=right

    face.left_eye.iris=tuple(left)

    face.right_eye.iris=tuple(right)

    face.left_eye.pupil_radius=self.iris_radius(

        face,

        LEFT_IRIS

    )

    face.right_eye.pupil_radius=self.iris_radius(

        face,

        RIGHT_IRIS

    )

    face.left_eye.confidence=self.confidence(

        face.left_eye.pupil_radius

    )

    face.right_eye.confidence=self.confidence(

        face.right_eye.pupil_radius

    )

    return face
    
