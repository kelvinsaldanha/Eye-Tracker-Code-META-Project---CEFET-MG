"""
head_pose.py
------------

Estimativa da pose da cabeça.

Responsabilidades
-----------------

• Resolver PnP
• Calcular yaw
• Calcular pitch
• Calcular roll
• Filtrar os ângulos
• Calcular confiança

Nenhum cálculo de gaze é realizado aqui.
"""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import settings
from vision.face_data import FaceData

    class HeadPoseEstimator:

    def __init__(self):

        self.alpha = settings.get(
            "head_pose",
            "filter_alpha"
        )

        self.prev_yaw = 0

        self.prev_pitch = 0

        self.prev_roll = 0
    MODEL_POINTS = np.array([

    (0.0, 0.0, 0.0),

    (0.0, -63.6, -12.5),

    (-43.3, 32.7, -26),

    (43.3, 32.7, -26),

    (-28.9, -28.9, -24),

    (28.9, -28.9, -24)

        ], dtype=np.float32)

    LANDMARKS = [

        1,

        152,

        263,

        33,

        287,

        57

    ]
    def build_camera_matrix(self, width, height):

    focal = width

    return np.array([

        [focal,0,width/2],

        [0,focal,height/2],

        [0,0,1]

    ], dtype=np.float64)
    def image_points(self, face):

    h,w = face.frame.shape[:2]

    pts = []

    for idx in LANDMARKS:

        lm = face.landmarks[idx]

        pts.append([

            lm.x*w,

            lm.y*h

        ])

    return np.array(

        pts,

        dtype=np.float64

    )
    def solve(self, face):

    h,w = face.frame.shape[:2]

    camera = self.build_camera_matrix(

        w,

        h

    )

    dist = np.zeros((4,1))

    success, rvec, tvec = cv2.solvePnP(

        MODEL_POINTS,

        self.image_points(face),

        camera,

        dist,

        flags=cv2.SOLVEPNP_ITERATIVE

    )

    return success, rvec, tvec
    def euler(self, rvec):

    R,_ = cv2.Rodrigues(rvec)

    sy = np.sqrt(

        R[0,0]**2 +

        R[1,0]**2

    )

    singular = sy < 1e-6

    if not singular:

        pitch = np.arctan2(

            R[2,1],

            R[2,2]

        )

        yaw = np.arctan2(

            -R[2,0],

            sy

        )

        roll = np.arctan2(

            R[1,0],

            R[0,0]

        )

    else:

        pitch = np.arctan2(

            -R[1,2],

            R[1,1]

        )

        yaw = np.arctan2(

            -R[2,0],

            sy

        )

        roll = 0

    return np.degrees(

        [yaw,pitch,roll]

    )
    ##EMA?
    def smooth(self,yaw,pitch,roll):

    self.prev_yaw = (

        self.alpha*yaw +

        (1-self.alpha)*self.prev_yaw

    )

    self.prev_pitch = (

        self.alpha*pitch +

        (1-self.alpha)*self.prev_pitch

    )

    self.prev_roll = (

        self.alpha*roll +

        (1-self.alpha)*self.prev_roll

    )

    return (

        self.prev_yaw,

        self.prev_pitch,

        self.prev_roll

    )
    ##processo principal
    def process(self, face:FaceData):

    if not face.face_detected:

        return face

    success,rvec,tvec = self.solve(face)

    if not success:

        return face

    yaw,pitch,roll = self.euler(rvec)

    yaw,pitch,roll = self.smooth(

        yaw,

        pitch,

        roll

    )

    face.head_pose.yaw = yaw

    face.head_pose.pitch = pitch

    face.head_pose.roll = roll

    face.head_pose.confidence = 1.0

    return face
    