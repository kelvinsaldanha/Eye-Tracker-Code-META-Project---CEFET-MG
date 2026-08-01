from __future__ import annotations

import time

from .calibration import Calibration
from .action_dispatcher import ActionDispatcher
from .confidence import ConfidenceEstimator
from .face_data import FaceData
from .face_detection import FaceDetector
from .gaze_estimation import GazeEstimator
from .geometry import FacialGeometry
from gestures import GestureManager
from .head_pose import HeadPoseEstimator
from .iris_tracking import IrisTracker
from .mouse_control import MouseController
from .preprocessing import Preprocessor


class EyeTrackingManager:
    def __init__(self, move_mouse: bool = False):
        self.preprocessor = Preprocessor()
        self.detector = FaceDetector()
        self.geometry = FacialGeometry()
        self.head_pose = HeadPoseEstimator()
        self.iris = IrisTracker()
        self.calibration = Calibration()
        self.calibration.load()
        self.gaze = GazeEstimator(self.calibration)
        self.confidence = ConfidenceEstimator()
        self.gestures = GestureManager()
        self.mouse = MouseController() if move_mouse else None
        self.actions = ActionDispatcher(self.mouse)
        self.frame_id = 0

    def process(self, frame) -> FaceData:
        self.frame_id += 1
        face = FaceData(frame=frame, timestamp=time.perf_counter(), frame_id=self.frame_id)
        face.processed_frame = self.preprocessor.process(frame)
        for stage in (self.detector, self.geometry, self.head_pose, self.iris, self.gaze, self.confidence, self.gestures):
            face = stage.process(face)
        face = self.actions.process(face)
        return face

    def close(self) -> None:
        if self.mouse is not None:
            self.mouse.release_all()
        self.detector.close()
