from __future__ import annotations

import time

import cv2

from .settings import settings


class Camera:
    def __init__(self, device: int | None = None, width: int | None = None, height: int | None = None, fps: int | None = None):
        self.device = settings.get("camera", "device") if device is None else device
        self.width = settings.get("camera", "width") if width is None else width
        self.height = settings.get("camera", "height") if height is None else height
        self.fps = settings.get("camera", "fps") if fps is None else fps
        self.brightness = settings.get("camera", "brightness", default=-1)
        self.exposure = settings.get("camera", "exposure", default=-1)
        self.cap: cv2.VideoCapture | None = None
        self.connected = False
        self.real_fps = 0.0
        self._last_frame_time = time.perf_counter()

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.device)
        if self.cap is None or not self.cap.isOpened():
            self.connected = False
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        if self.brightness is not None and float(self.brightness) >= 0:
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, float(self.brightness))
        if self.exposure is not None and float(self.exposure) >= 0:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        self.connected = True
        return True

    def read(self):
        if not self.connected or self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.connected = False
            return None
        now = time.perf_counter()
        dt = now - self._last_frame_time
        self._last_frame_time = now
        if dt > 0:
            self.real_fps = 1.0 / dt
        return frame

    def reconnect(self) -> bool:
        self.release()
        time.sleep(0.4)
        return self.open()

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        self.connected = False

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
