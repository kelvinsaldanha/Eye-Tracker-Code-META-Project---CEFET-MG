from __future__ import annotations

import math

import numpy as np

from .face_data import FaceData
from .face_data import GestureEvent
from .settings import settings


def _log(message: str) -> None:
    if bool(settings.get("gestures", "debug_logs", default=True)):
        print(message)


class MouseController:
    def __init__(self):
        import pyautogui

        pyautogui.FAILSAFE = False
        self.pyautogui = pyautogui
        self.screen_width, self.screen_height = pyautogui.size()
        self.prev_x = self.screen_width / 2.0
        self.prev_y = self.screen_height / 2.0
        self.dragging = False
        self.frozen = False

    def process(self, face: FaceData) -> FaceData:
        if self.frozen:
            return face
        if not settings.get("cursor", "enabled") or face.confidence.overall < float(settings.get("cursor", "confidence_threshold")):
            return face
        target_x = float(np.clip(face.screen.x, 0.0, 1.0)) * self.screen_width
        target_y = float(np.clip(face.screen.y, 0.0, 1.0)) * self.screen_height
        x, y = self._filter(target_x, target_y)
        self.pyautogui.moveTo(int(x), int(y), _pause=False)
        face.screen.filtered_x = x / self.screen_width
        face.screen.filtered_y = y / self.screen_height
        self.prev_x, self.prev_y = x, y
        return face

    def click(self, button: str) -> None:
        self.pyautogui.click(button=button)

    def double_click(self) -> None:
        self.pyautogui.doubleClick(button="left", interval=0.05)

    def drag_start(self) -> None:
        _log("[MouseController] drag_start()")
        if not self.dragging:
            self.dragging = True
            _log("[MouseController] mouseDown()")
            self.pyautogui.mouseDown(button="left")

    def drag_stop(self) -> None:
        _log("[MouseController] drag_stop()")
        if self.dragging:
            self.dragging = False
            _log("[MouseController] mouseUp()")
            self.pyautogui.mouseUp(button="left")

    def scroll(self, amount: int) -> None:
        self.pyautogui.scroll(amount)

    def hotkey(self, *keys: str) -> None:
        self.pyautogui.hotkey(*keys)

    def toggle_freeze(self) -> None:
        self.frozen = not self.frozen

    def release_all(self) -> None:
        if self.dragging:
            self.pyautogui.mouseUp(button="left")
            self.dragging = False

    def _filter(self, x: float, y: float) -> tuple[float, float]:
        dx = x - self.prev_x
        dy = y - self.prev_y
        distance = math.hypot(dx, dy)
        if distance < float(settings.get("cursor", "dead_zone_px")):
            return self.prev_x, self.prev_y
        if distance < float(settings.get("cursor", "mid_speed_px")):
            alpha = float(settings.get("cursor", "alpha_min"))
        elif distance < float(settings.get("cursor", "fast_speed_px")):
            alpha = float(settings.get("cursor", "alpha_mid"))
        else:
            alpha = float(settings.get("cursor", "alpha_max"))
        speed = max(0.1, float(settings.get("cursor", "speed", default=1.0) or 1.0))
        smoothing = min(0.95, max(0.0, float(settings.get("cursor", "smoothing", default=0.0) or 0.0)))
        acceleration = max(0.1, float(settings.get("cursor", "acceleration", default=1.0) or 1.0))
        acceleration_gain = 1.0 + (distance / max(float(settings.get("cursor", "fast_speed_px")), 1.0)) * (acceleration - 1.0)
        alpha = min(0.95, alpha * speed * acceleration_gain * (1.0 - smoothing * 0.55))
        sx = alpha * x + (1.0 - alpha) * self.prev_x
        sy = alpha * y + (1.0 - alpha) * self.prev_y
        step = math.hypot(sx - self.prev_x, sy - self.prev_y)
        max_step = float(settings.get("cursor", "max_step_px")) * speed
        if step > max_step:
            scale = max_step / step
            sx = self.prev_x + (sx - self.prev_x) * scale
            sy = self.prev_y + (sy - self.prev_y) * scale
        return sx, sy
