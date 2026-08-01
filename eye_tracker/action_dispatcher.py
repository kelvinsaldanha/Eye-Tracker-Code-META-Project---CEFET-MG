from __future__ import annotations

from .face_data import FaceData, GestureEvent
from .mouse_control import MouseController
from .settings import settings


def _log(message: str) -> None:
    if bool(settings.get("gestures", "debug_logs", default=True)):
        print(message)


class ActionDispatcher:
    def __init__(self, mouse: MouseController | None = None):
        self.mouse = mouse
        self.tracking_paused = False

    def process(self, face: FaceData) -> FaceData:
        self._handle_events(face)
        if self.mouse is not None and not self.tracking_paused:
            face = self.mouse.process(face)
        return face

    def _handle_events(self, face: FaceData) -> None:
        for event in face.gestures:
            if event == GestureEvent.TRACKING_PAUSE_TOGGLE:
                self.tracking_paused = not self.tracking_paused
                if self.mouse is not None:
                    self.mouse.release_all()
            if self.mouse is None:
                continue
            if event == GestureEvent.LEFT_CLICK:
                self.mouse.click("left")
            elif event == GestureEvent.RIGHT_CLICK:
                self.mouse.click("right")
            elif event == GestureEvent.DOUBLE_CLICK:
                self.mouse.double_click()
            elif event == GestureEvent.DRAG_START:
                _log("[Dispatcher] DRAG_START received")
                self.mouse.drag_start()
            elif event == GestureEvent.DRAG_STOP:
                _log("[Dispatcher] DRAG_STOP received")
                self.mouse.drag_stop()
            elif event == GestureEvent.SCROLL_UP:
                self.mouse.scroll(int(settings.get("gestures", "scroll_amount")))
            elif event == GestureEvent.SCROLL_DOWN:
                self.mouse.scroll(-int(settings.get("gestures", "scroll_amount")))
            elif event == GestureEvent.CURSOR_FREEZE_TOGGLE:
                self.mouse.toggle_freeze()
            elif event == GestureEvent.COPY:
                self.mouse.hotkey("ctrl", "c")
            elif event == GestureEvent.PASTE:
                self.mouse.hotkey("ctrl", "v")
