from __future__ import annotations

from .face_data import FaceData, GestureEvent
from .settings import settings


class GestureDetector:
    def __init__(self):
        self.closed_since: float | None = None
        self.last_blink_time: float | None = None
        self.last_event_time = 0.0
        self.left_hold_start: float | None = None
        self.right_hold_start: float | None = None
        self.left_was_closed = False
        self.right_was_closed = False
        self.prev_left_closed = False
        self.prev_right_closed = False
        self.dragging = False
        self.last_left_click_time = 0.0
        self.last_right_click_time = 0.0
        self.last_both_closed_time = 0.0
        self.brow_baseline: float | None = None
        self.brow_raise_start: float | None = None
        self.last_brow_click_time = 0.0

    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected:
            self._reset_holds()
            return face
        now = face.timestamp
        left_closed = face.left_eye.is_closed
        right_closed = face.right_eye.is_closed
        was_idle = not self.prev_left_closed and not self.prev_right_closed

        if left_closed and not self.left_was_closed:
            self.left_hold_start = now
            self.left_was_closed = True
        if right_closed and not self.right_was_closed:
            self.right_hold_start = now
            self.right_was_closed = True

        if left_closed and right_closed and was_idle and now - self.last_both_closed_time > 1.5:
            face.gestures.append(GestureEvent.CALIBRATE)
            self.last_both_closed_time = now
            self._reset_holds(keep_brow=True)
        elif self.dragging:
            if not right_closed:
                self.dragging = False
                face.gestures.append(GestureEvent.DRAG_STOP)
                self.right_was_closed = False
                self.right_hold_start = None
        elif right_closed and not left_closed and self.right_hold_start is not None:
            if (now - self.right_hold_start) * 1000.0 >= float(settings.get("gestures", "drag_hold_ms")):
                self.dragging = True
                face.gestures.append(GestureEvent.DRAG_START)
        elif not left_closed and self.left_was_closed:
            self._release_left(face, now)
        elif not right_closed and self.right_was_closed:
            self._release_right(face, now)

        self._process_brow(face, now)
        self.prev_left_closed = left_closed
        self.prev_right_closed = right_closed
        return face

    def _release_left(self, face: FaceData, now: float) -> None:
        duration_ms = (now - (self.left_hold_start or now)) * 1000.0
        if duration_ms < float(settings.get("gestures", "wink_click_max_ms")):
            cooldown = float(settings.get("gestures", "click_cooldown_ms")) / 1000.0
            if now - self.last_right_click_time > cooldown:
                face.gestures.append(GestureEvent.RIGHT_CLICK)
                self.last_right_click_time = now
        self.left_was_closed = False
        self.left_hold_start = None

    def _release_right(self, face: FaceData, now: float) -> None:
        duration_ms = (now - (self.right_hold_start or now)) * 1000.0
        if duration_ms < float(settings.get("gestures", "wink_click_max_ms")):
            cooldown = float(settings.get("gestures", "click_cooldown_ms")) / 1000.0
            if now - self.last_left_click_time > cooldown:
                face.gestures.append(GestureEvent.LEFT_CLICK)
                self.last_left_click_time = now
        self.right_was_closed = False
        self.right_hold_start = None

    def _process_brow(self, face: FaceData, now: float) -> None:
        distance = face.eyebrow.brow_nose_distance_px
        if distance <= 0:
            return
        if self.brow_baseline is None:
            self.brow_baseline = distance
        deviation = distance - self.brow_baseline
        if deviation < 8.0:
            self.brow_baseline = 0.96 * self.brow_baseline + 0.04 * distance
            deviation = distance - self.brow_baseline
        face.eyebrow.baseline_px = float(self.brow_baseline)
        face.eyebrow.deviation_px = float(max(0.0, deviation))
        threshold = float(settings.get("gestures", "brow_raise_threshold_px"))
        face.eyebrow.raised = face.eyebrow.deviation_px > threshold
        if face.eyebrow.raised:
            if self.brow_raise_start is None:
                self.brow_raise_start = now
            face.eyebrow.hold_seconds = now - self.brow_raise_start
            hold_ms = face.eyebrow.hold_seconds * 1000.0
            cooldown = float(settings.get("gestures", "click_cooldown_ms")) / 1000.0
            if hold_ms >= float(settings.get("gestures", "brow_double_click_hold_ms")) and now - self.last_brow_click_time > cooldown:
                face.gestures.append(GestureEvent.DOUBLE_CLICK)
                self.last_brow_click_time = now
                self.brow_raise_start = None
        else:
            self.brow_raise_start = None
            face.eyebrow.hold_seconds = 0.0

    def _reset_holds(self, keep_brow: bool = False) -> None:
        self.closed_since = None
        self.left_hold_start = None
        self.right_hold_start = None
        self.left_was_closed = False
        self.right_was_closed = False
        self.prev_left_closed = False
        self.prev_right_closed = False
        if not keep_brow:
            self.brow_raise_start = None
