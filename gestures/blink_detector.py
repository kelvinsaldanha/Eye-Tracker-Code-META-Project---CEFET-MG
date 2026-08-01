from __future__ import annotations

from eye_tracker.face_data import FaceData, GestureEvent
from eye_tracker.settings import settings

from .eye_filter import EyeFilter
from .eye_state_machine import BlinkResult, EyeStateMachine
from .gesture_state import GestureState


class BlinkDetector:
    def __init__(self):
        alpha = float(settings.get("gestures", "ear_filter_alpha"))
        window = int(settings.get("gestures", "ear_moving_average_frames", default=1) or 1)
        self.left_filter = EyeFilter(alpha, window)
        self.right_filter = EyeFilter(alpha, window)
        self.left_machine = self._machine("left")
        self.right_machine = self._machine("right")

    def update(self, face: FaceData, state: GestureState) -> list[GestureEvent]:
        now = face.timestamp
        events: list[GestureEvent] = []
        left = self._update_left(face, now)
        right = self._update_right(face, now)
        self._sync_holds(state, left, right)
        if left.blink_detected:
            events.extend(self._left_blink(now, state))
        if right.blink_detected:
            events.extend(self._right_blink(now, state))
        return events

    def reset(self) -> None:
        self.left_filter.reset()
        self.right_filter.reset()
        self.left_machine.reset()
        self.right_machine.reset()

    def _update_left(self, face: FaceData, now: float) -> BlinkResult:
        face.left_eye.ear = self.left_filter.update(face.left_eye.ear)
        result = self.left_machine.update(face.left_eye.ear, now)
        face.left_eye.is_closed = result.is_closed
        return result

    def _update_right(self, face: FaceData, now: float) -> BlinkResult:
        face.right_eye.ear = self.right_filter.update(face.right_eye.ear)
        result = self.right_machine.update(face.right_eye.ear, now)
        face.right_eye.is_closed = result.is_closed
        return result

    @staticmethod
    def _sync_holds(state: GestureState, left: BlinkResult, right: BlinkResult) -> None:
        state.left_hold_start = left.closed_since
        state.right_hold_start = right.closed_since

    def _left_blink(self, now: float, state: GestureState) -> list[GestureEvent]:
        if not bool(settings.get("gestures", "click_enabled", default=True)):
            return []
        cooldown = float(settings.get("gestures", "click_cooldown_ms")) / 1000.0
        if state.allowed("right_click", now, cooldown):
            return [GestureEvent.RIGHT_CLICK]
        return []

    def _right_blink(self, now: float, state: GestureState) -> list[GestureEvent]:
        if not bool(settings.get("gestures", "click_enabled", default=True)):
            return []
        events: list[GestureEvent] = []
        double_max = float(settings.get("gestures", "double_blink_max_ms")) / 1000.0
        if state.last_right_blink_time is not None and now - state.last_right_blink_time <= double_max:
            if state.allowed("double_click", now, float(settings.get("gestures", "cooldown_ms")) / 1000.0):
                events.append(GestureEvent.DOUBLE_CLICK)
            state.last_right_blink_time = None
            return events
        state.last_right_blink_time = now
        cooldown = float(settings.get("gestures", "click_cooldown_ms")) / 1000.0
        if state.allowed("left_click", now, cooldown):
            events.append(GestureEvent.LEFT_CLICK)
        return events

    @staticmethod
    def _machine(side: str) -> EyeStateMachine:
        prefix = f"{side}_eye"
        sensitivity = max(0.5, min(1.8, float(settings.get("gestures", "sensitivity", default=1.0) or 1.0)))
        return EyeStateMachine(
            close_threshold=float(settings.get("gestures", f"{prefix}_close_threshold")) * sensitivity,
            open_threshold=float(settings.get("gestures", f"{prefix}_open_threshold")) * sensitivity,
            close_frames=int(settings.get("gestures", "eye_close_confirm_frames")),
            open_frames=int(settings.get("gestures", "eye_open_confirm_frames")),
            min_blink_ms=float(settings.get("gestures", "blink_min_ms")),
            max_blink_ms=float(settings.get("gestures", "blink_max_ms")),
            debounce_ms=float(settings.get("gestures", "blink_debounce_ms")),
        )
