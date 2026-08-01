from __future__ import annotations

from eye_tracker.face_data import FaceData, GestureEvent
from eye_tracker.settings import settings

from .debug_log import gesture_log
from .gesture_state import GestureState


class GestureCombiner:
    def update(self, face: FaceData, state: GestureState) -> list[GestureEvent]:
        now = face.timestamp
        state.suppress_blink_events = False
        events: list[GestureEvent] = []
        composite_cooldown = float(settings.get("gestures", "composite_cooldown_ms")) / 1000.0
        menu_cooldown = float(settings.get("gestures", "menu_cooldown_ms")) / 1000.0
        events.extend(self._tracking_pause(face, state, now, composite_cooldown))
        if events:
            return events
        events.extend(self._shortcut_window(face, state, now, composite_cooldown))
        if events:
            return events
        if state.suppress_blink_events:
            return []
        freeze_combo = face.smile.active and face.eyebrow.raised
        if freeze_combo and not state.freeze_combo_was_active and state.allowed("freeze", now, composite_cooldown):
            state.cursor_frozen = not state.cursor_frozen
            return [GestureEvent.CURSOR_FREEZE_TOGGLE]
        if face.smile.active and not state.smile_was_active and state.allowed("menu", now, menu_cooldown):
            state.menu_open = not state.menu_open
            return [GestureEvent.MENU_TOGGLE]
        eyes_open = not face.left_eye.is_closed and not face.right_eye.is_closed
        eyebrow_enabled = bool(settings.get("gestures", "eyebrow_enabled", default=True))
        if eyebrow_enabled and settings.get("gestures", "brow_drag_mode", default="hold") == "hold":
            return self._drag_hold(face, state, now, eyes_open)
        if eyebrow_enabled and face.eyebrow.raised and eyes_open and not state.brow_was_raised and not face.smile.active and state.allowed("drag_toggle", now, composite_cooldown):
            return self._emit_drag_toggle(state)
        return []

    def _tracking_pause(self, face: FaceData, state: GestureState, now: float, cooldown: float) -> list[GestureEvent]:
        if face.left_eye.is_closed and face.right_eye.is_closed:
            if state.both_closed_start is None:
                state.both_closed_start = now
            hold_ms = (now - state.both_closed_start) * 1000.0
            if hold_ms >= float(settings.get("gestures", "tracking_pause_hold_ms")) and state.allowed("tracking_pause", now, cooldown):
                state.tracking_paused = not state.tracking_paused
                state.both_closed_start = now
                return [GestureEvent.TRACKING_PAUSE_TOGGLE]
            return []
        state.both_closed_start = None
        return []

    def _shortcut_window(self, face: FaceData, state: GestureState, now: float, cooldown: float) -> list[GestureEvent]:
        if not bool(settings.get("gestures", "eyebrow_enabled", default=True)):
            return []
        eyes_open = not face.left_eye.is_closed and not face.right_eye.is_closed
        hold_drag = settings.get("gestures", "brow_drag_mode", default="hold") == "hold"
        if hold_drag and face.eyebrow.raised and eyes_open:
            state.timers.stop("shortcut_window")
            state.pending_drag_toggle = False
            state.suppress_blink_events = False
            return []
        window_seconds = float(settings.get("gestures", "shortcut_window_ms")) / 1000.0
        if face.eyebrow.raised and not state.brow_was_raised:
            gesture_log("[Gesture] Eyebrows detected")
            gesture_log("[Gesture] Waiting compound gesture window")
            state.timers.start("shortcut_window", now)
            state.pending_drag_toggle = not hold_drag and not face.smile.active
        if not state.timers.active("shortcut_window", now, window_seconds):
            if state.pending_drag_toggle:
                gesture_log("[Gesture] Compound window expired")
                state.pending_drag_toggle = False
                if face.eyebrow.raised and not face.smile.active and not face.left_eye.is_closed and not face.right_eye.is_closed:
                    return self._emit_drag_toggle(state)
            state.timers.stop("shortcut_window")
            return []
        state.suppress_blink_events = True
        if face.right_eye.is_closed and not face.left_eye.is_closed and state.allowed("copy", now, cooldown):
            gesture_log("[Gesture] COPY emitted")
            state.timers.stop("shortcut_window")
            state.pending_drag_toggle = False
            state.suppress_blink_events = False
            return [GestureEvent.COPY]
        if face.left_eye.is_closed and not face.right_eye.is_closed and state.allowed("paste", now, cooldown):
            gesture_log("[Gesture] PASTE emitted")
            state.timers.stop("shortcut_window")
            state.pending_drag_toggle = False
            state.suppress_blink_events = False
            return [GestureEvent.PASTE]
        return []

    def _emit_drag_toggle(self, state: GestureState) -> list[GestureEvent]:
        if not bool(settings.get("gestures", "drag_enabled", default=True)):
            return []
        state.dragging = not state.dragging
        event = GestureEvent.DRAG_START if state.dragging else GestureEvent.DRAG_STOP
        gesture_log(f"[Gesture] {event.name} emitted")
        return [event]

    def _drag_hold(self, face: FaceData, state: GestureState, now: float, eyes_open: bool) -> list[GestureEvent]:
        if not bool(settings.get("gestures", "drag_enabled", default=True)) or face.smile.active:
            state.eyebrow_hold_start = None
            return []
        start_seconds = float(settings.get("gestures", "brow_drag_start_ms", default=260)) / 1000.0
        release_seconds = float(settings.get("gestures", "brow_drag_release_ms", default=140)) / 1000.0
        if face.eyebrow.raised and eyes_open:
            state.eyebrow_release_start = None
            if state.eyebrow_hold_start is None:
                state.eyebrow_hold_start = now
            if not state.dragging and now - state.eyebrow_hold_start >= start_seconds:
                state.dragging = True
                gesture_log("[Gesture] DRAG_START emitted")
                return [GestureEvent.DRAG_START]
            return []
        state.eyebrow_hold_start = None
        if state.dragging:
            if state.eyebrow_release_start is None:
                state.eyebrow_release_start = now
            if now - state.eyebrow_release_start >= release_seconds:
                state.dragging = False
                state.eyebrow_release_start = None
                gesture_log("[Gesture] DRAG_STOP emitted")
                return [GestureEvent.DRAG_STOP]
        else:
            state.eyebrow_release_start = None
        return []
