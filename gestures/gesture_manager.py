from __future__ import annotations

from eye_tracker.face_data import FaceData, GestureEvent
from eye_tracker.settings import settings

from .blink_detector import BlinkDetector
from .eyebrow_detector import EyebrowDetector
from .gesture_combiner import GestureCombiner
from .gesture_state import GestureFlow, GestureState
from .mouth_detector import MouthDetector
from .smile_detector import SmileDetector


class GestureManager:
    def __init__(self, state: GestureState | None = None):
        self.state = state or GestureState()
        self.blinks = BlinkDetector()
        self.eyebrows = EyebrowDetector()
        self.combiner = GestureCombiner()
        self.mouth = MouthDetector()
        self.smile = SmileDetector()

    def process(self, face: FaceData) -> FaceData:
        if not face.face_detected:
            self._reset_transient()
            return face
        if self._should_ignore(face):
            self._reset_transient()
            self.state.flow = GestureFlow.WAITING
            self.state.clear_pending_event()
            return face
        blink_events = self.blinks.update(face, self.state)
        self.eyebrows.update(face, self.state)
        self.smile.update(face)
        events = self.combiner.update(face, self.state)
        if not events and not self.state.suppress_blink_events:
            events.extend(blink_events)
        events.extend(self.mouth.update(face, self.state))
        events.extend(self._scroll_events(face))
        confirmed = self._confirm_events(events, face.timestamp)
        face.gestures.extend(confirmed)
        self._store_previous(face)
        return face

    def _should_ignore(self, face: FaceData) -> bool:
        allow_calibration = bool(settings.get("gestures", "allow_during_calibration", default=False))
        calibrating = self.state.calibrating or bool(getattr(face, "calibrating", False))
        if calibrating and not allow_calibration:
            return True
        minimum = float(settings.get("gestures", "min_confidence", default=0.0) or 0.0)
        return face.confidence.overall < minimum

    def _confirm_events(self, events: list[GestureEvent], now: float) -> list[GestureEvent]:
        cooldown = float(settings.get("gestures", "global_cooldown_ms", default=0.0) or 0.0) / 1000.0
        if now - self.state.last_confirmed_time < cooldown:
            self.state.flow = GestureFlow.COOLDOWN
            return []

        if events:
            event = self._select_event(events)
            if self.state.pending_event != event:
                self.state.pending_event = event
                self.state.pending_event_since = now
            self.state.flow = GestureFlow.DETECTING

        if self.state.pending_event is None or self.state.pending_event_since is None:
            self.state.flow = GestureFlow.WAITING
            return []

        window = float(settings.get("gestures", "confirmation_window_ms", default=0.0) or 0.0) / 1000.0
        if now - self.state.pending_event_since < window:
            return []

        event = self.state.pending_event
        self.state.last_confirmed_event = event
        self.state.last_confirmed_time = now
        self.state.flow = GestureFlow.CONFIRMED
        self.state.clear_pending_event()
        return [event]

    @staticmethod
    def _select_event(events: list[GestureEvent]) -> GestureEvent:
        priority = {
            GestureEvent.TRACKING_PAUSE_TOGGLE: 100,
            GestureEvent.MENU_TOGGLE: 90,
            GestureEvent.CURSOR_FREEZE_TOGGLE: 80,
            GestureEvent.DRAG_STOP: 70,
            GestureEvent.DRAG_START: 70,
            GestureEvent.DOUBLE_CLICK: 60,
            GestureEvent.RIGHT_CLICK: 50,
            GestureEvent.LEFT_CLICK: 50,
            GestureEvent.COPY: 45,
            GestureEvent.PASTE: 45,
            GestureEvent.SCROLL_UP: 20,
            GestureEvent.SCROLL_DOWN: 20,
        }
        return max(events, key=lambda event: priority.get(event, 0))

    def _store_previous(self, face: FaceData) -> None:
        self.state.brow_was_raised = face.eyebrow.raised
        self.state.smile_was_active = face.smile.active
        self.state.freeze_combo_was_active = face.smile.active and face.eyebrow.raised

    def _scroll_events(self, face: FaceData) -> list[GestureEvent]:
        if not self.state.scrolling:
            return []
        now = face.timestamp
        cooldown = float(settings.get("gestures", "scroll_cooldown_ms")) / 1000.0
        dead_zone = float(settings.get("gestures", "scroll_gaze_dead_zone"))
        if face.screen.y < 0.5 - dead_zone and self.state.allowed("scroll", now, cooldown):
            return [GestureEvent.SCROLL_UP]
        if face.screen.y > 0.5 + dead_zone and self.state.allowed("scroll", now, cooldown):
            return [GestureEvent.SCROLL_DOWN]
        return []

    def _reset_transient(self) -> None:
        self.state.left_hold_start = None
        self.state.right_hold_start = None
        self.state.both_closed_start = None
        self.blinks.reset()
        self.eyebrows.reset()
        self.state.clear_pending_event()
