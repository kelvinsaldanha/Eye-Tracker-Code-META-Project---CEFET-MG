from __future__ import annotations

from eye_tracker.face_data import FaceData, GestureEvent
from eye_tracker.settings import settings

from .gesture_state import GestureState


class MouthDetector:
    def update(self, face: FaceData, state: GestureState) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        open_threshold = float(settings.get("gestures", "mouth_open_threshold"))
        close_threshold = float(settings.get("gestures", "mouth_close_threshold"))
        if not state.scrolling and face.mouth.open_ratio >= open_threshold:
            state.scrolling = True
            face.mouth.is_open = True
            events.append(GestureEvent.SCROLL_START)
        elif state.scrolling and face.mouth.open_ratio <= close_threshold:
            state.scrolling = False
            face.mouth.is_open = False
            events.append(GestureEvent.SCROLL_STOP)
        else:
            face.mouth.is_open = state.scrolling
        return events
