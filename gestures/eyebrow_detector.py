from __future__ import annotations

from eye_tracker.face_data import FaceData
from eye_tracker.settings import settings

from .eyebrow_filter import EyebrowFilter
from .gesture_state import GestureState


class EyebrowDetector:
    def __init__(self):
        self.baseline: float | None = None
        self.filter = EyebrowFilter(float(settings.get("gestures", "brow_filter_alpha")))
        self.raise_count = 0
        self.release_count = 0

    def update(self, face: FaceData, state: GestureState) -> None:
        distance = self.filter.update(face.eyebrow.brow_nose_distance_px)
        if distance <= 0:
            return
        if self.baseline is None:
            self.baseline = distance
        deviation = distance - self.baseline
        release_threshold = float(settings.get("gestures", "brow_release_threshold_px", default=6.0))
        if deviation < release_threshold:
            self.baseline = 0.985 * self.baseline + 0.015 * distance
            deviation = distance - self.baseline
        face.eyebrow.baseline_px = float(self.baseline)
        face.eyebrow.deviation_px = float(max(0.0, deviation))
        face.eyebrow.raised = self._raised(face, state)

    def reset(self) -> None:
        self.filter.reset()
        self.baseline = None
        self.raise_count = 0
        self.release_count = 0

    def _raised(self, face: FaceData, state: GestureState) -> bool:
        now = face.timestamp
        raise_threshold = float(settings.get("gestures", "brow_raise_threshold_px"))
        release_threshold = float(settings.get("gestures", "brow_release_threshold_px"))
        raise_frames = int(settings.get("gestures", "brow_confirm_frames"))
        release_frames = int(settings.get("gestures", "brow_release_frames"))
        cooldown = float(settings.get("gestures", "brow_debounce_ms")) / 1000.0
        if not state.brow_was_raised:
            if face.eyebrow.deviation_px >= raise_threshold:
                self.raise_count += 1
                if self.raise_count >= raise_frames and state.allowed("brow_raise_state", now, cooldown):
                    self.release_count = 0
                    return True
            else:
                self.raise_count = 0
            return False
        if face.eyebrow.deviation_px <= release_threshold:
            self.release_count += 1
            if self.release_count >= release_frames:
                self.raise_count = 0
                return False
        else:
            self.release_count = 0
        return True
