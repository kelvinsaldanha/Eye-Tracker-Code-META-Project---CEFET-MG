from __future__ import annotations

from eye_tracker.face_data import FaceData
from eye_tracker.settings import settings


class SmileDetector:
    def __init__(self):
        self.baseline: float | None = None
        self.filtered_ratio: float | None = None
        self.active_count = 0
        self.release_count = 0
        self.active = False

    def update(self, face: FaceData) -> None:
        ratio = self._normalized_ratio(face)
        if ratio <= 0:
            self.active = False
            face.smile.active = self.active
            return
        alpha = float(settings.get("gestures", "smile_filter_alpha", default=0.35))
        if self.filtered_ratio is None:
            self.filtered_ratio = ratio
        else:
            self.filtered_ratio = alpha * ratio + (1.0 - alpha) * self.filtered_ratio
        ratio = self.filtered_ratio
        if self.baseline is None:
            self.baseline = ratio
        deviation = ratio - self.baseline
        if deviation < float(settings.get("gestures", "smile_release_threshold")):
            self.baseline = 0.985 * self.baseline + 0.015 * ratio
            deviation = ratio - self.baseline
        if not self.active:
            if deviation >= float(settings.get("gestures", "smile_raise_threshold")):
                self.active_count += 1
                if self.active_count >= int(settings.get("gestures", "smile_confirm_frames", default=2)):
                    self.active = True
                    self.release_count = 0
            else:
                self.active_count = 0
            face.smile.active = self.active
            return
        if deviation <= float(settings.get("gestures", "smile_release_threshold")):
            self.release_count += 1
            if self.release_count >= int(settings.get("gestures", "smile_release_frames", default=3)):
                self.active = False
                self.active_count = 0
        else:
            self.release_count = 0
        face.smile.active = self.active

    @staticmethod
    def _normalized_ratio(face: FaceData) -> float:
        ratio = face.smile.ratio
        if face.face_box is None:
            return ratio
        face_width = max(face.face_box[2] - face.face_box[0], 1e-6)
        return ratio / face_width
