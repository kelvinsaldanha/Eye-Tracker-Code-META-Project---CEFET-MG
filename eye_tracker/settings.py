from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DEFAULT_SETTINGS: dict[str, Any] = {
    "camera": {"device": 0, "width": 1280, "height": 720, "fps": 30, "brightness": -1, "exposure": -1},
    "preprocess": {
        "enabled": False,
        "clahe": False,
        "gamma": 1.0,
        "auto_brightness": False,
        "white_balance": False,
        "denoise": False,
    },
    "mediapipe": {
        "model_path": "models/face_landmarker.task",
        "max_num_faces": 1,
        "refine_landmarks": True,
        "min_detection_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    },
    "head_pose": {"filter_alpha": 0.25, "yaw_coeff": 0.012, "pitch_coeff": 0.010},
    "cursor": {
        "enabled": True,
        "confidence_threshold": 0.30,
        "mapping": "face_box",
        "sensitivity": 1.8,
        "speed": 1.0,
        "smoothing": 0.22,
        "acceleration": 1.0,
        "dead_zone_px": 3,
        "alpha_min": 0.08,
        "alpha_mid": 0.22,
        "alpha_max": 0.55,
        "mid_speed_px": 35,
        "fast_speed_px": 120,
        "max_step_px": 90,
    },
    "calibration": {
        "grid_size": 3,
        "margin": 0.12,
        "stability_min_frames": 12,
        "stability_std_threshold": 0.025,
        "file": "calibration.json",
    },
    "interface": {
        "hud": True,
        "landmarks": True,
        "fps": True,
        "confidence": True,
        "head_pose": True,
    },
    "gestures": {
        "debug_logs": True,
        "click_enabled": True,
        "drag_enabled": True,
        "eyebrow_enabled": True,
        "sensitivity": 1.0,
        "min_confidence": 0.55,
        "confirmation_window_ms": 90,
        "global_cooldown_ms": 220,
        "allow_during_calibration": False,
        "ear_closed": 0.20,
        "ear_filter_alpha": 0.45,
        "ear_moving_average_frames": 4,
        "left_eye_close_threshold": 0.235,
        "left_eye_open_threshold": 0.270,
        "right_eye_close_threshold": 0.235,
        "right_eye_open_threshold": 0.270,
        "eye_close_confirm_frames": 1,
        "eye_open_confirm_frames": 1,
        "blink_min_ms": 60,
        "blink_max_ms": 300,
        "blink_debounce_ms": 200,
        "long_blink_ms": 700,
        "double_blink_ms": 450,
        "cooldown_ms": 250,
        "click_cooldown_ms": 250,
        "wink_click_max_ms": 500,
        "drag_hold_ms": 500,
        "brow_filter_alpha": 0.45,
        "brow_raise_threshold_px": 10.0,
        "brow_release_threshold_px": 6.0,
        "brow_confirm_frames": 2,
        "brow_release_frames": 2,
        "brow_debounce_ms": 300,
        "brow_drag_mode": "hold",
        "brow_drag_start_ms": 260,
        "brow_drag_release_ms": 140,
        "brow_double_click_hold_ms": 1000,
        "double_blink_max_ms": 450,
        "eye_hold_shortcut_min_ms": 320,
        "eye_hold_shortcut_max_ms": 650,
        "mouth_open_threshold": 0.34,
        "mouth_close_threshold": 0.24,
        "smile_filter_alpha": 0.35,
        "smile_raise_threshold": 0.025,
        "smile_release_threshold": 0.012,
        "smile_confirm_frames": 2,
        "smile_release_frames": 3,
        "composite_cooldown_ms": 900,
        "shortcut_window_ms": 700,
        "menu_cooldown_ms": 900,
        "tracking_pause_hold_ms": 2000,
        "scroll_cooldown_ms": 180,
        "scroll_gaze_dead_zone": 0.18,
        "scroll_amount": 4,
    },
}


class Settings:
    def __init__(self, path: str | Path = "settings.json"):
        self.path = Path(path)
        self.data = copy.deepcopy(DEFAULT_SETTINGS)
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as file:
            loaded = json.load(file)
        self._deep_update(self.data, loaded)

    def save(self) -> None:
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(self.data, file, indent=2, ensure_ascii=False)

    def get(self, *keys: str, default: Any = None) -> Any:
        current: Any = self.data
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                return default
            current = current[key]
        return current

    def set(self, *keys: str, value: Any) -> None:
        if not keys:
            return
        current = self.data
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = value

    def toggle(self, *keys: str) -> bool:
        current = bool(self.get(*keys, default=False))
        self.set(*keys, value=not current)
        return not current

    @staticmethod
    def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> None:
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                Settings._deep_update(base[key], value)
            else:
                base[key] = value


settings = Settings()
