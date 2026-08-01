from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class GestureEvent(str, Enum):
    BLINK = "blink"
    LONG_BLINK = "long_blink"
    DOUBLE_BLINK = "double_blink"
    LEFT_CLICK = "left_click"
    RIGHT_CLICK = "right_click"
    DOUBLE_CLICK = "double_click"
    DRAG_START = "drag_start"
    DRAG_STOP = "drag_stop"
    CALIBRATE = "calibrate"
    SCROLL_START = "scroll_start"
    SCROLL_STOP = "scroll_stop"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    CURSOR_FREEZE_TOGGLE = "cursor_freeze_toggle"
    TRACKING_PAUSE_TOGGLE = "tracking_pause_toggle"
    MENU_TOGGLE = "menu_toggle"
    COPY = "copy"
    PASTE = "paste"


@dataclass(slots=True)
class Landmark:
    id: int
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0


@dataclass(slots=True)
class HeadPose:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    confidence: float = 0.0


@dataclass(slots=True)
class EyeState:
    ear: float = 0.0
    iris: tuple[float, float] | None = None
    iris_normalized: tuple[float, float] | None = None
    pupil_radius: float = 0.0
    velocity: float = 0.0
    is_closed: bool = False
    confidence: float = 0.0


@dataclass(slots=True)
class Confidence:
    face: float = 0.0
    iris: float = 0.0
    head_pose: float = 0.0
    tracking: float = 0.0
    overall: float = 0.0


@dataclass(slots=True)
class EyebrowState:
    brow_nose_distance_px: float = 0.0
    baseline_px: float = 0.0
    deviation_px: float = 0.0
    raised: bool = False
    hold_seconds: float = 0.0


@dataclass(slots=True)
class MouthState:
    open_ratio: float = 0.0
    is_open: bool = False


@dataclass(slots=True)
class SmileState:
    ratio: float = 0.0
    active: bool = False


@dataclass(slots=True)
class ScreenPosition:
    x: float = 0.5
    y: float = 0.5
    filtered_x: float = 0.5
    filtered_y: float = 0.5


@dataclass(slots=True)
class FaceData:
    frame: np.ndarray
    timestamp: float
    frame_id: int
    processed_frame: np.ndarray | None = None
    landmarks: list[Landmark] = field(default_factory=list)
    raw_result: Any = None
    face_detected: bool = False
    face_box: tuple[float, float, float, float] | None = None
    face_center: tuple[float, float] | None = None
    left_eye: EyeState = field(default_factory=EyeState)
    right_eye: EyeState = field(default_factory=EyeState)
    eyebrow: EyebrowState = field(default_factory=EyebrowState)
    mouth: MouthState = field(default_factory=MouthState)
    smile: SmileState = field(default_factory=SmileState)
    head_pose: HeadPose = field(default_factory=HeadPose)
    confidence: Confidence = field(default_factory=Confidence)
    screen: ScreenPosition = field(default_factory=ScreenPosition)
    gaze_raw: tuple[float, float] | None = None
    gaze_velocity: float = 0.0
    gestures: list[GestureEvent] = field(default_factory=list)
