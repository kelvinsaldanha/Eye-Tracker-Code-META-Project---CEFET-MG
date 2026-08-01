from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class EyeTrackingSample:
    session_id: str
    point_index: int
    timestamp: float
    screen_x: float
    screen_y: float
    left_iris_x: float
    left_iris_y: float
    right_iris_x: float
    right_iris_y: float
    left_iris_norm_x: float
    left_iris_norm_y: float
    right_iris_norm_x: float
    right_iris_norm_y: float
    left_iris_radius: float
    right_iris_radius: float
    ear_left: float
    ear_right: float
    yaw: float
    pitch: float
    roll: float
    face_center_x: float
    face_center_y: float
    face_box_width: float
    face_box_height: float
    face_distance: float
    confidence: float
    stability: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


SAMPLE_FIELDS = tuple(EyeTrackingSample.__dataclass_fields__.keys())
