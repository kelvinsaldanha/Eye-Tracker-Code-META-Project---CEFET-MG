from __future__ import annotations

import math

from .sample import EyeTrackingSample


class SampleValidator:
    """Validates storage-ready samples without knowing about CV internals."""

    def validate(self, sample: EyeTrackingSample) -> tuple[bool, list[str]]:
        errors: list[str] = []
        data = sample.to_dict()
        for field, value in data.items():
            if isinstance(value, float) and not math.isfinite(value):
                errors.append(f"{field} is not finite")
        for field in ("screen_x", "screen_y"):
            value = float(data[field])
            if not 0.0 <= value <= 1.0:
                errors.append(f"{field} out of range")
        if sample.left_iris_radius <= 0 or sample.right_iris_radius <= 0:
            errors.append("invalid iris radius")
        return len(errors) == 0, errors
