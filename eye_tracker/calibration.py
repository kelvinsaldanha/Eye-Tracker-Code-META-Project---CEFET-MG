from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .settings import settings


class Calibration:
    def __init__(self):
        self.grid_size = int(settings.get("calibration", "grid_size"))
        self.margin = float(settings.get("calibration", "margin"))
        self.points = self._create_grid()
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.current_samples: list[np.ndarray] = []
        self.homography: np.ndarray | None = None

    def _create_grid(self) -> list[np.ndarray]:
        axis = np.linspace(self.margin, 1.0 - self.margin, self.grid_size)
        return [np.array([x, y], dtype=np.float64) for y in axis for x in axis]

    def current_target(self, index: int) -> np.ndarray:
        return self.points[index % len(self.points)]

    def add_sample(self, gaze: tuple[float, float] | np.ndarray) -> None:
        self.current_samples.append(np.array(gaze, dtype=np.float64))

    def is_stable(self) -> bool:
        minimum = int(settings.get("calibration", "stability_min_frames"))
        if len(self.current_samples) < minimum:
            return False
        data = np.array(self.current_samples[-minimum:])
        return bool(np.all(np.std(data, axis=0) < float(settings.get("calibration", "stability_std_threshold"))))

    def finish_point(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.current_samples:
            return None
        mean = np.mean(np.array(self.current_samples), axis=0)
        self.samples.append((mean, target.copy()))
        self.current_samples.clear()
        return mean, target

    def train(self) -> bool:
        if len(self.samples) < 4:
            return False
        src = np.array([sample[0] for sample in self.samples], dtype=np.float32)
        dst = np.array([sample[1] for sample in self.samples], dtype=np.float32)
        matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.08)
        if matrix is None:
            return False
        self.homography = matrix
        return True

    def predict(self, point: tuple[float, float] | np.ndarray) -> np.ndarray:
        point = np.array(point, dtype=np.float64)
        if self.homography is None:
            return point
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(src, self.homography)[0, 0]
        return mapped.astype(np.float64)

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path or settings.get("calibration", "file"))
        payload = {
            "samples": [[src.tolist(), dst.tolist()] for src, dst in self.samples],
            "homography": None if self.homography is None else self.homography.tolist(),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path | None = None) -> bool:
        target = Path(path or settings.get("calibration", "file"))
        if not target.exists():
            return False
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.samples = [(np.array(src, dtype=np.float64), np.array(dst, dtype=np.float64)) for src, dst in payload.get("samples", [])]
        homography = payload.get("homography")
        self.homography = None if homography is None else np.array(homography, dtype=np.float64)
        return True

