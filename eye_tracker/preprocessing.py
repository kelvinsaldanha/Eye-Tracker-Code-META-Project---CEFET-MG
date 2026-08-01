from __future__ import annotations

import cv2
import numpy as np

from .settings import settings


class Preprocessor:
    def process(self, frame):
        if frame is None or frame.size == 0:
            return frame
        if not settings.get("preprocess", "enabled"):
            return frame
        image = frame.copy()
        if settings.get("preprocess", "auto_brightness"):
            image = self._auto_brightness(image)
        if settings.get("preprocess", "white_balance"):
            image = self._white_balance(image)
        gamma = float(settings.get("preprocess", "gamma", default=1.0))
        if gamma > 0 and abs(gamma - 1.0) > 1e-6:
            image = self._gamma(image, gamma)
        if settings.get("preprocess", "clahe"):
            image = self._clahe(image)
        if settings.get("preprocess", "denoise"):
            image = cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)
        return image

    @staticmethod
    def _auto_brightness(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gain = 120.0 / max(float(np.mean(gray)), 1.0)
        return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    @staticmethod
    def _white_balance(image):
        channels = cv2.split(image.astype(np.float32))
        means = [max(float(np.mean(channel)), 1.0) for channel in channels]
        gray = sum(means) / 3.0
        balanced = [channel * (gray / mean) for channel, mean in zip(channels, means)]
        return np.clip(cv2.merge(balanced), 0, 255).astype(np.uint8)

    @staticmethod
    def _gamma(image, gamma: float):
        inv = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image, table)

    @staticmethod
    def _clahe(image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        light, a, b = cv2.split(lab)
        light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
        return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)

