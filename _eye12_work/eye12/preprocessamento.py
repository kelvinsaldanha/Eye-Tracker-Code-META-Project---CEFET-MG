"""
preprocess.py
-------------

Pipeline de pré-processamento da imagem.

Responsabilidades
-----------------
- Correção de brilho
- White Balance
- Gamma
- CLAHE
- Redução de ruído
- Redimensionamento

Todo o restante do projeto recebe apenas imagens já processadas.
"""

from __future__ import annotations

import cv2
import numpy as np

from config.settings import settings


class Preprocessor:

    def __init__(self):

        self.enabled = settings.get("preprocess", "enabled")

        self.gamma = settings.get("preprocess", "gamma")

        self.use_clahe = settings.get("preprocess", "clahe")

        self.auto_brightness = settings.get(
            "preprocess",
            "auto_brightness"
        )

        self.white_balance = settings.get(
            "preprocess",
            "white_balance"
        )

    # =========================================================

    def process(self, frame):

        """
        Executa toda a pipeline.
        """

        if not self.enabled:

            return frame

        image = frame.copy()

        if self.auto_brightness:

            image = self._auto_brightness(image)

        if self.white_balance:

            image = self._white_balance(image)

        if self.gamma != 1.0:

            image = self._gamma(image)

        if self.use_clahe:

            image = self._clahe(image)

        image = self._denoise(image)

        return image

    # =========================================================

    def _auto_brightness(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        mean = np.mean(gray)

        target = 120

        gain = target / max(mean, 1)

        image = np.clip(image * gain, 0, 255)

        return image.astype(np.uint8)

    # =========================================================

    def _white_balance(self, image):

        result = image.astype(np.float32)

        b, g, r = cv2.split(result)

        avg_b = np.mean(b)
        avg_g = np.mean(g)
        avg_r = np.mean(r)

        gray = (avg_b + avg_g + avg_r) / 3

        b *= gray / avg_b
        g *= gray / avg_g
        r *= gray / avg_r

        balanced = cv2.merge([b, g, r])

        return np.clip(balanced, 0, 255).astype(np.uint8)

    # =========================================================

    def _gamma(self, image):

        inv = 1.0 / self.gamma

        table = np.array([
            ((i / 255.0) ** inv) * 255
            for i in range(256)
        ]).astype("uint8")

        return cv2.LUT(image, table)

    # =========================================================

    def _clahe(self, image):

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))

        return cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2BGR
        )

    # =========================================================

    def _denoise(self, image):

        return cv2.fastNlMeansDenoisingColored(
            image,
            None,
            5,
            5,
            7,
            21
        )

    # =========================================================

    def brightness(self, frame):

        """
        Retorna a luminosidade média da imagem.
        """

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        return float(np.mean(gray))