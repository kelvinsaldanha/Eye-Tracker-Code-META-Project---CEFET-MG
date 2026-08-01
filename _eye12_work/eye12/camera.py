"""
camera.py
---------

Gerenciamento da câmera do EyeMouse.

Responsabilidades
-----------------
- Abrir a webcam.
- Configurar resolução.
- Configurar FPS.
- Capturar frames.
- Reconectar automaticamente.
- Liberar recursos.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2

from config.settings import settings


class Camera:
    """
    Classe responsável pela captura de vídeo.

    Esta classe encapsula completamente o OpenCV.
    O restante do projeto nunca utilizará cv2.VideoCapture diretamente.
    """

    def __init__(
        self,
        device: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
    ):

        self.device = (
            device
            if device is not None
            else settings.get("camera", "device")
        )

        self.width = (
            width
            if width is not None
            else settings.get("camera", "width")
        )

        self.height = (
            height
            if height is not None
            else settings.get("camera", "height")
        )

        self.fps = (
            fps
            if fps is not None
            else settings.get("camera", "fps")
        )

        self.cap = None

        self.connected = False

        self.last_frame_time = time.time()

        self.real_fps = 0

    # =========================================================

    def open(self) -> bool:
        """
        Abre a câmera.
        """

        self.cap = cv2.VideoCapture(self.device)

        if not self.cap.isOpened():

            self.connected = False

            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)

        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        self.connected = True

        return True

    # =========================================================

    def read(self):
        """
        Captura um frame.

        Returns
        -------
        frame : ndarray | None
        """

        if not self.connected:

            return None

        success, frame = self.cap.read()

        if not success:

            self.connected = False

            return None

        now = time.time()

        dt = now - self.last_frame_time

        self.last_frame_time = now

        if dt > 0:

            self.real_fps = 1 / dt

        return frame

    # =========================================================

    def reconnect(self) -> bool:
        """
        Reconecta automaticamente caso a câmera tenha sido perdida.
        """

        self.release()

        time.sleep(1)

        return self.open()

    # =========================================================

    def release(self):
        """
        Fecha a câmera.
        """

        if self.cap is not None:

            self.cap.release()

        self.connected = False

    # =========================================================

    def is_open(self) -> bool:

        return self.connected

    # =========================================================

    @property
    def resolution(self):

        return self.width, self.height

    # =========================================================

    def __enter__(self):

        self.open()

        return self

    # =========================================================

    def __exit__(self, exc_type, exc_value, traceback):

        self.release()