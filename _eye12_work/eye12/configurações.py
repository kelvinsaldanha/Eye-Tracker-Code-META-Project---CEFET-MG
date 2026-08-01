"""
settings.py
-----------

Gerenciamento central das configurações do EyeMouse.

Responsabilidades
-----------------
- Armazenar configurações padrão.
- Carregar settings.json.
- Mesclar configurações do usuário com os valores padrão.
- Salvar configurações.
- Validar tipos básicos.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


# ==========================================================
# Configurações padrão
# ==========================================================

DEFAULT_SETTINGS = {

    "camera": {
        "device": 0,
        "width": 1280,
        "height": 720,
        "fps": 60
    },

    "preprocess": {

        "enabled": False,

        "clahe": False,

        "gamma": 1.0,

        "auto_brightness": False,

        "white_balance": False
    },

    "mediapipe": {

        "min_face_detection_confidence": 0.3,

        "min_face_presence_confidence": 0.3,

        "min_tracking_confidence": 0.5,

        "runtime_confidence_threshold": 0.3,

        "face_lost_timeout": 0.5
    },

    "landmark_filter": {

        "enabled": True,

        "alpha": 0.45
    },

    "head_pose": {

        "yaw_coeff": 0.0012,

        "pitch_coeff": 0.0007,

        "roll_coeff": 0.0005,

        "max_offset": 0.03,

        "filter_alpha": 0.30
    },

    "cursor": {

        "dead_zone_min": 2,

        "dead_zone_max": 12,

        "adaptive_alpha_min": 0.08,

        "adaptive_alpha_mid": 0.25,

        "adaptive_alpha_max": 0.65,

        "medium_speed": 18,

        "fast_speed": 90,

        "final_alpha": 0.25
    },

    "blink": {

        "initial_threshold": 0.15,

        "adaptive_enabled": True,

        "threshold_ratio": 0.72,

        "min_threshold": 0.05,

        "max_threshold": 0.40,

        "min_close_ms": 40,

        "max_close_ms": 400,

        "close_velocity_min": 0.01
    },

    "calibration": {

        "grid_size": 5,

        "margin": 0.10,

        "frames_per_point": 30,

        "mapper": "homography",

        "auto_capture": True,

        "stability_std_threshold": 3.0,

        "stability_min_frames": 15,

        "stability_window": 20
    },

    "gaze_corrector": {

        "min_samples": 15,

        "max_samples": 200,

        "retrain_every": 5,

        "correction_weight": 0.7
    },

    "timing": {

        "click_cooldown": 2.0,

        "drag_time": 0.5,

        "double_click_time": 1.0
    }

}


# ==========================================================
# Classe principal
# ==========================================================

class Settings:

    """
    Gerencia todas as configurações do projeto.
    """

    def __init__(self, path: str = "settings.json"):

        self.path = Path(path)

        self.data = copy.deepcopy(DEFAULT_SETTINGS)

        self.load()

    # ------------------------------------------------------

    def load(self):

        """
        Carrega o arquivo JSON.

        Caso não exista, utiliza os valores padrão.
        """

        if not self.path.exists():
            return

        with open(self.path, "r", encoding="utf8") as file:

            loaded = json.load(file)

        self._deep_update(self.data, loaded)

    # ------------------------------------------------------

    def save(self):

        """
        Salva as configurações atuais.
        """

        with open(self.path, "w", encoding="utf8") as file:

            json.dump(
                self.data,
                file,
                indent=4,
                ensure_ascii=False
            )

    # ------------------------------------------------------

    def get(self, *keys, default=None):

        """
        Permite acessar:

        settings.get("cursor","dead_zone_max")
        """

        current = self.data

        for key in keys:

            if not isinstance(current, dict):

                return default

            current = current.get(key)

            if current is None:

                return default

        return current

    # ------------------------------------------------------

    def set(self, value, *keys):

        """
        Atualiza qualquer configuração.

        Exemplo:

        settings.set(
            20,
            "cursor",
            "dead_zone_max"
        )
        """

        current = self.data

        for key in keys[:-1]:

            current = current.setdefault(key, {})

        current[keys[-1]] = value

    # ------------------------------------------------------

    @staticmethod
    def _deep_update(base: dict, update: dict):

        """
        Atualização recursiva.
        """

        for key, value in update.items():

            if isinstance(value, dict) and isinstance(base.get(key), dict):

                Settings._deep_update(base[key], value)

            else:

                base[key] = value


# ==========================================================
# Instância global
# ==========================================================

settings = Settings()