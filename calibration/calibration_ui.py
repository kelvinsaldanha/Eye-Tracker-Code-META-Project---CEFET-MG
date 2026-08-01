from __future__ import annotations

import cv2
import numpy as np

from .calibration_manager import CalibrationManager, CalibrationState


class CalibrationUI:
    def __init__(self, width: int | None = None, height: int | None = None, debug: bool = False):
        self.width, self.height = self._display_size(width, height)
        self.debug = debug

    def draw(self, camera_frame, manager: CalibrationManager):
        output = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        output[:] = (12, 12, 16)
        target = manager.current_target()
        progress = manager.progress()
        self._panel(output, progress)
        self._progress_bar(output, progress)
        self._camera_preview(output, camera_frame)
        if target is not None:
            x, y = self._target_to_pixels(target)
            color = self._target_color(manager.state)
            cv2.circle(output, (x, y), 46, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(output, (x, y), 38, color, -1, cv2.LINE_AA)
            cv2.circle(output, (x, y), 14, (0, 0, 0), -1, cv2.LINE_AA)
            if self.debug:
                self._debug_cross(output, x, y, target)
        return output

    def _target_to_pixels(self, target: tuple[float, float]) -> tuple[int, int]:
        radius_margin = 56
        x = int(float(target[0]) * self.width)
        y = int(float(target[1]) * self.height)
        x = max(radius_margin, min(self.width - radius_margin, x))
        y = max(radius_margin, min(self.height - radius_margin, y))
        return x, y

    @staticmethod
    def _target_color(state: CalibrationState) -> tuple[int, int, int]:
        if state == CalibrationState.CAPTURING:
            return (0, 190, 255)
        if state == CalibrationState.POINT_REJECTED:
            return (0, 0, 255)
        return (0, 40, 255)

    def _panel(self, frame, progress: dict) -> None:
        h, w = frame.shape[:2]
        panel_h = 142
        cv2.rectangle(frame, (0, h - panel_h), (w, h), (0, 0, 0), -1)
        cv2.line(frame, (0, h - panel_h), (w, h - panel_h), (80, 80, 80), 1)
        stability = int(progress["stability_score"] * 100)
        state = progress["state"]
        status = self._status_text(state, progress["message"])
        lines = [
            "Olhe para o ponto e pressione ESPACO para capturar",
            f"Ponto {progress['point_index']}/{progress['total_points']} | Restantes: {progress['remaining_points']}",
            f"Estado: {status} | Estabilidade: {stability}%",
            progress["message"][:120],
        ]
        for index, text in enumerate(lines):
            color = (255, 255, 255) if index != 2 else ((80, 255, 120) if stability >= 65 else (80, 180, 255))
            cv2.putText(frame, text, (28, h - panel_h + 34 + index * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

    def _progress_bar(self, frame, progress: dict) -> None:
        h, w = frame.shape[:2]
        total = max(int(progress["total_points"]), 1)
        current = max(int(progress["point_index"]) - 1, 0)
        ratio = current / total
        bar_x = 28
        bar_y = h - 24
        bar_w = min(620, w - 56)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 12), (55, 55, 55), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * ratio), bar_y + 12), (80, 220, 120), -1)
        cv2.putText(frame, f"{int(ratio * 100)}%", (bar_x + bar_w + 18, bar_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    def _camera_preview(self, frame, camera_frame) -> None:
        if camera_frame is None or camera_frame.size == 0:
            return
        preview_w = min(320, self.width // 5)
        preview_h = int(preview_w * camera_frame.shape[0] / max(camera_frame.shape[1], 1))
        preview = cv2.resize(camera_frame, (preview_w, preview_h))
        x1 = self.width - preview_w - 22
        y1 = self.height - preview_h - 158
        if y1 < 12:
            return
        frame[y1 : y1 + preview_h, x1 : x1 + preview_w] = preview
        cv2.rectangle(frame, (x1, y1), (x1 + preview_w, y1 + preview_h), (220, 220, 220), 1)
        cv2.putText(frame, "camera", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

    @staticmethod
    def _status_text(state: str, message: str) -> str:
        normalized = message.lower()
        if "point saved" in normalized or "saved" in normalized:
            return "Amostra salva"
        if "not stable" in normalized or "standard deviation" in normalized or "rejected" in normalized or "instavel" in normalized:
            return "Amostra instavel"
        if state == CalibrationState.WAITING_FOR_USER.value:
            return "Aguardando captura"
        if state == CalibrationState.CAPTURING.value:
            return "Capturando..."
        if state == CalibrationState.POINT_REJECTED.value:
            return "Amostra instavel"
        if state == CalibrationState.FINISHED.value:
            return "Amostra salva"
        return message or state

    @staticmethod
    def _debug_cross(frame, x: int, y: int, target: tuple[float, float]) -> None:
        cv2.line(frame, (x - 70, y), (x + 70, y), (255, 255, 0), 2)
        cv2.line(frame, (x, y - 70), (x, y + 70), (255, 255, 0), 2)
        cv2.putText(frame, f"target_x={target[0]:.3f} target_y={target[1]:.3f}", (max(20, x - 170), max(34, y - 84)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 0), 2, cv2.LINE_AA)

    @staticmethod
    def _display_size(width: int | None, height: int | None) -> tuple[int, int]:
        if width is not None and height is not None:
            return width, height
        try:
            import pyautogui

            screen_w, screen_h = pyautogui.size()
            return int(screen_w), int(screen_h)
        except Exception:
            return 1280, 720
