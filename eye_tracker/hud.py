from __future__ import annotations

import cv2

from .face_data import FaceData
from .settings import settings


class DebugHUD:
    def draw(self, face: FaceData, fps: float = 0.0):
        frame = face.frame.copy()
        if not bool(settings.get("interface", "hud", default=True)):
            return frame
        lines = []
        if bool(settings.get("interface", "fps", default=True)):
            lines.append(f"FPS: {fps:5.1f}")
        if bool(settings.get("interface", "head_pose", default=True)):
            lines.append(f"Yaw/Pitch/Roll: {face.head_pose.yaw:5.1f} {face.head_pose.pitch:5.1f} {face.head_pose.roll:5.1f}")
        if bool(settings.get("interface", "confidence", default=True)):
            lines.append(f"Confidence: {face.confidence.overall:.2f}")
        lines.extend([
            f"EAR L/R: {face.left_eye.ear:.3f} {face.right_eye.ear:.3f}",
            f"Gaze: {face.screen.x:.2f}, {face.screen.y:.2f}",
            f"Brow dev: {face.eyebrow.deviation_px:.1f}px",
            f"Gestures: {', '.join(g.value for g in face.gestures[-3:])}",
        ])
        for index, text in enumerate(lines):
            y = 24 + index * 24
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 120), 1, cv2.LINE_AA)
        if not bool(settings.get("interface", "landmarks", default=True)):
            return frame
        if face.left_eye.iris is not None:
            self._dot(frame, face.left_eye.iris)
        if face.right_eye.iris is not None:
            self._dot(frame, face.right_eye.iris)
        if face.face_box is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = face.face_box
            cv2.rectangle(frame, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (40, 180, 255), 1)
        return frame

    @staticmethod
    def _dot(frame, point: tuple[float, float]) -> None:
        h, w = frame.shape[:2]
        cv2.circle(frame, (int(point[0] * w), int(point[1] * h)), 3, (0, 255, 255), -1)
