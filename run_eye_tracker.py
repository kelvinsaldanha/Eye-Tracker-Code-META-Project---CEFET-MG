from __future__ import annotations

import cv2

from eye_tracker.camera import Camera
from eye_tracker.hud import DebugHUD
from eye_tracker.manager import EyeTrackingManager
from menu import MenuController


def main() -> int:
    camera = Camera()
    if not camera.open():
        print("Camera indisponivel. Verifique o dispositivo configurado em settings.json.")
        return 1
    manager = EyeTrackingManager(move_mouse=True)
    hud = DebugHUD()
    menu = MenuController()
    try:
        eye_control_active = True
        while True:
            frame = camera.read()
            if frame is None:
                if not camera.reconnect():
                    continue
                frame = camera.read()
                if frame is None:
                    continue
            frame = cv2.flip(frame, 1)
            face = manager.process(frame) if eye_control_active else None
            if face is None:
                debug = frame
                cv2.putText(debug, "PHYSICAL MOUSE MODE - space to enable eye control", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 255), 2)
            else:
                debug = hud.draw(face, camera.real_fps)
            action = menu.process(face)
            if action == "tracking_start":
                eye_control_active = True
            elif action == "tracking_stop":
                eye_control_active = False
                if manager.mouse is not None:
                    manager.mouse.release_all()
            elif action in ("calibrate", "recalibrate") and face is not None:
                manager.gaze.recalibrate(face)
            debug = menu.draw(debug)
            cv2.imshow("Eye Tracker Debug", debug)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == 32:
                eye_control_active = not eye_control_active
                if manager.mouse is not None:
                    manager.mouse.release_all()
            elif key in (ord("+"), ord("=")):
                from eye_tracker.settings import settings

                settings.data["gestures"]["ear_closed"] = min(0.40, float(settings.get("gestures", "ear_closed")) + 0.01)
            elif key in (ord("-"), ord("_")):
                from eye_tracker.settings import settings

                settings.data["gestures"]["ear_closed"] = max(0.05, float(settings.get("gestures", "ear_closed")) - 0.01)
            elif key == ord("["):
                from eye_tracker.settings import settings

                settings.data["gestures"]["brow_raise_threshold_px"] = max(5.0, float(settings.get("gestures", "brow_raise_threshold_px")) - 1.0)
            elif key == ord("]"):
                from eye_tracker.settings import settings

                settings.data["gestures"]["brow_raise_threshold_px"] = min(50.0, float(settings.get("gestures", "brow_raise_threshold_px")) + 1.0)
            elif key == ord("c") and face is not None:
                manager.gaze.recalibrate(face)
    finally:
        manager.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
