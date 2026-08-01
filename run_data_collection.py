from __future__ import annotations

import argparse

import cv2

from calibration.calibration_manager import CalibrationManager, CalibrationState
from calibration.calibration_ui import CalibrationUI
from database.database_manager import DatabaseManager
from eye_tracker.camera import Camera
from eye_tracker.manager import EyeTrackingManager


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual eye-tracking dataset collector")
    parser.add_argument("--mode", default="normal", choices=["rapida", "normal", "avancada", "dataset"])
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--frames-per-point", type=int, default=45)
    parser.add_argument("--debug-ui", action="store_true", help="Show target coordinates and crosshair")
    parser.add_argument("--windowed", action="store_true", help="Do not force the calibration window to fullscreen")
    args = parser.parse_args()

    database = DatabaseManager(args.dataset_dir)
    calibration = CalibrationManager(database, mode=args.mode, frames_per_point=args.frames_per_point)
    calibration.start()
    tracker = EyeTrackingManager(move_mouse=False)
    camera = Camera()
    ui = CalibrationUI(debug=args.debug_ui)
    window_name = "Eye Tracking Dataset Collector"
    if not camera.open():
        print("Camera indisponivel.")
        return 1
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if not args.windowed:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        while calibration.state not in (CalibrationState.FINISHED, CalibrationState.CANCELLED):
            frame = camera.read()
            if frame is None:
                camera.reconnect()
                continue
            frame = cv2.flip(frame, 1)
            face = tracker.process(frame)
            calibration.update(face)
            cv2.imshow(window_name, ui.draw(frame, calibration))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                calibration.cancel()
            elif key == 32:
                calibration.request_capture()
        database.refresh_metadata()
        print("Sessao:", calibration.session.statistics() if calibration.session else {})
        print("Dataset:", database.metadata_path)
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
