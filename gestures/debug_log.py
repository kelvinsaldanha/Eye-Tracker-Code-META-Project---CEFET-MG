from __future__ import annotations

from eye_tracker.settings import settings


def gesture_log(message: str) -> None:
    if bool(settings.get("gestures", "debug_logs", default=True)):
        print(message)
