from __future__ import annotations


class GestureCooldowns:
    def __init__(self):
        self.last_event_time: dict[str, float] = {}

    def allowed(self, name: str, now: float, cooldown: float) -> bool:
        if name not in self.last_event_time:
            self.last_event_time[name] = now
            return True
        last_time = self.last_event_time[name]
        if now - last_time < cooldown:
            return False
        self.last_event_time[name] = now
        return True
