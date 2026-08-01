from __future__ import annotations


class GestureTimers:
    def __init__(self):
        self.started_at: dict[str, float] = {}

    def start(self, name: str, now: float) -> None:
        self.started_at[name] = now

    def stop(self, name: str) -> None:
        self.started_at.pop(name, None)

    def active(self, name: str, now: float, duration_seconds: float) -> bool:
        started = self.started_at.get(name)
        return started is not None and now - started <= duration_seconds

    def elapsed_ms(self, name: str, now: float) -> float:
        started = self.started_at.get(name, now)
        return (now - started) * 1000.0
