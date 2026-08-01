from __future__ import annotations

from collections import deque


class EyeFilter:
    def __init__(self, alpha: float, window_size: int = 1):
        self.alpha = alpha
        self.window_size = max(1, window_size)
        self.value: float | None = None
        self.samples: deque[float] = deque(maxlen=self.window_size)

    def update(self, current: float) -> float:
        self.samples.append(current)
        moving_average = sum(self.samples) / len(self.samples)
        if self.value is None or self.window_size > 1:
            self.value = moving_average
        else:
            self.value = self.alpha * current + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self.samples.clear()
