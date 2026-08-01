from __future__ import annotations


class EyebrowFilter:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.value: float | None = None

    def update(self, current: float) -> float:
        if self.value is None:
            self.value = current
        else:
            self.value = self.alpha * current + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
