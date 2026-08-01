from __future__ import annotations

import random


class TargetGenerator:
    def generate(self, mode: str) -> list[tuple[float, float]]:
        normalized = mode.lower()
        if normalized in ("rapida", "rápida", "quick", "3x3"):
            return self.grid(3)
        if normalized in ("normal", "5x5"):
            return self.grid(5)
        if normalized in ("avancada", "avançada", "advanced", "7x7"):
            return self.grid(7)
        if normalized == "dataset":
            return self.grid(7) + self.random_points(100)
        raise ValueError(f"Unknown calibration mode: {mode}")

    @staticmethod
    def grid(size: int, margin: float = 0.08) -> list[tuple[float, float]]:
        if size < 2:
            return [(0.5, 0.5)]
        step = (1.0 - margin * 2.0) / (size - 1)
        return [(margin + x * step, margin + y * step) for y in range(size) for x in range(size)]

    @staticmethod
    def random_points(count: int, margin: float = 0.06, seed: int = 42) -> list[tuple[float, float]]:
        rng = random.Random(seed)
        return [(rng.uniform(margin, 1.0 - margin), rng.uniform(margin, 1.0 - margin)) for _ in range(count)]

