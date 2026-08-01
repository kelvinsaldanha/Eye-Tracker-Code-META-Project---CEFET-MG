from __future__ import annotations

from statistics import mean


class DatasetStatistics:
    def compute(self, rows: list[dict]) -> dict:
        if not rows:
            return {
                "total_samples": 0,
                "total_sessions": 0,
                "mean_confidence": 0.0,
                "yaw": {},
            "pitch": {},
            "stability": {},
            "screen_distribution": {},
            }
        sessions = {row["session_id"] for row in rows}
        return {
            "total_samples": len(rows),
            "total_sessions": len(sessions),
            "mean_confidence": self._avg(rows, "confidence"),
            "yaw": self._distribution(rows, "yaw"),
            "pitch": self._distribution(rows, "pitch"),
            "stability": self._distribution(rows, "stability"),
            "screen_distribution": {
                "x": self._distribution(rows, "screen_x"),
                "y": self._distribution(rows, "screen_y"),
            },
        }

    @staticmethod
    def _avg(rows: list[dict], field: str) -> float:
        return float(mean(float(row[field]) for row in rows))

    @staticmethod
    def _distribution(rows: list[dict], field: str) -> dict[str, float]:
        values = [float(row[field]) for row in rows]
        values.sort()
        return {
            "min": values[0],
            "p25": values[int((len(values) - 1) * 0.25)],
            "mean": float(mean(values)),
            "p75": values[int((len(values) - 1) * 0.75)],
            "max": values[-1],
        }
